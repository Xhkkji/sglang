"""Engine-owned SSD→GPU / SSD→CPU→GPU transfer lifecycle.

The scheduler thread advances both stages. CPU completion never implies GPU
readiness. Unknown completion retains the group and every physical reservation.
The caller reserves all destinations before submit and releases after wait.
"""

import time
from collections import Counter
from dataclasses import dataclass, field

from .sparse_io import SparseRead
from .sparse_residency import Transfer


@dataclass
class MixedRestore:
    owner: object
    step: int
    io_tickets: list = field(default_factory=list)
    h2d_tickets: list = field(default_factory=list)
    completions: list = field(default_factory=list)
    future: object = None
    io_done: bool = False
    done: bool = False
    gpu_hits: int = 0
    cpu_hits: int = 0
    host_only: frozenset = frozenset()
    gpu_published: bool = False
    gpu_io_tickets: list = field(default_factory=list)
    dependency: object | None = None


class MixedSparseTransport:
    def __init__(self, request, lease, runtime, placement, submit_h2d, ready_event):
        self.request, self.lease, self.runtime = request, lease, runtime
        self.placement = placement
        self.submit_h2d, self.ready_event = submit_h2d, ready_event
        self.owner = request.owner
        self.active = []
        self.failed = False
        self.stats = Counter()

    def _check(self, group=None):
        if (self.failed or self.lease.closed or self.request.cancelled
                or self.request.owner != self.owner
                or (group is not None and (group.owner != self.owner
                    or group.step != self.request.step))):
            raise RuntimeError('stale or unavailable mixed Sparse transfer')

    def _preflight(self, tickets):
        for layer, ticket in tickets:
            ledger = self.lease.ledgers[layer]
            page = ledger.pages[ticket.key]
            if (ledger.tickets.get(ticket.number) != ticket or page.pending != ticket
                    or ticket.ledger_identity is not ledger.identity
                    or page.epoch != ticket.epoch or page.gpu_slot != ticket.gpu_slot
                    or page.host_slot != ticket.host_slot
                    or self.owner not in page.owners
                    or (ticket.operation is not Transfer.SSD_CPU and not page.reservations)):
                raise RuntimeError('stale mixed Sparse ticket or unreserved destination')

    def _h2d(self, group, pages):
        if not pages:
            return
        tickets = []
        for layer, key in pages:
            pair = (layer, self.lease.ledgers[layer].begin_transfer(
                key, Transfer.H2D, dependency=group.dependency))
            tickets.append(pair)
            group.h2d_tickets.append(pair)
        # Keep tickets before dispatch, even if the submission itself raises.
        group.completions.append(self.submit_h2d(tickets))
        self.stats['h2d_pages'] += len(tickets)

    def submit(self, pages, rid, *, speculative=False, host_only=(), dependency=None):
        self._check()
        pages = tuple(pages)
        host_only = frozenset(host_only)
        if len(set(pages)) != len(pages):
            raise ValueError('duplicate mixed restore page/layer')
        sources = []
        for layer, key in pages:
            ledger = self.lease.ledgers[layer]
            page = ledger.pages[key]
            only_host = (layer,key) in host_only
            if self.owner not in page.owners or (not only_host and not page.reservations):
                raise RuntimeError('mixed restore requires owned reserved destinations')
            source = ('gpu' if page.host_ready else 'ssd_cpu') if only_host else self.placement.source(layer, ledger, key)
            if source not in ('gpu', 'cpu', 'ssd_gpu', 'ssd_cpu'):
                raise RuntimeError('mixed restore lacks completed backing')
            sources.append((layer, key, source))
        group = MixedRestore(self.owner, self.request.step, dependency=dependency)
        group.host_only = host_only
        self.active.append(group)
        try:
            reads, cpu = [], []
            for layer, key, source in sources:
                if source == 'gpu':
                    group.gpu_hits += 1
                elif source == 'cpu':
                    cpu.append((layer, key))
                    group.cpu_hits += 1
                else:
                    operation = Transfer.SSD_GPU if source == 'ssd_gpu' else Transfer.SSD_CPU
                    ticket = self.lease.ledgers[layer].begin_transfer(
                        key, operation, dependency=dependency)
                    group.io_tickets.append((layer, ticket))
                    reads.append(SparseRead(key.storage_key, layer,
                        gpu_page=ticket.gpu_slot if operation is Transfer.SSD_GPU else None,
                        host_page=ticket.host_slot if operation is Transfer.SSD_CPU else None))
                    self.stats[source + '_pages'] += 1
            if reads:
                group.future = self.runtime.read_sparse_async(
                    rid, reads, [self.ready_event()], speculative=speculative)
                self.stats['mixed_submissions'] += int(any(r.gpu_page is not None for r in reads)
                                                     and any(r.host_page is not None for r in reads))
            self._h2d(group, cpu)
            self.stats['cpu_hits'] += group.cpu_hits
            return group
        except BaseException:
            self.failed = True
            raise

    def wait_gpu(self, group):
        """vLLM mixed readiness: GPU predictions may precede the CPU complement.

        Only host-only requests may remain outstanding at this boundary. The
        group and CPU tickets stay live until full completion; actual CPU misses
        still use progress(wait=True) before their H2D.
        """
        self._check(group)
        if group.done or group.gpu_published:
            return
        if any(t.operation is Transfer.SSD_CPU and (layer,t.key) not in group.host_only
               for layer,t in group.io_tickets):
            self.progress(group, wait=True)
            return
        if group.future is not None:
            while not getattr(group.future, 'gpu_ready', group.future.done()):
                if group.future.done():
                    group.future.result()
                    break
                self.runtime.check()
                time.sleep(.0005)
            if group.future.done():
                group.future.result()
        tickets = [(layer,t) for layer,t in group.io_tickets if t.operation is Transfer.SSD_GPU]
        self._preflight(tickets)
        for layer,ticket in tickets:
            self.lease.ledgers[layer].complete(ticket, success=True)
        group.gpu_io_tickets.extend(tickets)
        group.io_tickets = [(layer,t) for layer,t in group.io_tickets if t.operation is not Transfer.SSD_GPU]
        for completion in group.completions:
            completion.finish_event.synchronize()
        self._preflight(group.h2d_tickets)
        for layer,ticket in group.h2d_tickets:
            self.lease.ledgers[layer].complete(ticket, success=True)
            self.runtime.stats['history_h2d_bytes'] += self.runtime.gpu.layer_bytes[layer]
        self.stats['completed_h2d_pages'] += len(group.h2d_tickets)
        group.h2d_tickets.clear()
        group.completions.clear()
        group.gpu_published = True

    def progress(self, group, *, wait=False):
        self._check(group)
        if group.done:
            return True
        try:
            if not group.io_done:
                if group.future is not None:
                    if not wait and not group.future.done():
                        return False
                    group.future.result(timeout=120)
                # Reject a stale later layer before publishing any SSD result.
                self._preflight(group.io_tickets + group.h2d_tickets)
                for layer, ticket in group.io_tickets:
                    self.lease.ledgers[layer].complete(ticket, success=True)
                group.io_done = True
                # SSD_CPU must be acknowledged before H2D can acquire its ticket.
                self._h2d(group, [(layer, t.key) for layer, t in group.io_tickets
                                  if t.operation is Transfer.SSD_CPU and (layer,t.key) not in group.host_only])
            if not wait and any(not c.finish_event.query() for c in group.completions):
                return False
            for completion in group.completions:
                completion.finish_event.synchronize()
            self._preflight(group.h2d_tickets)
            for layer, ticket in group.h2d_tickets:
                self.lease.ledgers[layer].complete(ticket, success=True)
                self.runtime.stats['history_h2d_bytes'] += self.runtime.gpu.layer_bytes[layer]
            self.stats['completed_h2d_pages'] += len(group.h2d_tickets)
            group.done = True
            self.active.remove(group)
            return True
        except BaseException:
            self.failed = True
            raise

    def drain(self):
        self._check()
        for group in tuple(self.active):
            self.progress(group, wait=True)
