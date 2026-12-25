"""vLLM GPU_CPU window-union policy and rolling execution adapter.

Plans contain logical pages only. Strata can replace plan/timing decisions;
leases, completion tickets and actual-Q selection stay engine-owned.
"""
from collections import Counter
from dataclasses import dataclass, field

import torch

from .sparse_residency import CapacityError, Transfer


@dataclass(frozen=True)
class MixWindowPlan:
    start: int
    end: int
    predicted: tuple
    gpu_pages: tuple
    cpu_pages: tuple


def initial_prediction(pages, config):
    stop = min(pages-config.recent_pages,config.initial_pages+config.budget)
    return tuple(sorted(set(range(min(config.initial_pages,pages))) |
                        set(range(config.initial_pages,max(config.initial_pages,stop))) |
                        set(range(max(0,pages-config.recent_pages),pages))))


def plan_window(start, layers, pages, predictions, config, *, include_cpu=True):
    end = min(start+config.window_layers,layers)
    predicted = tuple(tuple(predictions(layer)) for layer in range(start,end))
    union = tuple(sorted({p for selection in predicted for p in selection}))
    if any(p < 0 or p >= pages for p in union):
        raise ValueError('window prediction exceeds complete history')
    selected = set(union)
    complement = tuple(p for p in range(pages) if p not in selected) if include_cpu else ()
    return MixWindowPlan(start,end,predicted,union,complement)


@dataclass
class PendingWindow:
    plan: MixWindowPlan
    reservations: dict = field(default_factory=dict)
    mixed: object = None
    completed: bool = False
    gpu_completed: bool = False
    backups: list = field(default_factory=list)
    dependency: object = field(default_factory=object)


class VllmMixPrefetch:
    def __init__(self,request,lease,runtime,keys,rid,config,ready_event,*,prediction,mixed_transport,manager):
        self.request,self.lease,self.runtime,self.keys,self.rid = request,lease,runtime,keys,rid
        self.config,self.ready_event,self.prediction = config,ready_event,prediction
        self.mixed_transport,self.manager = mixed_transport,manager
        self.previous,self.windows,self.stats = {},{},Counter()
        self.backed_layers = set()
        # Set only by the single-request cold benchmark on a drained manager.
        self.partial = getattr(manager, 'partial_backing', None)
        from .sparse_policy import SparseSelector
        self.predictor = SparseSelector(config)
        self.step = None
        # One entry per outstanding window, never a second page directory.
        if not hasattr(manager, "pending_windows"):
            manager.pending_windows = {}

    def begin(self):
        if self.step is not None:
            raise RuntimeError('window step already active')
        self.step = self.request.step

    def _wait_pending(self, layer, keys):
        # Only actual Q demand joins another request's window. A GPU ticket
        # does not require its unrelated host-only complement to be complete.
        ledger = self.lease.ledgers[layer]
        for key in keys:
            page = ledger.pages[key]
            ticket = page.pending
            if ticket is None:
                continue
            history = getattr(self.manager, "history", None)
            if history:
                history.stats["late_pages"] += 1
                if ticket.dependency is history:
                    history.progress(wait=True)
                    continue
            background = getattr(self.manager, "semantic_background", None)
            if background is not None and background.join(ledger, key, self.request.owner):
                self.stats["selected_background_joins"] += 1
                continue
            entry = self.manager.pending_windows.get(ticket.dependency)
            if entry is None:
                raise RuntimeError('shared page has an untracked pending transfer')
            other, window = entry
            if (other.lease.ledgers[layer] is not ledger or ticket.key != key
                    or ticket.ledger_identity is not ledger.identity
                    or ticket.epoch != page.epoch or ticket is not ledger.tickets.get(ticket.number)
                    or self.request.owner not in page.owners
                    or window.mixed.dependency is not ticket.dependency
                    or ticket.operation not in (Transfer.SSD_GPU, Transfer.SSD_CPU, Transfer.H2D)):
                raise RuntimeError('stale shared prefetch dependency')
            # The producer validates its own generation, step, slots and
            # reservation before publishing. Unknown completion stays pinned.
            gpu_only = ticket.operation is not Transfer.SSD_CPU
            other._complete(window, gpu_only=gpu_only)
            if page.pending is not None or not (page.gpu_ready if gpu_only else page.host_ready):
                raise RuntimeError('shared prefetch did not publish the requested destination')
            self.stats['selected_gpu_joins' if gpu_only else 'selected_cpu_joins'] += 1

    def _arm(self,start):
        if start >= self.request.layers or start in self.windows:
            return
        pages = self.request.history_tokens//16
        plan = plan_window(start,self.request.layers,pages,
            lambda layer:self.prediction(layer,self.previous.get(layer),pages),self.config,
            include_cpu=any(layer not in self.backed_layers for layer in
                            range(start,min(start+self.config.window_layers,self.request.layers))))
        window = PendingWindow(plan)
        self.windows[start] = window
        reads,host_only = [],[]
        for layer in range(plan.start,plan.end):
            ledger = self.lease.ledgers[layer]
            initial = layer not in self.backed_layers
            if not initial:
                # vLLM _prefetch_next_layer_one: persistent CPU backing uses
                # this layer's predictions, not the SSD window union. Hits and
                # in-flight destinations need neither another read nor a lease.
                # Prediction is opportunistic: never evict a resident page.
                budget = self.manager.admission.config.working_set_bound(
                    self.manager.admission.query_heads, self.manager.admission.max_query_tokens)
                room = min(len(ledger.free), max(0, ledger.capacity-budget))
                probe = getattr(self, "rolling_probe", None)
                if probe is not None:
                    probe(self, plan, layer, room)
                predicted = []
                for p in plan.predicted[layer-plan.start]:
                    key = self.keys[p]
                    page = ledger.pages[key]
                    if page.gpu_ready or page.pending:
                        continue
                    if not page.host_ready and not (
                        self.partial and self.partial.may_read_ssd(key, page)
                    ):
                        continue
                    if page.gpu_slot is None:
                        if room == 0:
                            self.stats['capacity_skips'] += 1
                            continue
                        room -= 1
                    predicted.append(key)
                if predicted:
                    window.reservations[layer] = ledger.reserve_working_set(predicted)
                    reads.extend((layer,key) for key in predicted)
                ssd = (sum(not ledger.pages[key].host_ready for key in predicted)
                       if self.partial else 0)
                if ssd:
                    self.stats['rolling_ssd_candidates'] += ssd
                self.stats['rolling_h2d_candidates'] += len(predicted) - ssd
                continue
            # A pending host-only read must not gain a GPU slot here: doing
            # so would invalidate the producer's captured destination.
            predicted = [self.keys[p] for p in plan.gpu_pages
                         if ledger.pages[self.keys[p]].pending is None]
            skipped = False
            if predicted:
                try:
                    window.reservations[layer] = ledger.reserve_working_set(predicted)
                except CapacityError:
                    self.stats['capacity_skips'] += 1
                    predicted = []
                    skipped = True
            reads.extend((layer,key) for key in predicted if not ledger.pages[key].gpu_ready)
            complement = range(pages) if skipped else plan.cpu_pages
            if self.partial is None:
                for p in range(pages):
                    key = self.keys[p]
                    page = ledger.pages[key]
                    if page.pending is None and page.gpu_ready and not page.host_ready:
                        window.backups.append((layer,key))
            else:
                complement = self.partial.cpu_pages(layer, complement)
                if ledger.history:
                    complement = ledger.history.clip(self.partial, layer, complement)
            for p in complement:
                key = self.keys[p]
                page = ledger.pages[key]
                if page.pending is None and not page.host_ready and not page.gpu_ready:
                    if not page.ssd_ready:
                        raise RuntimeError('CPU supplement has no committed SSD source')
                    if ledger.history and not ledger.history.bind(key):
                        # No ticket can finish during this synchronous loop.
                        break
                    reads.append((layer,key))
                    host_only.append((layer,key))
        if reads:
            window.mixed = self.mixed_transport.submit(
                reads, self.rid, speculative=True, host_only=host_only, dependency=window.dependency)
            self.manager.pending_windows[window.dependency] = (self, window)
            self.stats['submitted_windows'] += 1
        self.stats['predicted_pages'] += len(plan.gpu_pages)*(plan.end-plan.start)
        self.stats['cpu_complement_pages'] += len(host_only)

    def _complete(self,window, *, gpu_only=False):
        if window.completed or (gpu_only and window.gpu_completed):
            return
        if window.mixed is not None:
            if gpu_only:
                self.mixed_transport.wait_gpu(window.mixed)
            else:
                self.mixed_transport.progress(window.mixed,wait=True)
            if not window.gpu_completed and self.partial is None:
                # wait_gpu moves the GPU subset out of io_tickets. A full
                # completion taken first instead leaves it in io_tickets.
                tickets = window.mixed.gpu_io_tickets or window.mixed.io_tickets
                window.backups.extend((layer, t.key) for layer, t in tickets
                                      if t.operation is Transfer.SSD_GPU)
        # Build backing for GPU-only predictions too, once, before they can be
        # evicted. CPU supplement remains on CPU until actual demand/prediction.
        tickets = []
        for layer,key in dict.fromkeys(window.backups):
            ledger = self.lease.ledgers[layer]
            page = ledger.pages[key]
            if page.gpu_ready and not page.host_ready:
                ticket = ledger.begin_transfer(key,Transfer.D2H)
                tickets.append((ledger,ticket))
                source = slice(ticket.gpu_slot*16,ticket.gpu_slot*16+16)
                dest = slice(ticket.host_slot*16,ticket.host_slot*16+16)
                self.runtime.host_pool.k_buffer[layer][dest].copy_(self.runtime.pool.k_buffer[layer][source],non_blocking=True)
                self.runtime.host_pool.v_buffer[layer][dest].copy_(self.runtime.pool.v_buffer[layer][source],non_blocking=True)
        if tickets:
            self.ready_event().synchronize()
            for ledger,ticket in tickets:
                ledger.complete(ticket,success=True)
            self.stats['history_d2h_pages'] += len(tickets)
        window.backups.clear()
        window.gpu_completed = True
        if not gpu_only:
            if window.mixed is not None:
                del self.manager.pending_windows[window.dependency]
            window.completed = True
            self.backed_layers.update(range(window.plan.start,window.plan.end))

    def before_layer(self,layer,actual):
        history = getattr(self.manager, "history", None)
        if history:
            history.progress()
        if self.step != self.request.step:
            raise RuntimeError('stale window step')
        start = layer//self.config.window_layers*self.config.window_layers
        self._arm(start)
        self._arm(start+self.config.lead_windows*self.config.window_layers)
        window = self.windows[start]
        self._complete(window, gpu_only=True)
        self._wait_pending(layer,[self.keys[p] for p in actual.history])
        if history:
            history.layers[layer].demand(self.keys[p] for p in actual.history)
        reservation = window.reservations.pop(layer,None)
        if reservation is not None:
            self.lease.ledgers[layer].release_working_set(reservation)
        expected = set(window.plan.predicted[layer-start])
        self.stats['prediction_hits'] += len(expected.intersection(actual.history))
        self.stats['prediction_misses'] += len(set(actual.history)-expected)

    def observe(self,layer,actual):
        self.previous[layer] = actual

    def finish_step(self):
        if self.request.query_tokens is not None:
            raise RuntimeError('window finish precedes all-layer completion')
        self.drain()

    def drain(self):
        for window in self.windows.values():
            self._complete(window)
            for layer,reservation in window.reservations.items():
                self.lease.ledgers[layer].release_working_set(reservation)
            window.reservations.clear()
        self.windows.clear()
        self.step = None

    def close(self):
        self.drain()
        history = getattr(self.manager, "history", None)
        if history:
            history.progress(wait=True)
        # A sibling can hold tickets to the same leased pages. Close must
        # reach quiescence even for cancellation of a non-producing owner.
        background = getattr(self.manager, "semantic_background", None)
        if background is not None:
            background.progress(wait=True)
