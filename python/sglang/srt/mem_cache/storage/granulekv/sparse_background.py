"""Scheduler-owned, host-only speculation across steps, opt-in experiments only."""

from collections import Counter
from time import perf_counter_ns

from .sparse_io import SparseRead
from .sparse_residency import Transfer


class SparseBackground:
    """One batch per manager. Never release tickets after an ambiguous IO error."""

    def __init__(self, limit=128):
        if limit not in (32, 128, 512):
            raise ValueError("invalid batch cap")
        self.limit = limit
        self.stats = Counter()
        self.current = None
        self.failed = False

    def submit(self, producer, candidates):
        if not self.progress():
            return 0
        if producer.lease.closed or producer.request.cancelled:
            raise RuntimeError("stale producer")
        if getattr(producer.manager, "pending_windows", {}):
            self.stats["foreground_yields"] += 1
            return 0
        owner = producer.request.owner
        reads = []
        tickets = []
        dep = object()
        try:
            for layer, p in candidates:
                key = producer.keys[p]
                ledger = producer.lease.ledgers[layer]
                page = ledger.pages[key]
                if key.private_owner is not None or owner not in page.owners:
                    raise RuntimeError("unowned or private warmup page")
                if (
                    page.pending
                    or page.host_ready
                    or page.gpu_slot is not None
                    or page.readers
                    or page.reservations
                ):
                    self.stats["skips"] += 1
                    continue
                if (
                    not page.ssd_ready
                    or page.dirty
                    or page.valid_tokens != ledger.page_size
                ):
                    raise RuntimeError("missing immutable warmup source")
                if ledger.history and not ledger.history.bind(key):
                    continue
                ticket = ledger.begin_transfer(key, Transfer.SSD_CPU, dependency=dep)
                tickets.append((layer, ledger, ticket))
                reads.append(
                    SparseRead(key.storage_key, layer, host_page=ticket.host_slot)
                )
                if len(reads) == self.limit:
                    break
            if not reads:
                return 0
            self.current = (producer, owner, dep, tickets, None)
            future = producer.runtime.read_sparse_async(
                producer.rid, reads, [producer.ready_event()], speculative=True
            )
            self.current = (producer, owner, dep, tickets, future)
            self.stats["pages"] += len(reads)
            self.stats["batches"] += 1
            return len(reads)
        except BaseException:
            self.current = (producer, owner, dep, tickets, None)
            self.failed = True
            raise

    def progress(self, *, wait=False):
        if self.failed:
            raise RuntimeError("background transfer quarantined")
        if self.current is None:
            return True
        producer, owner, dep, tickets, future = self.current
        if not wait and not future.done():
            return False
        try:
            future.result(timeout=120)
            if producer.request.owner != owner or producer.lease.closed:
                raise RuntimeError("retired warmup generation")
            # Validate the entire batch before publishing even one slot.
            for layer, ledger, t in tickets:
                page = ledger.pages[t.key]
                if (
                    producer.lease.ledgers[layer] is not ledger
                    or ledger.identity is not t.ledger_identity
                    or ledger.closed
                    or ledger.fatal
                    or owner not in page.owners
                    or page.pending is not t
                    or t.dependency is not dep
                    or ledger.tickets.get(t.number) is not t
                    or page.host_slot != t.host_slot
                    or page.epoch != t.epoch
                    or page.gpu_slot is not None
                    or t.operation is not Transfer.SSD_CPU
                ):
                    raise RuntimeError("stale warmup destination")
            for _, ledger, t in tickets:
                ledger.complete(t, success=True)
            self.stats["completed"] += len(tickets)
            self.current = None
            return True
        except BaseException:
            self.failed = True
            raise

    def join(self, ledger, key, owner):
        page = ledger.pages[key]
        ticket = page.pending
        if (
            self.current is None
            or ticket is None
            or ticket.dependency is not self.current[2]
        ):
            return False
        if (
            owner not in page.owners
            or ticket.key != key
            or ledger.identity is not ticket.ledger_identity
        ):
            raise RuntimeError("foreign warmup consumer")
        start = perf_counter_ns()
        self.progress(wait=True)
        if not page.host_ready or page.pending:
            raise RuntimeError("missing warmup completion")
        self.stats["joins"] += 1
        self.stats["join_ns"] += perf_counter_ns() - start
        return True
