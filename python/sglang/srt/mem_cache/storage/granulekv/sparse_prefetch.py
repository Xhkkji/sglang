"""Bounded layer-window speculation over engine-owned Sparse leases.

Prediction is previous-step actual selection feedback (vLLM GPU_CPU's fast
feedback path). It never replaces current-Q selection. The scheduler thread
alone publishes ledger readiness; a Future means terminal I/O, not permission
for an I/O callback to recycle a request's pages.
"""

from collections import Counter
from dataclasses import dataclass, field
from time import perf_counter

from .sparse_io import SparseRead
from .sparse_policy import SparseSelector
from .sparse_residency import CapacityError, Transfer


@dataclass
class WindowTransfer:
    owner: object
    step: int
    reservations: dict = field(default_factory=dict)
    predictions: dict = field(default_factory=dict)
    tickets: list = field(default_factory=list)
    future: object = None
    completed: bool = False
    mixed: object = None


class LayerWindowPrefetcher:
    def __init__(self, request, lease, runtime, keys, rid, config, ready_event, *, prediction=None, mixed_transport=None):
        self.request, self.lease, self.runtime = request, lease, runtime
        self.keys, self.rid, self.config = keys, rid, config
        self.ready_event = ready_event
        self.predictor = SparseSelector(config)
        self.prediction = prediction
        self.mixed_transport = mixed_transport
        self.previous = {}
        self.windows = {}
        self.armed = set()
        self.owner = request.owner
        self.step = None
        self.next_layer = 0
        self.consuming = None
        self.failed = False
        self.stats = Counter()

    def _check(self):
        if (self.failed or self.lease.closed or self.request.cancelled
                or self.request.owner != self.owner
                or self.step != self.request.step):
            raise RuntimeError('stale or unavailable Sparse prefetch lifecycle')

    def begin(self):
        if self.step is not None or self.windows or self.request.query_tokens is None:
            raise RuntimeError('prefetch step already live or no active query')
        self.step = self.request.step
        self.next_layer = 0
        self.armed.clear()
        self._check()
        # Current window can run immediately, the next window has compute lead.
        self._arm_through(self.config.lead_windows * self.config.window_layers)

    def _arm_through(self, last_start):
        for start in range(0, min(last_start + 1, self.request.layers), self.config.window_layers):
            if start not in self.armed:
                self._arm(start)

    def _arm(self, start):
        self._check()
        batch = WindowTransfer(self.owner, self.step)
        self.windows[start] = batch  # Retain partial setup on unknown errors.
        self.armed.add(start)
        reads, mixed_pages = [], []
        immutable = self.request.history_tokens // self.config.page_size
        try:
            for layer in range(start, min(start + self.config.window_layers, self.request.layers)):
                predicted = (self.prediction(layer, self.previous.get(layer), immutable)
                             if self.prediction is not None
                             else self.predictor.predict(self.previous.get(layer), immutable))
                if (tuple(sorted(set(predicted))) != tuple(predicted)
                        or any(p < 0 or p >= immutable for p in predicted)):
                    raise ValueError('prediction must contain unique sorted immutable pages')
                ledger = self.lease.ledgers[layer]
                keys = tuple(self.keys[p] for p in predicted)
                if not keys:
                    continue
                for key in keys:
                    page = ledger.pages[key]
                    if (self.owner not in page.owners or page.valid_tokens != ledger.page_size
                            or not page.ssd_ready or page.pending or page.readers):
                        raise RuntimeError('prediction lacks immutable owned SSD backing')
                try:
                    reservation = ledger.reserve_working_set(keys)
                except CapacityError:
                    # Speculation is optional; actual selection retains its full
                    # reserved capacity and will use synchronous correction.
                    self.stats['capacity_skips'] += 1
                    continue
                batch.reservations[layer] = reservation
                batch.predictions[layer] = predicted
                self.stats['predicted_pages'] += len(predicted)
                for key in keys:
                    if ledger.pages[key].gpu_ready:
                        self.stats['resident_predictions'] += 1
                        continue
                    if self.mixed_transport is not None:
                        mixed_pages.append((layer, key))
                        continue
                    ticket = ledger.begin_transfer(key, Transfer.SSD_GPU)
                    batch.tickets.append((layer, ticket))
                    reads.append(SparseRead(key.storage_key, layer, gpu_page=ticket.gpu_slot))
            if mixed_pages:
                batch.mixed = self.mixed_transport.submit(mixed_pages, self.rid, speculative=True)
                batch.future = batch.mixed.future
                batch.tickets = batch.mixed.io_tickets
                self.stats['submitted_pages'] += len(batch.tickets)
                self.stats['submitted_windows'] += int(batch.future is not None)
            elif reads:
                batch.future = self.runtime.read_sparse_async(
                    self.rid, reads, [self.ready_event()], speculative=True)
                self.stats['submitted_windows'] += 1
                self.stats['submitted_pages'] += len(reads)
            live = sum(len(w.reservations) for w in self.windows.values())
            self.stats['max_reserved_layers'] = max(self.stats['max_reserved_layers'], live)
        except BaseException:
            self.failed = True
            raise

    def _complete(self, batch):
        self._check()
        if (batch.owner, batch.step) != (self.owner, self.step):
            raise RuntimeError('prefetch completion has stale owner/step')
        if batch.completed:
            return
        try:
            if batch.mixed is not None:
                self.mixed_transport.progress(batch.mixed, wait=True)
                batch.completed = True
                return
            if batch.future is not None:
                self.stats['ready_windows_at_wait'] += int(batch.future.done())
                started = perf_counter()
                batch.future.result(timeout=120)
                self.stats['wait_seconds'] += perf_counter() - started
            # Preflight ALL layers before publication, including physical slot
            # epoch. A stale group must never publish even its first page.
            for layer, ticket in batch.tickets:
                ledger = self.lease.ledgers[layer]
                page = ledger.pages[ticket.key]
                if (ledger.tickets.get(ticket.number) != ticket or page.pending != ticket
                        or ticket.ledger_identity is not ledger.identity
                        or page.epoch != ticket.epoch or page.gpu_slot != ticket.gpu_slot
                        or page.host_slot != ticket.host_slot):
                    raise RuntimeError('stale prefetch ticket or recycled destination')
            for layer, ticket in batch.tickets:
                self.lease.ledgers[layer].complete(ticket, success=True)
            batch.completed = True
        except BaseException:
            self.failed = True
            raise  # Keep every reservation and unacknowledged ticket.

    def before_layer(self, layer, actual):
        self._check()
        if layer != self.next_layer or self.consuming is not None or self.request.query_tokens is None:
            raise RuntimeError('prefetch consumer layer is duplicate or out of order')
        self.consuming = layer
        start = layer // self.config.window_layers * self.config.window_layers
        self._arm_through(start + self.config.lead_windows * self.config.window_layers)
        batch = self.windows[start]
        # Advance ready SSD_CPU windows to H2D ahead of their consumer layer.
        # No completion callback mutates engine ownership from an I/O thread.
        if self.mixed_transport is not None:
            for window in self.windows.values():
                if window.mixed is not None:
                    self.mixed_transport.progress(window.mixed)
        self._complete(batch)
        predicted = set(batch.predictions.get(layer, ()))
        actual_history = set(actual.history)
        transferred = {ticket.key for l, ticket in batch.tickets if l == layer}
        self.stats['prediction_hits'] += len(predicted & actual_history)
        self.stats['prediction_extras'] += len(predicted - actual_history)
        self.stats['prediction_misses'] += len(actual_history - predicted)
        self.stats['transferred_hits'] += sum(self.keys[p] in transferred for p in actual_history)
        self.stats['transferred_extras'] += sum(self.keys[p] in transferred for p in predicted - actual_history)
        # Wait also for unwanted predictions before releasing their physical
        # destinations. Then actual reserve may evict them without a 2x budget.
        reservation = batch.reservations.pop(layer, None)
        if reservation is not None:
            self.lease.ledgers[layer].release_working_set(reservation)
        if layer == min(start + self.config.window_layers, self.request.layers) - 1:
            if batch.reservations:
                raise RuntimeError('prefetch window has unconsumed layers')
            del self.windows[start]

    def observe(self, layer, actual):
        self._check()
        if layer != self.next_layer or self.consuming != layer or layer not in self.request.completed:
            raise RuntimeError('prediction feedback must follow completed actual Attention')
        self.previous[layer] = actual
        self.consuming = None
        self.next_layer += 1

    def finish_step(self):
        self._check()
        if self.next_layer != self.request.layers or self.windows or self.request.query_tokens is not None:
            raise RuntimeError('prefetch step still has unconsumed layers or transfers')
        self.step = None

    def drain(self):
        """Cancel logical use only after every submitted destination is terminal."""
        if self.step is None:
            return
        self._check()
        for batch in self.windows.values():
            self._complete(batch)
        for batch in self.windows.values():
            for layer, reservation in batch.reservations.items():
                self.lease.ledgers[layer].release_working_set(reservation)
        self.windows.clear()
        self.consuming = None
        self.step = None
