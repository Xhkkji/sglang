"""Shadow proposals over existing shared Mix metadata; no scheduler mutation.

Call on the scheduler thread after enable_shared. Inputs use the *existing*
prefix matcher and tail limit. Do not allocate a pool or pin SSD pages merely
to estimate a batch. Actual admission must still use try_acquire and its leases.
"""

from dataclasses import dataclass

from .strata_policy import (
    PageView, RequestView, balanced_batch, batch_cost, snapshot_pages,
)


@dataclass(frozen=True)
class RestoreSpec:
    request_id: str
    record: object
    history_tokens: int
    prompt_tokens: int
    max_output_tokens: int


@dataclass(frozen=True)
class RestoreCandidate:
    view: RequestView
    history_keys: frozenset
    missing_host_keys: frozenset
    private_pages: int
    working_pages: int


@dataclass(frozen=True)
class RestoreSnapshot:
    candidates: tuple[RestoreCandidate, ...]
    request_slots: int
    gpu_working_pages: int
    host_free_pages: int
    ssd_free_pages: int
    pool_available: bool


def snapshot_restore_batch(manager, specs, *, request_slots: int) -> RestoreSnapshot:
    """Resolve metadata only; no tensor contents, raw reads, lookups or pins.

    Catalog-only views require a valid entry AND its existing catalog lease.
    Synthetic epoch 0 means no residency allocation exists yet, not ready GPU
    storage. Once a pool exists, its real per-layer ledger identity is reused.
    """
    if not hasattr(manager, 'gpu_pages'):
        raise ValueError('shadow restore requires the existing shared manager')
    if request_slots < 0:
        raise ValueError('request slots must be nonnegative')
    specs = tuple(specs)
    if len({s.request_id for s in specs}) != len(specs):
        raise ValueError('duplicate waiting request')
    candidates = []
    store = manager.store
    with store.lock:
        for spec in specs:
            record, history = spec.record, spec.history_tokens
            if not spec.request_id or spec.request_id in manager.active:
                raise ValueError('shadow candidates must be waiting requests')
            if not any(record is r for r in manager.catalog.records.values()):
                raise ValueError('record is not in the live prefix catalog')
            if history % 16 or not 0 <= history <= record.tokens:
                raise ValueError('history must contain complete committed pages')
            tail = spec.prompt_tokens-history
            if not 0 < tail <= manager.admission.max_query_tokens:
                raise ValueError('restore suffix exceeds the existing Extend bound')
            total, working = manager.admission.requirements(
                prompt_tokens=spec.prompt_tokens, max_output_tokens=spec.max_output_tokens)
            keys = record.keys[:history//16]
            lease = store.leases.get(record.lease, {})
            for key in keys:
                storage_key = key.storage_key
                entry = store.entries.get(storage_key)
                if (entry is None or not entry.valid or entry.pins <= 0
                        or lease.get(storage_key) != entry.slot):
                    raise RuntimeError('catalog prefix lost its committed SSD lease')
            views = []
            for layer in range(manager.layers):
                ledger = None if manager.gpu is None else manager.gpu.ledgers[layer]
                identity = (manager, layer) if ledger is None else ledger.identity
                if ledger is not None:
                    ledger._check()
                for key in keys:
                    if ledger is not None and key in ledger.pages:
                        views.extend(snapshot_pages(ledger, (key,)))
                    else:
                        views.append(PageView(identity, key, 0, 'ssd', None))
            candidates.append(RestoreCandidate(
                RequestView(spec.request_id, tail, tuple(views)), frozenset(keys),
                frozenset(k for k in keys if k not in manager.host_indices),
                total-len(keys), working))
        # Match the existing private-claim capacity rule without moving its LRU.
        ssd_free = len(store.free)+sum(e.valid and e.pins == 0 for e in store.entries.values())
    bound = manager.admission.config.working_set_bound(
        manager.admission.query_heads, manager.admission.max_query_tokens)
    pool_available = (not manager.quarantine and not manager.catalog.failed_staging and
        (manager.gpu is not None or manager.allocator.available_size() >= manager.gpu_pages*16))
    return RestoreSnapshot(tuple(candidates), request_slots,
        max(0, manager.gpu_pages-bound*len(manager.active)),
        manager.cache.host_pool_group.available_size()//16, ssd_free, pool_available)


def propose_batch(snapshot: RestoreSnapshot, *, loading_bound):
    """A shadow batch, never an execution grant. No default A40 cost ratio.

    The cost predicate receives (selected candidates, candidate). It can use
    batch_cost on their views, with calibrated transfer/compute costs supplied
    externally. Pending dependencies remain queued for the engine to resolve.
    """
    def can_add(batch, candidate):
        proposed = (*batch, candidate)
        if not snapshot.pool_available or len(proposed) > snapshot.request_slots:
            return False
        cost = batch_cost(tuple(c.view for c in proposed))
        if cost.pending_pages or cost.missing_pages:
            return False
        private = sum(c.private_pages for c in proposed)
        host_keys = frozenset().union(*(c.missing_host_keys for c in proposed))
        return (sum(c.working_pages for c in proposed) <= snapshot.gpu_working_pages
                and len(host_keys)+private <= snapshot.host_free_pages
                and private <= snapshot.ssd_free_pages)

    def bundle_hit(batch, candidate):
        shared = frozenset().union(*(c.history_keys for c in batch))
        return bool(candidate.history_keys) and candidate.history_keys <= shared

    return balanced_batch(snapshot.candidates, can_add=can_add,
                          bundle_hit=bundle_hit, loading_bound=loading_bound)
