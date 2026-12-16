"""Read-only proposals use the real engine SSD directory and residency classes."""
import copy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.srt.mem_cache.storage.granulekv.sparse_admission import SparseAdmissionController
from sglang.srt.mem_cache.storage.granulekv.sparse_policy import SparseConfig
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import LayerResidency, Owner, PageKey, Transfer
from sglang.srt.mem_cache.storage.granulekv.sparse_shared import SharedSparseResourceManager
from sglang.srt.mem_cache.storage.granulekv.sparse_store import SparseBlockStore
from sglang.srt.mem_cache.storage.granulekv.strata_adapter import (
    RestoreSpec, propose_batch, snapshot_restore_batch,
)
from sglang.srt.mem_cache.storage.granulekv.strata_policy import batch_cost


def setup():
    config = SparseConfig(budget=1)
    admission = SparseAdmissionController(host_page_capacity=100, gpu_page_capacity=14,
        config=config, query_heads=1, max_query_tokens=16)
    store = SparseBlockStore(12)
    keys = tuple(PageKey('model/salt', str(i)) for i in range(4))
    storage_keys = [k.storage_key for k in keys]
    store.commit(store.reserve(storage_keys), True)
    store.lookup('catalog', storage_keys)
    record = SimpleNamespace(keys=keys, tokens=64, lease='catalog')
    forbidden = Mock(side_effect=AssertionError('shadow planning must not allocate or pin'))
    allocator = SimpleNamespace(available_size=lambda: 14*16, alloc=forbidden, free=forbidden)
    host = SimpleNamespace(available_size=lambda: 100*16, alloc=forbidden, free=forbidden)
    original = SimpleNamespace(admission=admission, allocator=allocator,
        cache=SimpleNamespace(host_pool_group=host), store=store, layers=2, namespace='model')
    catalog = SimpleNamespace(records={'body': record}, failed_staging=[])
    manager = SharedSparseResourceManager(original, catalog, gpu_pages=14)
    store.lookup = forbidden
    specs = [RestoreSpec(rid, record, 48, 64, 16) for rid in ('a', 'b')]
    return manager, specs


def state(manager):
    store = manager.store
    return copy.deepcopy((store.entries, store.leases, store.free, store.claims,
                          store.claimed_keys, manager.host_indices, manager.active))


def test_cold_catalog_proposal_deduplicates_shared_host_and_load_without_any_lease():
    manager, specs = setup()
    before = state(manager)
    snapshot = snapshot_restore_batch(manager, specs, request_slots=2)
    # 3 shared history + 2 private pages per request, not 5 * B2 host pages.
    snapshot = replace(snapshot, host_free_pages=7, ssd_free_pages=4)
    chosen, waiting = propose_batch(snapshot, loading_bound=lambda b, r: True)
    assert chosen == snapshot.candidates and not waiting  # Bundle hit bypasses cost, not capacity.
    cost = batch_cost(tuple(c.view for c in chosen))
    assert cost.ssd_pages == 6 and cost.compute_tokens == 32  # 3 pages * 2 layers.
    assert state(manager) == before
    assert manager.gpu is None and not manager.active
    manager.allocator.alloc.assert_not_called()
    manager.store.lookup.assert_not_called()


@pytest.mark.parametrize('limit,value', [('request_slots', 1), ('gpu_working_pages', 7),
    ('host_free_pages', 6), ('ssd_free_pages', 3)])
def test_every_resource_limit_prevents_bundle_overcommit(limit, value):
    manager, specs = setup()
    snapshot = snapshot_restore_batch(manager, specs, request_slots=2)
    chosen, waiting = propose_batch(replace(snapshot, **{limit: value}),
                                   loading_bound=lambda b, r: False)
    assert [c.view.identity for c in chosen] == ['a']
    assert [c.view.identity for c in waiting] == ['b']


@pytest.mark.parametrize('reason', ['quarantine', 'staging', 'physical_pool'])
def test_unknown_lifetime_or_unavailable_native_pool_blocks_proposal(reason):
    manager, specs = setup()
    if reason == 'quarantine':
        manager.quarantine.append(object())
    elif reason == 'staging':
        manager.catalog.failed_staging.append(object())
    else:
        manager.allocator.available_size = lambda: 13*16
    snapshot = snapshot_restore_batch(manager, specs, request_slots=2)
    assert propose_batch(snapshot, loading_bound=lambda b, r: False) == ((), snapshot.candidates)


@pytest.mark.parametrize('fault', ['invalid', 'unleased', 'different_slot', 'removed_record'])
def test_catalog_metadata_cannot_invent_committed_ssd_readiness(fault):
    manager, specs = setup()
    key = specs[0].record.keys[0].storage_key
    if fault == 'invalid':
        manager.store.entries[key].valid = False
    elif fault == 'unleased':
        manager.store.release('catalog')
    elif fault == 'different_slot':
        manager.store.leases['catalog'][key] += 1
    else:
        manager.catalog.records.clear()
    before = state(manager)
    with pytest.raises((ValueError, RuntimeError), match='catalog'):
        snapshot_restore_batch(manager, specs, request_slots=2)
    assert state(manager) == before


def test_resident_and_pending_views_use_real_ledger_without_completing_transfer():
    manager, specs = setup()
    key = specs[0].record.keys[0]
    owner = Owner('older', 1)
    ledgers = [LayerResidency(range(14)) for _ in range(2)]
    manager.gpu = SimpleNamespace(ledgers=ledgers)
    manager.host_indices[key] = (16, 32)
    for ledger in ledgers:
        ledger.acquire(key, owner, 1, host_ready=True, ssd_ready=True)
    ready = snapshot_restore_batch(manager, specs, request_slots=2)
    cost = batch_cost(tuple(c.view for c in ready.candidates))
    assert (cost.cpu_pages, cost.ssd_pages) == (2, 4)
    assert all(len(c.missing_host_keys) == 2 for c in ready.candidates)
    ticket = ledgers[0].begin_transfer(key, Transfer.H2D)
    pending = snapshot_restore_batch(manager, specs, request_slots=2)
    assert propose_batch(pending, loading_bound=lambda b, r: False) == ((), pending.candidates)
    assert ledgers[0].pages[key].pending == ticket
    ledgers[0].complete(ticket, success=True)
    done = snapshot_restore_batch(manager, specs, request_slots=2)
    cost = batch_cost(tuple(c.view for c in done.candidates))
    assert (cost.gpu_pages, cost.cpu_pages, cost.ssd_pages) == (1, 1, 4)


def test_active_working_set_is_counted_even_if_the_candidate_would_share_history():
    manager, specs = setup()
    manager.active['older'] = object()
    snapshot = snapshot_restore_batch(manager, specs, request_slots=2)
    assert snapshot.gpu_working_pages == 7
    chosen, waiting = propose_batch(snapshot, loading_bound=lambda b, r: False)
    assert len(chosen) == len(waiting) == 1


@pytest.mark.parametrize('fault', ['duplicate', 'active', 'unaligned', 'suffix'])
def test_invalid_candidate_does_not_change_live_resources(fault):
    manager, specs = setup()
    if fault == 'duplicate':
        specs[1] = specs[0]
    elif fault == 'active':
        manager.active['a'] = 'active'
    elif fault == 'unaligned':
        specs[0] = replace(specs[0], history_tokens=47)
    else:
        specs[0] = replace(specs[0], prompt_tokens=65)
    before = state(manager)
    with pytest.raises(ValueError):
        snapshot_restore_batch(manager, specs, request_slots=2)
    assert state(manager) == before
