"""Metadata/admission tests; SSD bytes are verified only by the real gate."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.srt.mem_cache.storage.granulekv.sparse_engine import SparseEngineCoordinator
from sglang.srt.mem_cache.storage.granulekv.sparse_prefix import SparsePrefixCatalog


def test_shared_identity_is_independent_of_request_and_separates_namespaces():
    catalog = SparsePrefixCatalog(None, None, 'model-config-a')
    tokens = list(range(64))
    keys = catalog.keys(tokens)
    assert keys == catalog.keys(tokens)
    assert keys[:2] == catalog.keys(tokens[:32] + [99]*32)[:2]
    assert keys[2:] != catalog.keys(tokens[:32] + [99]*32)[2:]
    assert all(key.private_owner is None for key in keys)
    assert not set(keys) & set(catalog.keys(tokens, cache_salt='other-user'))
    assert not set(keys) & set(catalog.keys(tokens, extra_key='other-adapter'))
    assert not set(keys) & set(SparsePrefixCatalog(None,None,'model-config-b').keys(tokens))


def test_partial_page_is_not_advertised_as_shared_history():
    catalog = SparsePrefixCatalog(None, None, 'model')
    assert catalog.keys(list(range(47))) == catalog.keys(list(range(32)))


@pytest.mark.parametrize('seed', range(20))
def test_extracted_restore_match_is_identical_to_previous_inline_rule(seed):
    import random
    rng = random.Random(seed)
    catalog = SparsePrefixCatalog(None, None, 'model')
    records = [SimpleNamespace(keys=tuple(range(n)), tokens=n*16) for n in (1, 2, 4, 8)]
    catalog.records = dict(enumerate(records))
    for _ in range(20):
        keys = tuple(range(rng.randrange(10)))
        if rng.choice((True, False)) and keys:
            keys = keys[:-1]+(99,)
        limit = max(0, len(keys)*16-rng.randrange(32))//16*16
        old = [r for r in records
               if r.keys[:min(len(r.keys),len(keys))] == keys[:min(len(r.keys),len(keys))]]
        expected = None
        if old and keys:
            record = max(old, key=lambda r:min(r.tokens,limit))
            expected = (record,min(record.tokens,limit))
        actual = catalog.match_restore(keys,limit)
        assert actual == expected
        if actual:
            assert actual[0] is expected[0]
        assert list(catalog.records.values()) == records


def test_populate_admission_does_not_reserve_sparse_working_set():
    coordinator = SparseEngineCoordinator(None, None, None, None, None, None)
    coordinator.experiment_phase = 'populate'
    req = SimpleNamespace(to_finish=None, sampling_params=SimpleNamespace(max_new_tokens=1))
    assert coordinator.admit(req)
    assert not coordinator.sessions


def test_populate_rejects_decode_instead_of_using_an_unprepared_sparse_session():
    coordinator = SparseEngineCoordinator(None, None, None, None, None, None)
    coordinator.experiment_phase = 'populate'
    req = SimpleNamespace(to_finish=None,sampling_params=SimpleNamespace(max_new_tokens=2),
                          set_finish_with_abort=Mock())
    assert coordinator.admit(req)
    assert 'max_new_tokens=1' in req.set_finish_with_abort.call_args.args[0]


def test_overlap_does_not_silently_enable_legacy_live_prefill_handoff():
    coordinator = SparseEngineCoordinator(None, None, None, None, None, None)
    coordinator.overlap_enabled = True
    req = SimpleNamespace(to_finish=None, set_finish_with_abort=Mock())
    assert coordinator.admit(req)
    assert 'populate/restore' in req.set_finish_with_abort.call_args.args[0]


def test_populate_capture_excludes_native_overlap_lookahead():
    import torch
    row = torch.arange(48).reshape(1,48)
    cache = SimpleNamespace(req_to_token_pool=SimpleNamespace(req_to_token=row))
    coordinator = SparseEngineCoordinator(cache,None,object(),None,None,None)
    coordinator.experiment_phase = 'populate'
    coordinator.prefix_catalog = SimpleNamespace(populate=Mock())
    req = SimpleNamespace(to_finish=None,origin_input_ids=list(range(32)),
                          kv=SimpleNamespace(req_pool_idx=0,kv_committed_len=33))
    coordinator.capture_populate(req)
    assert coordinator.prefix_catalog.populate.call_args.args[2].tolist() == list(range(32))
    req.kv.kv_committed_len = 16
    with pytest.raises(RuntimeError,match='not complete'):
        coordinator.capture_populate(req)


def test_cold_boundary_preserves_catalog_but_normal_flush_drops_it():
    runtime = SimpleNamespace(drain=Mock(),reset=Mock())
    coordinator = SparseEngineCoordinator(None,SimpleNamespace(active={},quarantine=[]),
                                          None,None,runtime,None)
    catalog = SimpleNamespace(failed_staging=[],reset=Mock())
    coordinator.prefix_catalog = catalog
    coordinator.preserve_prefix_on_reset = True
    coordinator.reset()
    runtime.reset.assert_not_called()
    catalog.reset.assert_not_called()
    coordinator.preserve_prefix_on_reset = False
    coordinator.reset()
    catalog.reset.assert_called_once()
    runtime.reset.assert_called_once()


def test_unknown_populate_dma_blocks_cache_recycling():
    coordinator = SparseEngineCoordinator(None,SimpleNamespace(active={},quarantine=[]),
                                          None,None,SimpleNamespace(drain=Mock()),None)
    coordinator.prefix_catalog = SimpleNamespace(failed_staging=[object()])
    coordinator.preserve_prefix_on_reset = True
    with pytest.raises(RuntimeError,match='incomplete'):
        coordinator.reset()
    coordinator.runtime.drain.assert_not_called()


def test_shared_ssd_lease_keeps_history_after_one_request_retires():
    from sglang.srt.mem_cache.storage.granulekv.sparse_store import SparseBlockStore

    store = SparseBlockStore(5)
    reservation = store.reserve(['h0','h1'])
    store.commit(reservation,True)
    store.lookup('catalog',['h0','h1'])
    assert store.claim_shared('a',['h0','h1'],['a-tail'])
    assert store.claim_shared('b',['h0','h1'],['b-tail'])
    assert store.locations('a',['h0','h1']) == store.locations('b',['h0','h1'])
    store.commit(store.reserve(['a-tail']),True)
    store.retire_shared('a')
    assert set(store.entries) == {'h0','h1'}
    assert all(store.entries[k].pins == 2 for k in ('h0','h1'))
    assert store.locations('b',['h0','h1']) == list(reservation.values())
    store.retire_shared('b')
    assert all(store.entries[k].pins == 1 for k in ('h0','h1'))
    assert len(store.free) == 3


def test_shared_ssd_admission_does_not_evict_pinned_history_on_capacity_failure():
    from sglang.srt.mem_cache.storage.granulekv.sparse_store import SparseBlockStore

    store = SparseBlockStore(2)
    store.commit(store.reserve(['history']),True)
    store.lookup('catalog',['history'])
    assert not store.claim_shared('a',['history'],['tail0','tail1'])
    assert store.entries['history'].pins == 1
    assert not store.claims


def test_shared_request_cancel_reclaims_private_tail_only():
    import torch
    from sglang.srt.mem_cache.storage.granulekv.sparse_store import SparseBlockStore
    from sglang.srt.mem_cache.storage.granulekv.sparse_shared import SharedSparseResourceManager
    from sglang.srt.mem_cache.storage.granulekv.sparse_residency import PageKey,Owner

    class Allocator:
        page_size = 16
        def __init__(self):
            self.free_slots = list(range(16,16*101))
        def alloc(self,count):
            result = torch.tensor(self.free_slots[:count])
            del self.free_slots[:count]
            return result
        def free(self,indices):
            self.free_slots.extend(indices.tolist())
        def available_size(self):
            return len(self.free_slots)
    gpu,host = Allocator(),Allocator()
    store = SparseBlockStore(10)
    key = PageKey('model','history')
    store.commit(store.reserve([key.storage_key]),True)
    store.lookup('catalog',[key.storage_key])
    original = SimpleNamespace(admission=SimpleNamespace(requirements=lambda **kw:(3,2),
        auxiliary_bytes=lambda pages: 10, auxiliary_reserved=0, auxiliary_capacity=20),
        allocator=gpu,cache=SimpleNamespace(host_pool_group=host),store=store,layers=2,namespace='model')
    manager = SharedSparseResourceManager(original,None,gpu_pages=8)
    record = SimpleNamespace(keys=(key,),tokens=16)
    a = manager.try_acquire(Owner('a',1),prompt_tokens=32,max_output_tokens=16,record=record,history_tokens=16)
    b = manager.try_acquire(Owner('b',2),prompt_tokens=32,max_output_tokens=16,record=record,history_tokens=16)
    assert a.keys[0] == b.keys[0] and a.keys[1] != b.keys[1]
    assert torch.equal(a.indices[:16],b.indices[:16])
    assert not set(a.private_indices.tolist()) & set(b.private_indices.tolist())
    assert original.admission.auxiliary_reserved == 20
    assert manager.try_acquire(Owner('c',3),prompt_tokens=32,max_output_tokens=16,
                               record=record,history_tokens=16) is None
    a.close()
    assert b.gpu.ledgers[0].pages[key].owners == {b.owner}
    assert store.entries[key.storage_key].pins == 2
    b.close()
    manager.clear(host=True)
    assert gpu.available_size() == host.available_size() == 1600
    assert not manager.active and not manager.host_indices
    assert original.admission.auxiliary_reserved == 0
    # A host shortage with no running owner cannot resolve by waiting. Reject
    # before claiming SSD slots or leasing a GPU pool, without leaking either.
    from sglang.srt.mem_cache.storage.granulekv.sparse_admission import RequestExceedsSparseCapacity
    held = host.alloc(host.available_size()-16)
    with pytest.raises(RequestExceedsSparseCapacity, match='no active owner'):
        manager.try_acquire(Owner('small-host',4),prompt_tokens=32,max_output_tokens=16,
                            record=record,history_tokens=16)
    assert manager.gpu is None and not manager.active and not store.claims
    assert original.admission.auxiliary_reserved == 0
    host.free(held)
