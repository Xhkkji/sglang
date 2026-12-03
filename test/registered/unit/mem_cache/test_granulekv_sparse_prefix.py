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
