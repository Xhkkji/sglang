from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.mem_cache.storage.granulekv.sparse_engine import SparseEngineCoordinator
from sglang.srt.mem_cache.storage.granulekv.sparse_admission import RequestExceedsSparseCapacity
from sglang.srt.mem_cache.storage.granulekv.sparse_session import Phase


def coordinator():
    c = SparseEngineCoordinator(None, None, None, None, None, None)
    return c


def test_oversized_request_uses_native_error_response_without_worker_failure():
    c = coordinator()
    c._admit = Mock(side_effect=RequestExceedsSparseCapacity('too large'))
    req = SimpleNamespace(to_finish=None, set_finish_with_abort=Mock())
    assert c.admit(req)
    req.set_finish_with_abort.assert_called_once_with('too large')
    assert c.stats['rejected']==1
    c._admit = Mock(side_effect=RuntimeError('I/O state unknown'))
    with pytest.raises(RuntimeError, match='unknown'):
        c.admit(req)


def test_waiting_release_does_not_free_native_prefill_row():
    c = coordinator()
    session = SimpleNamespace(phase=Phase.RESERVED,close=Mock(),counters=Counter(),prefetch=None,mixed_transport=None)
    req = SimpleNamespace(rid='r')
    c.sessions['r'], c.backends['r'] = session, object()
    c.release_waiting(req)
    session.close.assert_called_once_with(cancelled=True)
    assert not c.sessions and not c.backends
    assert not c.release(req)


def test_decode_progress_is_logical_and_native_locations_are_absent():
    c = coordinator()
    req = SimpleNamespace(rid='r',granulekv_sparse_owner=c,
                          kv=SimpleNamespace(kv_committed_len=127,kv_allocated_len=127))
    session = SimpleNamespace(state=SimpleNamespace(history_tokens=127),begin=Mock())
    c.sessions['r'] = session
    batch = SimpleNamespace(reqs=[req],seq_lens_cpu=torch.tensor([127]))
    assert c.prepare_decode(batch) is None
    session.begin.assert_called_once_with(1)
    assert req.kv.kv_committed_len==req.kv.kv_allocated_len==128
    with pytest.raises(RuntimeError,match='disagree'):
        c.prepare_decode(batch)


def test_release_failure_retains_row_owner_and_session():
    c = coordinator()
    c.tree = SimpleNamespace(req_to_token_pool=SimpleNamespace(free=Mock()))
    req = SimpleNamespace(rid='r',granulekv_sparse_owner=c,kv=SimpleNamespace(mark_kv_released=Mock()))
    session=SimpleNamespace(close=Mock(side_effect=RuntimeError('pending DMA')),counters=Counter(),prefetch=None,mixed_transport=None)
    c.sessions['r'],c.backends['r']=session,object()
    with pytest.raises(RuntimeError,match='DMA'):
        c.release(req)
    c.tree.req_to_token_pool.free.assert_not_called()
    assert req.granulekv_sparse_owner is c and c.sessions['r'] is session
    session.close = Mock()
    assert c.release(req)
    c.tree.req_to_token_pool.free.assert_called_once_with(req)
    req.kv.mark_kv_released.assert_called_once()
    assert req.granulekv_sparse_owner is None and not c.sessions
