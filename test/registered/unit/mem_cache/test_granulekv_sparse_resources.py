from types import SimpleNamespace

import pytest
import torch

from sglang.srt.mem_cache.storage.granulekv.sparse_admission import SparseAdmissionController, RequestExceedsSparseCapacity
from sglang.srt.mem_cache.storage.granulekv.sparse_policy import SparseConfig
from sglang.srt.mem_cache.storage.granulekv.sparse_resources import SparseResourceManager
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import Owner, Transfer
from sglang.srt.mem_cache.storage.granulekv.sparse_store import SparseBlockStore


class Pool:
    page_size = 16

    def __init__(self, pages):
        self.free_pages = list(range(1, pages + 1))

    def alloc(self, count):
        n = count // 16
        if n > len(self.free_pages):
            return None
        pages, self.free_pages = self.free_pages[:n], self.free_pages[n:]
        return torch.tensor([p * 16 + i for p in pages for i in range(16)])

    def free(self, indices):
        self.free_pages.extend((indices[::16] // 16).tolist())
        assert len(self.free_pages) == len(set(self.free_pages))


def manager(host=32, gpu=8, ssd=16):
    admission = SparseAdmissionController(host_page_capacity=32, gpu_page_capacity=8,
        config=SparseConfig(budget=1, initial_pages=0, recent_pages=0), query_heads=1, max_query_tokens=1)
    return SparseResourceManager(admission, Pool(gpu),
        SimpleNamespace(page_size=16, host_pool_group=Pool(host)), SparseBlockStore(ssd), 2, 'model/fp16/sparse')


def test_physical_ssd_capacity_is_reserved_before_writes_and_commit_pins_atomically():
    store = SparseBlockStore(3)
    assert store.claim('a', ['a0', 'a1'])
    assert not store.claim('b', ['b0', 'b1'])
    assert store.reserve(['native0', 'native1']) is None
    reservation = store.reserve(['a0'])
    with pytest.raises(RuntimeError):
        store.retire('a', quiescent=True)
    store.commit(reservation, True)
    assert store.locations('a', ['a0']) == [reservation['a0']]
    assert store.entries['a0'].pins == 1
    assert store.reserve(['native0', 'native1']) is None
    with pytest.raises(RuntimeError):
        store.reset()
    store.retire('a', quiescent=True)
    assert len(set(store.free)) == 3


def test_failed_write_retains_capacity_and_readers_prevent_retirement():
    store = SparseBlockStore(2)
    assert store.claim('a', ['a0', 'a1'])
    store.commit(store.reserve(['a0']), False)
    assert not store.free and not store.entries
    store.commit(store.reserve(['a0']), True)
    store.lookup('reader', ['a0'])
    with pytest.raises(RuntimeError):
        store.retire('a', quiescent=True)
    store.release('reader')
    with pytest.raises(RuntimeError):
        store.retire('a', quiescent=False)
    store.retire('a', quiescent=True)
    assert len(store.free) == 2


@pytest.mark.parametrize('host,gpu', [(1, 8), (32, 1)])
def test_pool_pressure_rolls_back_ssd_and_budget(host, gpu):
    m = manager(host=host, gpu=gpu)
    assert m.try_acquire(Owner('a', 1), prompt_tokens=32, max_output_tokens=16) is None
    assert not m.store.claims and len(m.store.free) == 16
    assert not m.admission.active and not m.active
    assert len(m.allocator.free_pages) == gpu
    assert len(m.cache.host_pool_group.free_pages) == host


def test_request_waits_then_admits_and_reused_generation_is_rejected():
    m = manager(ssd=3)
    a = m.try_acquire(Owner('a', 1), prompt_tokens=32, max_output_tokens=16)
    assert a and not m.admission.allows_retraction('a', 1)
    assert m.try_acquire(Owner('b', 1), prompt_tokens=32, max_output_tokens=16) is None
    a.close()
    a.close()
    with pytest.raises(RuntimeError, match='generation'):
        m.try_acquire(Owner('a', 1), prompt_tokens=32, max_output_tokens=16)
    b = m.try_acquire(Owner('a', 2), prompt_tokens=32, max_output_tokens=16)
    assert set(k.storage_key for k in a.keys.values()).isdisjoint(k.storage_key for k in b.keys.values())
    b.close()
    with pytest.raises(RequestExceedsSparseCapacity):
        m.try_acquire(Owner('long', 1), prompt_tokens=64, max_output_tokens=16)


def test_cancellation_keeps_real_resources_until_every_layer_is_drained():
    m = manager()
    a = m.try_acquire(Owner('a', 1), prompt_tokens=32, max_output_tokens=16)
    ledger = a.gpu.ledgers[1]
    key = a.keys[0]
    ledger.acquire(key, a.owner, int(a.indices[0])//16, host_ready=True)
    pending = ledger.begin_transfer(key, Transfer.H2D)
    ledger.release_owner(a.owner)
    with pytest.raises(RuntimeError, match='unfinished'):
        a.close()
    assert m.store.claims and m.admission.active
    ledger.complete(pending, success=True)
    ledger.discard_cancelled_private(key)
    a.close()
    assert len(m.allocator.free_pages) == 8 and len(m.cache.host_pool_group.free_pages) == 32
    assert not m.store.claims and not m.admission.active


def test_unknown_allocator_failure_is_not_silently_requeued():
    m = manager()
    def fail(count):
        raise RuntimeError('unknown allocator failure')
    m.cache.host_pool_group.alloc = fail
    with pytest.raises(RuntimeError, match='unknown allocator'):
        m.try_acquire(Owner('a', 1), prompt_tokens=32, max_output_tokens=16)
    assert m.quarantine and m.store.claims and m.admission.active
    assert len(m.allocator.free_pages) < 8


def test_summary_workspace_budget_blocks_admission_and_returns_after_retirement():
    config = SparseConfig(budget=1, initial_pages=0, recent_pages=0)
    admission = SparseAdmissionController(host_page_capacity=128, gpu_page_capacity=128,
        config=config, query_heads=1, max_query_tokens=1,
        auxiliary_capacity_bytes=140, summary_bytes_per_page=10,
        workspace_bytes_per_request=100)
    first = admission.try_admit('a', 1, prompt_tokens=32, max_output_tokens=16)
    assert first.auxiliary_bytes == 130 and admission.auxiliary_reserved == 130
    assert admission.try_admit('b', 1, prompt_tokens=32, max_output_tokens=16) is None
    admission.release('a', 1)
    assert admission.auxiliary_reserved == 0
    assert admission.try_admit('b', 1, prompt_tokens=32, max_output_tokens=16)
    with pytest.raises(RequestExceedsSparseCapacity, match='summary/workspace'):
        admission.try_admit('oversized', 1, prompt_tokens=64, max_output_tokens=16)
