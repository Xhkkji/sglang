from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.mem_cache.base_prefix_cache import IncLockRefResult
from sglang.srt.mem_cache.storage.granulekv.sparse_host import SparseHostLease
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import (
    LayerResidency, Owner, PageKey, Transfer,
)


class HostCache:
    """Small allocation/lock double; tests exercise cross-layer lifetime rules."""
    page_size = 16

    def __init__(self):
        self.node = SimpleNamespace(backuped=True, write_through_pending_id=None)
        self.tree_core = self
        self.host_pool_group = SimpleNamespace(
            anchor_entry=SimpleNamespace(host_pool=self),
            alloc=self.alloc,
            free=self.free,
        )
        self.locks = 0
        self.freed = []
        self.data = {}
        self.next_index = 64

    def resolve_node_handle(self, node_id):
        return self.node

    def build_storage_backup_spec(self, node_id, prefix):
        assert self.locks == 1
        return SimpleNamespace(host_value=torch.arange(16, 48))

    def inc_host_lock_ref(self, node_id):
        self.locks += 1
        return IncLockRefResult()

    def dec_host_lock_ref(self, node_id, params):
        self.locks -= 1
        assert self.locks >= 0

    def alloc(self, count):
        indices = torch.arange(self.next_index, self.next_index + count)
        self.next_index += count
        return indices

    def free(self, indices):
        self.freed.extend(indices.tolist())

    def get_data_page(self, index, flat=True):
        return torch.full((32,), index, dtype=torch.float32)

    def set_from_flat_data_page(self, index, page):
        self.data[index] = page.clone()


def test_two_requests_copy_shared_prefix_without_owning_native_host_pages():
    cache = HostCache()
    leases = [SparseHostLease(cache, [LayerResidency([1])]) for _ in range(2)]
    copies = []
    for lease in leases:
        copied = lease.borrow(7)
        start = 64 + len(copies) * 32
        assert copied.tolist() == list(range(start, start + 32))
        assert lease.borrow(7).data_ptr() == copied.data_ptr()
        copies.append(copied)
    assert cache.locks == 0
    assert copies[0].data_ptr() != copies[1].data_ptr()
    assert cache.data[64].tolist() == [16.] * 32
    assert cache.data[96].tolist() == [16.] * 32
    leases[0].close()
    leases[0].close()
    assert cache.locks == 0 and cache.freed == list(range(64, 96))
    leases[1].close()
    assert cache.locks == 0 and cache.freed == list(range(64, 128))


def test_cancel_does_not_release_host_destination_used_by_another_layer():
    cache = HostCache()
    ledgers = [LayerResidency([1]) for _ in range(2)]
    lease = SparseHostLease(cache, ledgers)
    lease.allocate(1)
    owner = Owner('a', 1)
    key = PageKey('mix', 'tail', owner)
    ledger = ledgers[1]
    ledger.acquire(key, owner, 4, valid_tokens=0)
    ledger.complete(ledger.begin_write(key, owner, 1), success=True)
    pending = ledger.begin_transfer(key, Transfer.D2H)
    ledger.release_owner(owner)
    with pytest.raises(RuntimeError, match='referenced'):
        lease.close()
    assert not cache.freed
    ledger.complete(pending, success=True)
    ledger.discard_cancelled_private(key)
    lease.close()
    assert cache.freed == list(range(64, 80))


def test_borrow_during_backup_and_use_after_close_are_rejected():
    cache = HostCache()
    lease = SparseHostLease(cache, [LayerResidency([1])])
    cache.node.write_through_pending_id = 99
    with pytest.raises(RuntimeError, match='incomplete'):
        lease.borrow(7)
    assert cache.locks == 0
    lease.close()
    with pytest.raises(RuntimeError, match='closed'):
        lease.allocate(1)


@pytest.mark.parametrize('evictable',[True,False])
def test_shared_host_pressure_uses_native_eviction_without_freeing_native_slots(evictable):
    from sglang.srt.mem_cache.storage.granulekv.sparse_residency import CapacityError
    cache=HostCache()
    cache.host_pool_group.alloc=Mock(side_effect=[None,torch.arange(64,96) if evictable else None])
    cache.host_pool_group.available_size=lambda:16
    cache.evict_host=Mock()
    lease=SparseHostLease(cache,[LayerResidency([1])])
    if evictable:
        assert lease.allocate(2).tolist()==list(range(64,96))
    else:
        with pytest.raises(CapacityError):
            lease.allocate(2)
        assert not lease.owned
    cache.evict_host.assert_called_once_with(16)
    assert not cache.freed
