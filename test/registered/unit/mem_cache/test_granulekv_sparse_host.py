from types import SimpleNamespace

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
        self.host_pool_group = self
        self.locks = 0
        self.freed = []

    def resolve_node_handle(self, node_id):
        return self.node

    def build_storage_backup_spec(self, node_id, prefix):
        return SimpleNamespace(host_value=torch.arange(16, 48))

    def inc_host_lock_ref(self, node_id):
        self.locks += 1
        return IncLockRefResult()

    def dec_host_lock_ref(self, node_id, params):
        self.locks -= 1
        assert self.locks >= 0

    def alloc(self, count):
        return torch.arange(64, 64 + count)

    def free(self, indices):
        self.freed.extend(indices.tolist())


def test_two_requests_borrow_same_prefix_without_freeing_native_host_pages():
    cache = HostCache()
    leases = [SparseHostLease(cache, [LayerResidency([1])]) for _ in range(2)]
    for lease in leases:
        assert lease.borrow(7).tolist() == list(range(16, 48))
        lease.borrow(7)  # idempotent per lease, independent between requests
    assert cache.locks == 2
    leases[0].close()
    leases[0].close()
    assert cache.locks == 1 and not cache.freed
    leases[1].close()
    assert cache.locks == 0 and not cache.freed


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
