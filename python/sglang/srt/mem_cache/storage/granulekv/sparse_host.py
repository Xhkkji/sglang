"""Engine-owned host leases, independent of selection or prefetch timing.

Borrowed immutable pages remain owned by HiCache. Private backing belongs to
this lease. Every participating layer ledger is fixed at construction, so a
caller cannot accidentally prove quiescence using only the current layer.
All methods run on the scheduler thread, like the HiCache tree operations.
"""

import torch

from .sparse_residency import CapacityError


class SparseHostLease:
    def __init__(self, cache, ledgers):
        self.cache = cache
        self.ledgers = tuple(ledgers)
        if (not self.ledgers or cache.page_size != 16
                or any(ledger.page_size != 16 for ledger in self.ledgers)):
            raise ValueError("host lease requires all layer ledgers and page16")
        self.borrowed = {}
        self.owned = []
        self.pages = set()
        self.closed = False

    def _check(self):
        if self.closed:
            raise RuntimeError("host lease is closed")

    def _pages(self, indices):
        rows = indices.detach().cpu().reshape(-1, 16)
        if (not len(rows) or not torch.equal(rows, rows[:, :1] + torch.arange(16))
                or bool((rows[:, 0] % 16).any())):
            raise RuntimeError("host allocator returned malformed page indices")
        pages = tuple((rows[:, 0] // 16).tolist())
        if min(pages) < 0 or len(set(pages)) != len(pages):
            raise RuntimeError("host page indices alias or are negative")
        return pages

    def borrow(self, node_id):
        """Pin one completed native host node; never free its backing directly."""
        self._check()
        if node_id in self.borrowed:
            return self.borrowed[node_id][1]
        node = self.cache.resolve_node_handle(node_id)
        if not node.backuped or node.write_through_pending_id is not None:
            raise RuntimeError("cannot borrow incomplete HiCache host contents")
        spec = self.cache.tree_core.build_storage_backup_spec(node_id, False)
        if spec is None:
            raise RuntimeError("HiCache host node has no backing")
        indices = spec.host_value.clone()
        pages = self._pages(indices)
        if self.pages.intersection(pages):
            raise RuntimeError("host range already leased under another identity")
        lock = self.cache.inc_host_lock_ref(node_id).to_dec_params()
        self.borrowed[node_id] = (lock, indices)
        self.pages.update(pages)
        return indices

    def allocate(self, count):
        self._check()
        if count <= 0:
            raise ValueError("positive host page count required")
        indices = self.cache.host_pool_group.alloc(count * 16)
        if indices is None:
            raise CapacityError("HiCache cannot grant sparse host backing")
        # Keep ownership even if a malformed allocator result fails validation.
        self.owned.append(indices)
        pages = self._pages(indices)
        if self.pages.intersection(pages):
            raise RuntimeError("host allocator reused a leased page")
        self.pages.update(pages)
        return indices

    def close(self):
        if self.closed:
            return
        # Request cancellation alone is insufficient: ledger entries retain
        # their source/destination until terminal I/O and compute completion.
        if any(page.host_slot in self.pages
               for ledger in self.ledgers for page in ledger.pages.values()):
            raise RuntimeError("host backing still referenced by a layer ledger")
        for node_id in list(self.borrowed):
            lock, _ = self.borrowed[node_id]
            self.cache.dec_host_lock_ref(node_id, lock)
            del self.borrowed[node_id]
        while self.owned:
            self.cache.host_pool_group.free(self.owned[-1])
            self.owned.pop()
        self.closed = True
