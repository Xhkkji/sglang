"""Shared immutable layer residency; only request tails own private backing.

The native allocator leases the physical cross-layer pool once. Logical maps
and consumer events remain in the existing LayerResidency state machine.
"""
from dataclasses import dataclass
import json

import torch

from .host_resources import host_resources

from .sparse_request import SparsePoolLease
from .sparse_residency import CapacityError, PageKey
from .sparse_admission import RequestExceedsSparseCapacity


@dataclass
class SharedResources:
    manager: object
    owner: object
    rid: str
    gpu: object
    indices: object
    keys: dict
    max_tokens: int
    private_indices: object
    auxiliary_bytes: int = 0
    shared: bool = True
    closed: bool = False

    def close(self):
        if self.closed:
            return
        self.manager.retire(self)
        self.closed = True


class SharedSparseResourceManager:
    def __init__(self, original, catalog, gpu_pages=2135):
        self.admission = original.admission
        self.allocator, self.cache, self.store = original.allocator, original.cache, original.store
        self.layers, self.namespace = original.layers, original.namespace
        self.catalog, self.gpu_pages = catalog, gpu_pages
        self.active, self.quarantine = {}, []
        self.host_indices = {}
        self.tail_limit = getattr(self.admission, "bounded_tail", 0)
        self.history = None
        from .sparse_tail import TailWriteback
        self.tail_writeback = TailWriteback(self)
        self.gpu = None
        from .sparse_completion import LayerCompletionQueue
        self.layer_completions = LayerCompletionQueue()

    def ensure_pool(self):
        if self.gpu is None:
            self.gpu = SparsePoolLease(self.allocator, self.gpu_pages, self.layers)
            if self.tail_limit:
                from .bounded_cache import HistoryPool
                self.history = HistoryPool(host_resources(self.cache), self.gpu.ledgers,
                                           self.tail_limit, self.catalog.runtime.gpu.layer_bytes[0])

    def try_acquire(self, owner, *, prompt_tokens, max_output_tokens, record, history_tokens):
        pages, working = self.admission.requirements(prompt_tokens=prompt_tokens,max_output_tokens=max_output_tokens,
            ssd_history=history_tokens//16 if self.tail_limit else 0)
        if working * (len(self.active)+1) > self.gpu_pages:
            return None
        auxiliary = self.admission.auxiliary_bytes(pages)
        if self.admission.auxiliary_reserved + auxiliary > self.admission.auxiliary_capacity:
            return None
        if history_tokens % 16 or not 0 <= history_tokens <= record.tokens:
            raise ValueError('restore history must be complete immutable pages')
        n = history_tokens//16
        if pages-n <= 0:
            raise ValueError('restore must reserve a private recompute/output tail')
        shared = record.keys[:n]
        rid = json.dumps(['shared-sparse',owner.request,owner.generation])
        keys = dict(enumerate(shared))
        keys.update((p,PageKey(self.namespace,json.dumps([rid,p]),owner)) for p in range(n,pages))
        if self.tail_limit:
            if pages-n > self.tail_limit:
                raise RequestExceedsSparseCapacity("private tail exceeds bounded reservation")
            if pages-n + sum(len(r.private_indices)//16 for r in self.active.values()) > self.tail_limit:
                return None
        missing = [] if self.tail_limit else [key for key in shared if key not in self.host_indices]
        required = (len(missing)+pages-n)*16
        if required > host_resources(self.cache).available_size():
            if not self.active:
                raise RequestExceedsSparseCapacity(
                    'shared host backing is full with no active owner to release; reset cache or increase host budget')
            return None
        if pages-n+len(shared) > self.store.capacity:
            raise RequestExceedsSparseCapacity('restore exceeds approved SSD capacity')
        if not self.store.claim_shared(rid,[k.storage_key for k in shared],
                                       [keys[p].storage_key for p in range(n,pages)]):
            return None
        private = None
        try:
            self.ensure_pool()
            for key in missing:
                indices = host_resources(self.cache).alloc(16)
                self.host_indices[key] = indices
            private = host_resources(self.cache).alloc((pages-n)*16)
            if private is None:
                raise RuntimeError("private tail allocation failed after admission")
            # In bounded mode only private pages have a cross-layer address.
            indices = (private if self.tail_limit else
                       torch.cat([self.host_indices[k] for k in shared]+[private]))
            for p,key in enumerate(shared):
                for ledger in self.gpu.ledgers:
                    if key not in ledger.pages:
                        ledger.acquire(key,owner,None if self.tail_limit else int(indices[p*16])//16,ssd_ready=True)
                    else:
                        ledger.acquire(key,owner,ledger.pages[key].host_slot if self.tail_limit else int(indices[p*16])//16)
            resource = SharedResources(self,owner,rid,self.gpu,indices,keys,
                                       prompt_tokens+max_output_tokens,private,auxiliary)
            self.admission.auxiliary_reserved += auxiliary
            if self.history:
                s = self.history.stats
                s["private"] += pages-n
                s["private_peak"] = max(s["private_peak"], s["private"])
            self.active[owner.request] = resource
            return resource
        except CapacityError:
            self.store.retire_shared(rid)
            if private is not None:
                host_resources(self.cache).free(private)
            return None
        except BaseException:
            self.quarantine.append((owner,rid,private))
            raise

    def retire(self, resource):
        for ledger in self.gpu.ledgers:
            own = [key for key in resource.keys.values() if key in ledger.pages]
            if any(ledger.pages[k].pending or ledger.pages[k].readers or ledger.pages[k].reservations for k in own):
                raise RuntimeError('request release has pending shared/private use')
            ledger.release_owner(resource.owner)
            for key in own:
                if key.private_owner == resource.owner:
                    ledger.discard_cancelled_private(key)
        if self.history:
            self.history.stats["private"] -= len(resource.private_indices)//16
        self.tail_writeback.retire(resource.rid)
        self.store.retire_shared(resource.rid)
        host_resources(self.cache).free(resource.private_indices)
        self.admission.auxiliary_reserved -= resource.auxiliary_bytes
        del self.active[resource.owner.request]

    def clear(self, *, host):
        self.layer_completions.progress(wait=True)
        if self.active or self.quarantine:
            raise RuntimeError('cannot clear live shared resources')
        if self.gpu is None:
            return
        for ledger in self.gpu.ledgers:
            if ledger.tickets or ledger.reservations or any(p.owners or p.dirty for p in ledger.pages.values()):
                raise RuntimeError('cannot evict in-flight shared history')
            for page in ledger.pages.values():
                page.gpu_slot = None
                page.gpu_ready = False
            ledger.free = list(self.gpu.pages)
            if ledger.history:
                ledger.history.gpu_lru = None
                ledger.history.hot.clear()
        if host:
            self.gpu.close(quiescent=True)
            self.gpu = None
            for indices in self.host_indices.values():
                host_resources(self.cache).free(indices)
            self.host_indices.clear()
            if self.history:
                self.history.release()
                self.history = None
