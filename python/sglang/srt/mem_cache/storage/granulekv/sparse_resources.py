"""Transactional Sparse resource admission, independent of queue policy.

No I/O is submitted here. A successful claim owns real GPU/host/SSD storage;
None means leave the request queued. Consumers must retire all layer owners
and terminal work before closing the claim. Request identities never collide
with native/Dense or another Sparse generation, even for equal token strings.
"""
import json
from dataclasses import dataclass

from .sparse_admission import RequestExceedsSparseCapacity
from .sparse_host import SparseHostLease
from .sparse_request import SparsePoolLease
from .sparse_residency import CapacityError, Owner, PageKey


@dataclass
class SparseResources:
    manager: object
    owner: Owner
    rid: str
    gpu: SparsePoolLease
    host: SparseHostLease
    indices: object
    keys: dict
    max_tokens: int
    closed: bool = False

    def close(self):
        if self.closed:
            return
        if any(ledger.pages or ledger.tickets or ledger.reservations
               for ledger in self.gpu.ledgers):
            raise RuntimeError("Sparse resources still have owners or unfinished work")
        self.manager.store.retire(self.rid, quiescent=True)
        self.host.close()
        self.gpu.close(quiescent=True)
        self.manager.admission.release(self.owner.request, self.owner.generation)
        del self.manager.active[self.owner.request]
        self.closed = True


class SparseResourceManager:
    def __init__(self, admission, allocator, cache, store, layers, namespace):
        self.admission, self.allocator, self.cache = admission, allocator, cache
        self.store, self.layers, self.namespace = store, layers, namespace
        self.active = {}
        self.last_generation = {}
        self.quarantine = []

    def try_acquire(self, owner, *, prompt_tokens, max_output_tokens):
        existing = self.active.get(owner.request)
        if existing is not None:
            if existing.owner != owner:
                raise RuntimeError("request id reused while Sparse generation is live")
            return existing
        if owner.generation <= self.last_generation.get(owner.request, -1):
            raise RuntimeError("Sparse generation cannot be reused after retirement")
        pages, _ = self.admission.requirements(
            prompt_tokens=prompt_tokens, max_output_tokens=max_output_tokens)
        if pages > self.store.capacity:
            raise RequestExceedsSparseCapacity("request exceeds Sparse SSD capacity")
        reservation = self.admission.try_admit(
            owner.request, owner.generation, prompt_tokens=prompt_tokens,
            max_output_tokens=max_output_tokens)
        if reservation is None:
            return None
        rid = json.dumps(["sparse", self.namespace, owner.request, owner.generation])
        keys = {p: PageKey(self.namespace, json.dumps([rid, p]), owner) for p in range(pages)}
        gpu = host = None
        claimed = False
        try:
            claimed = self.store.claim(rid, [k.storage_key for k in keys.values()])
            if not claimed:
                raise CapacityError("SSD capacity is temporarily held")
            gpu = SparsePoolLease(self.allocator, reservation.gpu_pages, self.layers)
            host = SparseHostLease(self.cache, gpu.ledgers)
            indices = host.allocate(pages)
        except CapacityError:
            if host is not None:
                host.close()
            if gpu is not None:
                gpu.close(quiescent=True)
            if claimed:
                self.store.retire(rid, quiescent=True)
            self.admission.release(owner.request, owner.generation)
            return None
        except BaseException:
            # Unknown allocator errors must retain backing for diagnosis.
            self.quarantine.append((owner, rid, gpu, host))
            raise
        resource = SparseResources(self, owner, rid, gpu, host, indices, keys,
                                   prompt_tokens + max_output_tokens)
        self.active[owner.request] = resource
        self.last_generation[owner.request] = owner.generation
        return resource
