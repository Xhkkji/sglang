"""Committed SSD prefixes, independent of GPU/CPU KV residency.

Populate uses native Prefill pages and temporary host staging, never a Sparse
GPU working set. Only metadata survives the staging lease. This directory is
process-local by default. An explicit persistent_prefix import may rebuild it
only after checking model identity, metadata and real SSD payload; raw bytes
alone never establish a reusable prefix.
"""

from dataclasses import dataclass

import hashlib
import json

import torch

from .host_resources import host_resources

from .precision import tensor_bytes
from .sparse_policy import page_envelopes
from .sparse_residency import CapacityError, PageKey


@dataclass(frozen=True)
class CommittedPrefix:
    keys: tuple
    tokens: int
    summaries: torch.Tensor
    payload_sha256: tuple
    lease: str


class SparsePrefixCatalog:
    def __init__(self, cache, runtime, namespace):
        self.cache, self.runtime, self.namespace = cache, runtime, namespace
        self.records = {}
        self.active_records = None
        self.failed_staging = []
        self.generation = 0

    def keys(self, token_ids, *, extra_key=None, cache_salt=None):
        from sglang.srt.mem_cache.radix_cache import RadixKey
        from sglang.srt.mem_cache.utils import get_hash_str

        key = RadixKey(token_ids, extra_key=extra_key, cache_salt=cache_salt).page_aligned(16)
        # Radix storage hashes are token chained. Salt/extra_key must also be
        # present in our external namespace, not merely in the tree lookup.
        namespace = json.dumps([self.namespace, extra_key, cache_salt], sort_keys=True)
        return tuple(PageKey(namespace, value) for value in get_hash_str(key, page_size=16))

    def populate(self, req, pool, native_indices):
        if self.failed_staging:
            raise RuntimeError('failed populate retains staging until DMA-safe shutdown')
        if len(native_indices) != len(req.origin_input_ids):
            raise ValueError('populate must capture exactly the completed input Prefill')
        keys = self.keys(req.origin_input_ids, extra_key=req.extra_key, cache_salt=req.cache_salt)
        if not keys:
            raise ValueError('populate requires at least one complete page')
        identity = tuple(key.storage_key for key in keys)
        if identity in self.records:
            return self.records[identity]
        if len(keys) > self.runtime.store.capacity:
            raise CapacityError('populate exceeds the approved SSD region')
        count = len(keys) * 16
        indices = host_resources(self.cache).allocate(count)
        if indices is None:
            raise CapacityError('populate cannot acquire host staging')
        self.failed_staging.append(indices)
        host = self.runtime.host_pool
        summaries, digests = [], []
        for layer in range(pool.layer_num):
            k, v = pool.get_kv_buffer(layer)
            host.k_buffer[layer][indices] = k[native_indices[:count].long()].cpu()
            host.v_buffer[layer][indices] = v[native_indices[:count].long()].cpu()
            staged_k, staged_v = host.k_buffer[layer][indices], host.v_buffer[layer][indices]
            summaries.append(page_envelopes(staged_k))
            digests.append(hashlib.sha256(tensor_bytes(staged_k) + tensor_bytes(staged_v)).hexdigest())
        torch.cuda.current_stream(pool.k_buffer[0].device).synchronize()
        if not self.runtime.write_async(identity, indices).result(timeout=120):
            # No submission was made when the directory declines capacity.
            host_resources(self.cache).free(indices)
            self.failed_staging.pop()
            raise CapacityError('SSD directory cannot reserve the populate prefix')
        self.runtime.drain()
        self.generation += 1
        lease = f'populate-prefix:{self.generation}'
        found = self.runtime.store.lookup(lease, identity)
        if len(found) != len(keys):
            raise RuntimeError('populate commit did not publish the complete SSD prefix')
        record = CommittedPrefix(keys, count, torch.stack(summaries), tuple(digests), lease)
        self.records[identity] = record
        host_resources(self.cache).free(indices)
        self.failed_staging.pop()
        return record

    def match_restore(self, keys, limit):
        """Existing complete-page restore matching, shared with shadow observers.

        Caller supplies the native request prefix limit rounded to page16.
        This only inspects the catalog: no new radix semantics or SSD pin.
        """
        # The native cacheable limit excludes the current query suffix. A
        # changed token outside that limit must neither invalidate verified
        # history nor be reused as a committed tail. All compared keys remain
        # full-prefix chained, including model/cache isolation namespaces.
        candidates = []
        active = getattr(self, "active_records", None)
        records = (self.records.values() if active is None
                   else (record for key, record in self.records.items() if key in active))
        for record in records:
            pages = min(len(record.keys), len(keys), max(0, limit//16))
            if pages and record.keys[:pages] == keys[:pages]:
                candidates.append((record, pages*16))
        return max(candidates, key=lambda item: item[1], default=None)

    def verify(self):
        """Explicit diagnostic: real SSD readback after all KV caches are clear."""
        if self.failed_staging:
            raise RuntimeError('cannot verify a failed populate')
        checked = 0
        for record in self.records.values():
            indices = host_resources(self.cache).alloc(record.tokens)
            if indices is None:
                raise CapacityError('readback requires temporary host staging')
            self.failed_staging.append(indices)
            keys = [key.storage_key for key in record.keys]
            host = self.runtime.host_pool
            for layer in range(self.runtime.pool.layer_num):
                host.k_buffer[layer][indices] = float('nan')
                host.v_buffer[layer][indices] = float('nan')
            if not all(self.runtime.read_host(keys, indices)):
                raise RuntimeError('committed populate page disappeared')
            for layer, expected in enumerate(record.payload_sha256):
                k, v = host.k_buffer[layer][indices], host.v_buffer[layer][indices]
                actual = hashlib.sha256(tensor_bytes(k) + tensor_bytes(v)).hexdigest()
                if actual != expected:
                    raise RuntimeError(f'SSD populate readback mismatch at layer {layer}')
                observer = getattr(self, "verified_keys", None)
                if observer is not None:
                    observer(record, layer, k)
            self.runtime.drain()
            host_resources(self.cache).free(indices)
            self.failed_staging.pop()
            checked += len(keys)
        return checked

    def reset(self):
        if self.failed_staging:
            raise RuntimeError('cannot clear prefix metadata with unknown DMA')
        self.runtime.drain()
        for record in self.records.values():
            self.runtime.store.release(record.lease)
        self.records.clear()
        self.active_records = None

    def report(self):
        return dict(prefixes=len(self.records), pages=sum(len(r.keys) for r in self.records.values()),
                    summary_bytes=sum(r.summaries.numel()*r.summaries.element_size() for r in self.records.values()),
                    retained_kv_payload_bytes=0, failed_staging=len(self.failed_staging))
