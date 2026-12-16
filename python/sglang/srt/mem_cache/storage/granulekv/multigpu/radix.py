"""Logical SSD prefix matching for the reviewed TP2 DCA model.

The native GPU cache never sees these CPU metadata values. Sparse DCA derives
its vertical/slash indices from the end of each Prefill chunk, so even a page
at the start of the chunk needs the identity of the whole chunk.
"""
from array import array
import json

import torch

from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey

from ..sparse_prefix import SparsePrefixCatalog
from ..sparse_residency import PageKey


class LogicalPrefixes:
    def __init__(self, threshold=32768):
        self.threshold = threshold
        self.tree = RadixCache(CacheInitParams(
            disable=False, req_to_token_pool=None, token_to_kv_pool_allocator=None,
            page_size=16))
        self.records = {}

    def key(self, ids, extra_key, cache_salt):
        sparse = len(ids) > self.threshold
        return RadixKey(array("q", ids), extra_key=json.dumps(
            [extra_key, cache_salt, sparse], sort_keys=True)).page_aligned(16)

    def publish(self, req, record):
        key = self.key(req.origin_input_ids, req.extra_key, req.cache_salt)
        if len(key) != record.tokens:
            raise RuntimeError("cannot publish an incomplete native Prefill")
        # A local record ID is metadata only. It is never a device KV index.
        serial = len(self.records)
        values = torch.full((len(key),), serial, dtype=torch.int64, device="cpu")
        result = self.tree.insert(InsertParams(key=key, value=values))
        if result.prefix_len < len(key):
            self.records[serial] = record

    def match(self, req, *, strict):
        ids = req.origin_input_ids
        key = self.key(ids, req.extra_key, req.cache_salt)
        matched = self.tree.match_prefix(MatchPrefixParams(key=key))
        values = matched.device_indices
        common = len(values)
        if len(ids) > self.threshold:
            # Validate through the entire chunk BEFORE applying the native
            # last-token cap. A truncated final chunk is never a donor.
            common = common // 1024 * 1024
            if strict and common < len(ids):
                return None
        length = min(common, req._compute_max_prefix_len(len(ids)) // 16 * 16)
        if not length:
            return None
        # A split can leave the common portion of the last chunk tagged with
        # the old sibling's ID. Select the donor at the verified chunk end.
        donor_end = common if len(ids) > self.threshold else length
        record = self.records[int(values[donor_end - 1])]
        return record, length

    def clear(self):
        self.tree.reset()
        self.records.clear()


class TPPrefixCatalog(SparsePrefixCatalog):
    def __init__(self, *args, threshold=32768):
        super().__init__(*args)
        self.logical = LogicalPrefixes(threshold)

    def keys(self, token_ids, *, extra_key=None, cache_salt=None):
        sparse = len(token_ids) > self.logical.threshold
        keys = super().keys(token_ids, extra_key=json.dumps(
            [extra_key, sparse], sort_keys=True), cache_salt=cache_salt)
        if not sparse:
            return keys
        if len(token_ids) % 1024:
            raise ValueError("sparse DCA publication requires complete 1024-token chunks")
        pages_per_chunk = 1024 // 16
        return tuple(PageKey(key.namespace, key.identity + ":" +
                             keys[(i // pages_per_chunk + 1) * pages_per_chunk - 1].identity)
                     for i, key in enumerate(keys))

    def reset(self):
        super().reset()
        self.logical.clear()
