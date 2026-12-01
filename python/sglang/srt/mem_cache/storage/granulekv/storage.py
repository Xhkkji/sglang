"""HiCache host-page API sharing the coordinator's single runtime/directory.

Not registered as a second CacheController L3 backend: stock prefetch threads
would otherwise compete with the mixed restore coordinator for page ownership.
Callers retain host slots until completion, and on error until runtime.close().
"""

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    PoolName,
    PoolTransferResult,
)


class GranuleKVStorage(HiCacheStorage):
    def __init__(self, runtime):
        self.runtime = runtime

    def write_async(self, keys, host_indices):
        self._validate(keys, host_indices)
        return self.runtime.write_async(keys, host_indices)

    def _validate(self, keys, indices):
        if indices is None or indices.numel() != len(keys) * self.runtime.page_size:
            raise ValueError("Expected one host page per storage key")

    def batch_get_v1(self, keys, host_indices, extra_info=None):
        self._validate(keys, host_indices)
        return self.runtime.read_host(keys, host_indices)

    def batch_set_v1(self, keys, host_indices, extra_info=None):
        success = self.write_async(keys, host_indices).result(timeout=120)
        return [success] * len(keys)

    def _batch_v2(self, transfers, operation, extra_info):
        if len(transfers) != 1 or transfers[0].name != PoolName.KV:
            raise ValueError("GranuleKV currently supports only the full MHA KV pool")
        transfer = transfers[0]
        return {
            PoolName.KV: operation(transfer.keys, transfer.host_indices, extra_info)
        }

    def batch_get_v2(self, transfers, extra_info=None):
        return self._batch_v2(transfers, self.batch_get_v1, extra_info)

    def batch_set_v2(self, transfers, extra_info=None):
        return self._batch_v2(transfers, self.batch_set_v1, extra_info)

    def exists(self, key):
        self.runtime.check()
        with self.runtime.store.lock:
            entry = self.runtime.store.entries.get(key)
            return entry is not None and entry.valid

    def batch_exists_v2(self, keys, pool_transfers=None, extra_info=None):
        if pool_transfers:
            raise ValueError("Auxiliary pools are not supported")
        count = self.batch_exists(keys, extra_info)
        return PoolTransferResult(count, {}, list(range(1, count + 1)))

    def get_stats(self):
        return dict(self.runtime.stats)

    def clear(self):
        raise RuntimeError("Reset through the coordinator to release page owners first")

    def get(self, *args, **kwargs):
        raise NotImplementedError("Use registered host indices with batch_get_v1/v2")

    batch_get = get
    set = get
    batch_set = get
