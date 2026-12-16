"""Native ChunkCache ownership plus an independent GranuleKV lifecycle."""
from sglang.srt.mem_cache.chunk_cache import ChunkCache


class GranuleKVChunkCache(ChunkCache):
    def __init__(self, params):
        super().__init__(params)
        self.granulekv_sparse = None

    def reset(self):
        if self.granulekv_sparse is not None:
            self.granulekv_sparse.reset()
        super().reset()

    def check_hicache_events(self):
        # Scheduler uses this hook for external cache progress too. There is
        # no HiCache tree/controller or layer-done counter in this adapter.
        sparse = self.granulekv_sparse
        if sparse is not None and not sparse.runtime.closed:
            sparse.runtime.check()
            completion = getattr(sparse.resources, 'layer_completions', None)
            if completion is not None:
                completion.progress(wait=False)

    def release_host_resources(self):
        sparse = self.granulekv_sparse
        if sparse is not None and not self.granulekv_host_resources.closed:
            sparse.close()
            self.granulekv_host_resources.close(sparse.runtime)
