"""Test-only idle eviction/counters. No oracle, KV copies or policy replacement."""
import json
from pathlib import Path


def install():
    import torch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams

    original = Scheduler.run_batch
    def run_batch(self, batch, *args, **kwargs):
        counts = getattr(self, '_dense_bench_counts', None)
        if counts is None:
            counts = self._dense_bench_counts = {}
        key = f'{batch.forward_mode.name}_b{len(batch.reqs)}'
        counts[key] = counts.get(key, 0) + 1
        return original(self, batch, *args, **kwargs)
    Scheduler.run_batch = run_batch

    def control(self, action, report_path):
        if not self.is_fully_idle():
            raise RuntimeError('experiment boundary requires an idle engine')
        cache = self.tree_cache
        coordinator = cache.granulekv
        assert coordinator is not None and coordinator.policy.name == 'dense'
        coordinator.drain()
        torch.cuda.synchronize()
        host = cache.host_pool_group.anchor_entry.host_pool
        if action in ('cold', 'hot'):
            cache.evict(EvictParams(num_tokens=cache.evictable_size()))
            if action == 'cold':
                cache.evict_host(host.size)
            assert self.token_to_kv_pool_allocator.available_size() == coordinator.runtime.pool.size
            if action == 'cold':
                assert cache.host_pool_group.available_size() == host.size
        elif action != 'status':
            raise ValueError(action)
        cache.sanity_check()
        report = dict(io=dict(coordinator.runtime.stats),
            stats=dict(getattr(self, '_dense_bench_counts', {})),
            gpu_free=self.token_to_kv_pool_allocator.available_size(),
            gpu_size=coordinator.runtime.pool.size,
            host_free=cache.host_pool_group.available_size(), host_size=host.size,
            ssd_pages=len(coordinator.runtime.store.entries),
            overlap=self.enable_overlap)
        Path(report_path).write_text(json.dumps(report, indent=2)+'\n')
    Scheduler.dense_benchmark_control = control
