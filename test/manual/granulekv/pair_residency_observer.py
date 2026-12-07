"""Constant-cost allocation/eviction counters; never alter victim selection."""
import json
from pathlib import Path


def install():
    from collections import Counter
    from sglang.srt.mem_cache.storage.granulekv.sparse_residency import LayerResidency
    from sglang.srt.managers.scheduler import Scheduler
    counts = Counter()
    allocate = LayerResidency._allocate_gpu
    def observed(self,page,**kwargs):
        missing = page.gpu_slot is None
        victim = allocate(self,page,**kwargs)
        if missing:
            counts['observed_gpu_allocations'] += 1
            counts['observed_gpu_evictions'] += int(victim is not None)
        return victim
    LayerResidency._allocate_gpu = observed
    control = Scheduler.granulekv_experiment
    def report(self,action,report_path=None):
        result = control(self,action,report_path)
        if report_path is not None:
            path = Path(report_path)
            data = json.loads(path.read_text())
            data['stats'].update(counts)
            path.write_text(json.dumps(data,indent=2)+'\n')
        return result
    Scheduler.granulekv_experiment = report
