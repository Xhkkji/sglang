"""Experiment-only GPU capacity override and real eviction observation.

No selection, admission bound, IO or lifecycle replacement. B1 leases 965
pages, distinct-document B2 leases 1930; only an idle cold boundary resizes.
The production manager owns the pool; every eviction calls the original allocator.
Run through bench_granulekv_mix.py --pressure, never in performance samples.
"""
from collections import Counter
import json
from pathlib import Path


GPU_PAGES = 1930  # B2: 2 * (28 heads * 32 + 2 initial + 2 recent + 65 Extend).
SINGLE_GPU_PAGES = GPU_PAGES // 2


class PressureObserver:
    def __init__(self):
        self.gpu_pages = GPU_PAGES
        self.reset()
        self.step = None

    def reset(self):
        self.counts = Counter()
        self.steps = Counter()
        self.seen = {}  # Ledger identity -> page epochs allocated since reset.

    def allocate(self, original, ledger, page, **kwargs):
        if ledger.capacity != self.gpu_pages or page.gpu_slot is not None:
            return original(ledger, page, **kwargs)
        victim = None
        previous_slot = None
        if not ledger.free:
            candidates = [p for p in ledger.pages.values()
                          if p.gpu_slot is not None and p.pending is None and not p.readers
                          and not p.reservations and not p.dirty and (p.host_ready or p.ssd_ready)]
            if candidates:
                victim = min(candidates, key=lambda p: p.last_used)
                previous_slot = victim.gpu_slot
        result = original(ledger, page, **kwargs)
        seen = self.seen.setdefault(ledger.identity, set())
        if page.epoch in seen:
            self.counts['reallocations'] += 1
        seen.add(page.epoch)
        self.counts['allocations'] += 1
        if victim is not None:
            assert victim.gpu_slot is None and not victim.gpu_ready
            assert page.gpu_slot == previous_slot
            self.counts['evictions'] += 1
            if self.step is not None:
                self.steps[self.step] += 1
        return result

    def report(self):
        return dict(gpu_pages=self.gpu_pages, counts=dict(self.counts),
                    eviction_steps=dict(sorted(self.steps.items())),
                    diagnostic=True, performance_eligible=False)


def require_coverage(report, output_tokens):
    """A smaller configured pool alone is NOT evidence of eviction pressure."""
    assert report['gpu_pages'] in (SINGLE_GPU_PAGES, GPU_PAGES)
    assert report['counts'].get('evictions', 0) > 0, 'pressure gate observed no eviction'
    assert report['counts'].get('reallocations', 0) > 0, 'pressure gate observed no reload'
    steps = [int(step) for step, count in report['eviction_steps'].items() if count]
    assert len(steps) >= 2, 'eviction only occurred in one step'
    if output_tokens == 512:
        assert max(steps) >= 256, 'no sustained eviction in latter half of decode'


def resize_idle_pool(resources, budget, observer):
    if budget not in (SINGLE_GPU_PAGES, GPU_PAGES):
        raise ValueError('unsupported pressure budget')
    if hasattr(resources, 'gpu_pages'):
        if resources.gpu is not None or resources.active or resources.quarantine:
            raise RuntimeError('pressure budget change requires released idle resources')
        resources.gpu_pages = budget
    observer.gpu_pages = budget
    observer.reset()


def install():
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.storage.granulekv.sparse_residency import LayerResidency
    from sglang.srt.mem_cache.storage.granulekv.sparse_session import SparseSession
    from sglang.srt.mem_cache.storage.granulekv.sparse_shared import SharedSparseResourceManager

    observer = PressureObserver()
    original_init = SharedSparseResourceManager.__init__
    original_allocate = LayerResidency._allocate_gpu
    original_prepare = SparseSession.prepare_layer
    original_control = Scheduler.granulekv_experiment

    def initialize(self, original, catalog, gpu_pages=2135):
        assert gpu_pages == 2135, 'production GPU budget changed; re-review pressure gate'
        bound = original.admission.config.working_set_bound(
            original.admission.query_heads, original.admission.max_query_tokens)
        assert bound == SINGLE_GPU_PAGES, 'production admission bound changed'
        original_init(self, original, catalog, gpu_pages=observer.gpu_pages)

    def allocate(self, page, **kwargs):
        return observer.allocate(original_allocate, self, page, **kwargs)

    def prepare(self, request, *args, **kwargs):
        previous = observer.step
        observer.step = request.step
        try:
            return original_prepare(self, request, *args, **kwargs)
        finally:
            observer.step = previous

    def control(self, action, report_path=None):
        budget = {'pressure_b1': SINGLE_GPU_PAGES, 'pressure_b2': GPU_PAGES}.get(action)
        if budget is not None:
            # Original cold boundary drains and releases the previous pool.
            # Never resize a live lease or lower admission's working-set bound.
            result = original_control(self, 'cold', report_path)
            resources = self.tree_cache.granulekv_sparse.resources
            resize_idle_pool(resources, budget, observer)
        else:
            result = original_control(self, action, report_path)
        if action in ('cold', 'hot'):
            observer.reset()
        if report_path is not None:
            path = Path(report_path)
            report = json.loads(path.read_text())
            report['pressure'] = observer.report()
            path.write_text(json.dumps(report, indent=2)+'\n')
        return result

    SharedSparseResourceManager.__init__ = initialize
    LayerResidency._allocate_gpu = allocate
    SparseSession.prepare_layer = prepare
    Scheduler.granulekv_experiment = control
