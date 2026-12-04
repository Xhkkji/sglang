"""CPU allocator observation checks; these do not replace real SSD gates."""
from pathlib import Path
import runpy

import pytest

from sglang.srt.mem_cache.storage.granulekv.sparse_residency import (
    CapacityError, LayerResidency, Owner, PageKey,
)

HELPER = runpy.run_path(str(Path(__file__).resolve().parents[3] /
                           'manual/granulekv/sparse_pressure_validation.py'))


@pytest.mark.parametrize('budget', [965,1930])
def test_observer_counts_evictions_reloads_without_changing_lru_or_protection(budget):
    ledger = LayerResidency(range(budget))
    observer = HELPER['PressureObserver']()
    observer.gpu_pages = budget
    owner = Owner('pressure', 1)
    keys = [PageKey('test', str(i)) for i in range(budget + 1)]
    for i, key in enumerate(keys):
        ledger.acquire(key, owner, i, host_ready=True)
    allocate = lambda p: observer.allocate(LayerResidency._allocate_gpu, ledger, p)
    for key in keys[:-1]:
        allocate(ledger.pages[key])
    # Protect the oldest page. The second-oldest is the first legal victim.
    ledger.pages[keys[0]].reservations.add(99)
    old_slot = ledger.pages[keys[1]].gpu_slot
    observer.step = 1
    allocate(ledger.pages[keys[-1]])
    assert ledger.pages[keys[0]].gpu_slot is not None
    assert ledger.pages[keys[1]].gpu_slot is None
    assert ledger.pages[keys[-1]].gpu_slot == old_slot
    observer.step = 300
    allocate(ledger.pages[keys[1]])
    report = observer.report()
    assert report['counts']['evictions'] == 2
    assert report['counts']['reallocations'] == 1
    HELPER['require_coverage'](report, 512)
    # Observer must not circumvent the production capacity failure.
    for page in ledger.pages.values():
        page.reservations.add(100)
    missing = next(page for page in ledger.pages.values() if page.gpu_slot is None)
    with pytest.raises(CapacityError):
        allocate(missing)
    assert observer.report() == report
    observer.reset()
    assert observer.report()['counts'] == {} and not observer.seen


@pytest.mark.parametrize('counts,steps', [({}, {}),
    ({'evictions': 2}, {1: 1, 300: 1}),
    ({'evictions': 2, 'reallocations': 1}, {1: 2}),
    ({'evictions': 2, 'reallocations': 1}, {1: 1, 2: 1})])
def test_long_gate_rejects_absent_reload_or_unsustained_pressure(counts, steps):
    with pytest.raises(AssertionError):
        HELPER['require_coverage'](dict(gpu_pages=HELPER['GPU_PAGES'], counts=counts,
                                      eviction_steps=steps), 512)


def test_1930_retains_existing_b2_admission_bound():
    from sglang.srt.mem_cache.storage.granulekv.sparse_policy import SparseConfig
    assert 2 * SparseConfig().working_set_bound(28, 1024) == HELPER['GPU_PAGES']
    assert HELPER['GPU_PAGES'] < 32768 // 16 - 1


@pytest.mark.parametrize('live', ['gpu','active','quarantine'])
def test_budget_change_cannot_release_or_resize_live_resources(live):
    from types import SimpleNamespace
    resources = SimpleNamespace(gpu_pages=1930,gpu=None,active={},quarantine=[])
    setattr(resources,live,object() if live=='gpu' else [object()])
    observer = HELPER['PressureObserver']()
    observer.counts['allocations'] = 1
    with pytest.raises(RuntimeError,match='idle'):
        HELPER['resize_idle_pool'](resources,965,observer)
    assert resources.gpu_pages == observer.gpu_pages == 1930
    assert observer.counts['allocations'] == 1


def test_cold_boundary_resizes_only_free_pool_and_clears_diagnostic_counts():
    from types import SimpleNamespace
    resources = SimpleNamespace(gpu_pages=1930,gpu=None,active={},quarantine=[])
    observer = HELPER['PressureObserver']()
    observer.counts['allocations'] = 1
    HELPER['resize_idle_pool'](resources,965,observer)
    assert resources.gpu_pages == observer.gpu_pages == 965 and not observer.counts
    HELPER['resize_idle_pool'](resources,1930,observer)
    assert resources.gpu_pages == observer.gpu_pages == 1930


CASE = runpy.run_path(str(Path(__file__).resolve().parents[3] /
                         'manual/granulekv/mix_pressure.py'))


def pressure_case(cache, validate):
    stats = dict(attention_batch_calls=18*28, attention_batch_requests=18*28*2,
                 attention_multi_request_calls=18*28, released=2, mixed_h2d_pages=1)
    if cache == 'cold':
        stats.update(mixed_ssd_gpu_pages=1, mixed_ssd_cpu_pages=1)
    if validate:
        stats.update(oracle_attention_layers=18*28*2, oracle_ssd_pages=1)
    before = dict(stats={}, gpu_free=40048, gpu_size=40048,
                  host_free=8200*16, host_size=8200*16)
    sample = dict(cache=cache, report=dict(stats=stats,
        sparse_reserved_gpu_tokens=1930*16, host_size=8200*16))
    return sample, before


@pytest.mark.parametrize('cache', ['cold', 'hot'])
@pytest.mark.parametrize('validate', [True, False])
def test_pressure_evidence_requires_real_io_and_true_batch(cache, validate):
    sample, before = pressure_case(cache, validate)
    CASE['validate_case'](sample, before, 2, 18, validate)


@pytest.mark.parametrize('fault', ['serial_batch', 'unreleased', 'wrong_budget',
    'wrong_host_budget', 'missing_oracle', 'hot_ssd_read', 'cold_no_gpu_io',
    'cold_no_cpu_io', 'cold_not_cleared', 'long_oracle'])
def test_pressure_case_rejects_incomplete_or_contaminated_evidence(fault):
    cache = 'cold' if fault.startswith('cold_') else 'hot'
    validate = fault != 'long_oracle'
    sample, before = pressure_case(cache, validate)
    stats = sample['report']['stats']
    if fault == 'serial_batch':
        stats['attention_batch_calls'] *= 2
    elif fault == 'unreleased':
        stats['released'] = 1
    elif fault == 'wrong_budget':
        sample['report']['sparse_reserved_gpu_tokens'] = 2135*16
    elif fault == 'wrong_host_budget':
        sample['report']['host_size'] = 8720*16
    elif fault == 'missing_oracle':
        stats['oracle_ssd_pages'] = 0
    elif fault == 'hot_ssd_read':
        stats['mixed_ssd_cpu_pages'] = 1
    elif fault == 'cold_no_gpu_io':
        stats['mixed_ssd_gpu_pages'] = 0
    elif fault == 'cold_no_cpu_io':
        stats['mixed_ssd_cpu_pages'] = 0
    elif fault == 'cold_not_cleared':
        before['gpu_free'] -= 16
    elif fault == 'long_oracle':
        stats['oracle_attention_layers'] = 1
    with pytest.raises(AssertionError):
        CASE['validate_case'](sample, before, 2, 18, validate)
