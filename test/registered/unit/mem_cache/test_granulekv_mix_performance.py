"""Benchmark boundaries and stream collection; no simulated storage validation."""
from pathlib import Path
import runpy

import pytest


HELPER = runpy.run_path(str(Path(__file__).resolve().parents[3] /
                           'manual/granulekv/mix_performance.py'))


def test_service_timer_includes_drain_and_interleaved_requests():
    now = [0.0]
    events = []
    class Engine:
        def generate(self, **kwargs):
            assert kwargs['stream'] and len(kwargs['input_ids']) == 2
            for when, index, tokens, done in ((1, 1, [8], False), (2, 0, [8], False),
                    (3, 0, [8, 9], True), (4, 1, [8, 9], True)):
                now[0] = when
                yield dict(index=index, output_ids=tokens, meta_info=dict(
                    completion_tokens=len(tokens), finish_reason='length' if done else None))
            events.append('outputs_done')
    def control(action):
        assert action == 'status' and events == ['outputs_done']
        now[0] = 7  # Slow writeback/drain must be included.
        return {'drained': True}
    sample = HELPER['measure'](Engine(), control, [1, 2], 2, 2, clock=lambda: now[0])
    assert sample['service_with_drain_seconds'] == 7
    assert sample['after_last_output_seconds'] == 3
    assert sample['ttft_seconds'] == [2, 1]
    assert sample['output_finished_seconds'] == [3, 4]
    assert sample['output_tokens_per_second'] == 4 / 7
    assert [v['output_ids'] for v in sample['outputs']] == [[8, 9], [8, 9]]


def test_host_capacity_matches_native_rounding():
    tokens = int(HELPER['HOST_GB'] * 1e9 // HELPER['BYTES_PER_TOKEN'])
    assert tokens // 16 + 1 == 8200


@pytest.mark.parametrize('failure', ['missing_finish', 'short_output', 'delta_output'])
def test_invalid_stream_cannot_be_accepted(failure):
    class Engine:
        def generate(self, **kwargs):
            if failure == 'delta_output':
                yield dict(output_ids=[1, 2], meta_info={'completion_tokens': 2})
                yield dict(output_ids=[3], meta_info={'completion_tokens': 3})
            else:
                yield dict(output_ids=[1] if failure == 'short_output' else [1, 2],
                    meta_info=dict(completion_tokens=1 if failure == 'short_output' else 2,
                                   finish_reason=None if failure == 'missing_finish' else 'length'))
    with pytest.raises((AssertionError, RuntimeError)):
        HELPER['measure'](Engine(), lambda _: {}, [1], 1, 2)


def test_failure_is_checkpointed_without_eligible_result(tmp_path):
    class Engine:
        def generate(self, **kwargs):
            raise RuntimeError('transport failure')
    with pytest.raises(RuntimeError, match='transport failure'):
        HELPER['run'](Engine(), lambda _: {}, [1] * 32768, tmp_path)
    import json
    report = json.loads((tmp_path / 'performance-progress.json').read_text())
    assert report['status'] == 'FAIL' and report['samples'] == []


@pytest.mark.parametrize('fault', ['serial_attention', 'unreleased', 'oracle', 'hot_ssd_reread'])
def test_invalid_hot_batch_evidence_is_rejected(fault):
    stats = dict(attention_batch_calls=512*28, attention_batch_requests=512*28*2,
                 attention_multi_request_calls=512*28, released=2, mixed_h2d_pages=1)
    if fault == 'serial_attention':
        stats['attention_batch_calls'] *= 2
        stats['attention_multi_request_calls'] = 0
    elif fault == 'unreleased':
        stats['released'] = 1
    elif fault == 'oracle':
        stats['oracle_attention_layers'] = 1
    else:
        stats['mixed_ssd_cpu_pages'] = 1
    sample = dict(report=dict(stats=stats, sparse_reserved_gpu_tokens=2135*16,
                              host_size=8200*16))
    with pytest.raises(AssertionError):
        HELPER['validate_sample'](sample, {'stats': {}}, batch=2, output_tokens=512, cache='hot')


@pytest.mark.parametrize('batch', [1, 2, 4])
def test_native_overlap_lookahead_is_counted_as_execution_not_output(batch):
    steps = 513
    stats = dict(attention_batch_calls=steps*28, attention_batch_requests=steps*28*batch,
                 attention_multi_request_calls=steps*28 if batch>1 else 0,
                 discarded_lookahead_request_steps=batch, released=batch, mixed_h2d_pages=1)
    sample = dict(report=dict(stats=stats, overlap=True,
                              sparse_reserved_gpu_tokens=3860*16,host_size=32776*16))
    HELPER['validate_sample'](sample, {'stats': {}}, batch=batch, output_tokens=512,
                             cache='hot', host_pages=32776,gpu_pages=3860)
    stats['discarded_lookahead_request_steps'] = 0
    with pytest.raises(AssertionError):
        HELPER['validate_sample'](sample, {'stats': {}}, batch=batch, output_tokens=512,
                                 cache='hot',host_pages=32776,gpu_pages=3860)


def test_retained_sequential_cache_may_need_no_io():
    stats = dict(attention_batch_calls=512*28, attention_batch_requests=512*28,
                 released=1)
    sample = dict(report=dict(stats=stats,sparse_reserved_gpu_tokens=2135*16,host_size=8200*16))
    HELPER['validate_sample'](sample,{'stats':{}},batch=1,output_tokens=512,cache='retained')
    stats['mixed_ssd_gpu_pages']=1
    with pytest.raises(AssertionError):
        HELPER['validate_sample'](sample,{'stats':{}},batch=1,output_tokens=512,cache='retained')
