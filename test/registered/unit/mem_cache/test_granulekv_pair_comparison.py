"""Validate true sequential request timing and cache retention without hardware."""
from pathlib import Path
import runpy

import pytest

HELPER = runpy.run_path(str(Path(__file__).resolve().parents[3] /
                           'manual/granulekv/pair_comparison.py'))


def test_second_submission_follows_first_drain_and_keeps_cache():
    now = [0.0]
    events = []
    def control(action):
        assert action == 'status', 'must not reset cache between requests'
        events.append('drain')
        now[0] += 3
        return {'resident': True}
    def measure(engine, ctl, ids, batch, output):
        assert batch == 1
        if events:
            assert events == ['submit', 'drain']
        events.append('submit')
        now[0] += 2
        report = ctl('status')
        return dict(report=report, service_with_drain_seconds=5)
    sample = HELPER['measure_pair'](None, control, [1,2], 512, measure, clock=lambda: now[0])
    assert events == ['submit','drain','submit','drain']
    assert sample['service_with_drain_seconds'] == 10
    assert sample['output_tokens_per_second'] == 102.4
    assert len(sample['requests']) == 2


def test_failed_first_request_never_submits_second():
    calls = []
    def measure(*args):
        calls.append(1)
        raise RuntimeError('drain failed')
    with pytest.raises(RuntimeError, match='drain failed'):
        HELPER['measure_pair'](None, None, [1], 18, measure)
    assert len(calls)==1
