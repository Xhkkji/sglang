import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "attribution_summary",
    Path(__file__).resolve().parents[4]
    / "benchmark/hicache/strata/summarize_attribution.py",
)
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def test_union_does_not_double_count_nested_or_repeated_waits():
    assert summary.union_ms([(1, 4), (2, 3), (3, 6), (8, 9)]) == 6
    assert summary.union_ms([]) == 0
    with pytest.raises(ValueError):
        summary.union_ms([(3, 1)])


def test_overlap_clips_to_real_load_and_deduplicates_intervals():
    load = dict(start_ms=10, end_ms=20)
    forwards = [
        dict(start_ms=5, end_ms=12),
        dict(start_ms=11, end_ms=15),
        dict(start_ms=25, end_ms=30),
    ]
    assert summary.overlap_ms(load, forwards) == 5


def test_load_wait_attribution_preserves_ready_vs_pending_and_bubble_counts():
    events = [
        dict(kind="h2d", load_id=1, tokens=100, start_ms=10, end_ms=20, duration_ms=10),
        dict(
            kind="layer_wait",
            load_id=1,
            requests=["r"],
            start_ms=12,
            end_ms=16,
            duration_ms=4,
            pending_at_host=True,
        ),
        dict(
            kind="layer_wait",
            load_id=1,
            requests=["r"],
            start_ms=21,
            end_ms=21.1,
            duration_ms=0.1,
            pending_at_host=False,
        ),
        dict(kind="bubble_retain"),
    ]
    result = summary.summarize(events)
    assert result["h2d"][0]["pending_wait_window_ms"] == 4
    assert result["h2d"][0]["decode_overlap_ms"] == 0
    assert result["h2d"][0]["requests"] == ["r"]
    assert result["counts"]["bubble_retain"] == 1
    assert result["ready_wait_overhead"]["count"] == 1
