"""TP2 gate uses actual rank geometry and distinguishes hot from retained."""
import runpy
from pathlib import Path

import pytest

check_rank = runpy.run_path(
    str(Path(__file__).resolve().parents[3] / "manual/granulekv/multigpu_performance.py")
)["check_rank"]


def sample():
    initial = dict(host_free=0, host_size=100, stats={}, io={})
    final = dict(
        overlap=False,
        sparse_reserved_gpu_tokens=65536,
        layer_completion=dict(pending=0, failed=False),
        stats=dict(released=2, restores=2, attention_batch_calls=96,
                   attention_batch_requests=192, attention_batch_size_2=96,
                   tail_d2h_tokens=48, prefetch_history_d2h_pages=3),
        io=dict(cpu_read_bytes=0, gpu_read_bytes=0, history_h2d_bytes=65536),
        tail_writeback={},
    )
    return initial, final


def test_rank_geometry_and_d2h():
    io = check_rank(*sample(), 2, 2, "hot", (48, 16, 98304))["io"]
    assert io["tail_d2h_bytes"] == io["history_d2h_bytes"] == 98304


@pytest.mark.parametrize("field,key", [
    ("io", "cpu_read_bytes"), ("io", "gpu_read_bytes"),
    ("layer_completion", "pending"), ("stats", "attention_batch_size_2"),
    ("stats", "oracle_native_bf16_layers"), ("stats", "released"),
])
def test_reject_contaminated_sample(field, key):
    before, after = sample()
    after[field][key] = 1
    with pytest.raises(AssertionError):
        check_rank(before, after, 2, 2, "hot", (48, 16, 98304))
