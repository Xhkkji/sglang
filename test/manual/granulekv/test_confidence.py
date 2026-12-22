"""CPU gates for the TP1 placement study. No timers here are performance data."""

from collections import Counter
from types import SimpleNamespace as NS

import pytest

import confidence_experiment as ex
from confidence_observer import Trace
import run_confidence as runner


def test_preregistered_groups_and_repeats():
    groups = runner.matrix()
    assert [len(g) for g in groups] == [3, 3, 3, 3, 2]
    assert groups[0] == list(reversed(groups[3]))
    assert all(
        ex.parse(label, 512)["pages"] == p
        for group, p in zip(groups, [1024, 2135, 4096, 1024, 1024])
        for label in group
    )
    with pytest.raises(ValueError):
        ex.parse("512-full", 512)
    with pytest.raises(ValueError):
        ex.parse("1024-strata", 512)


def test_excludes_busy_and_non_a40(monkeypatch):
    def smi(cmd, **kwargs):
        if "apps" in cmd[-1]:
            return "GPU-1, 1000"
        return "\n".join(
            [
                "NVIDIA A40, GPU-1, 44000, 0",
                "NVIDIA A40, GPU-2, 44000, 96",
                "NVIDIA A40, GPU-3, 44000, 0",
                "NVIDIA A100, GPU-4, 80000, 0",
            ]
        )

    monkeypatch.setattr(runner.subprocess, "check_output", smi)
    assert list(runner.available()) == ["GPU-3"]


def test_demand_distribution_separates_lookahead():
    t = Trace(4)
    t.total = 3
    t.unused[0] = {1, 2, 3}
    for step in range(1, 6):
        t.selected(step, 0, NS(history=(1,), attention=(1, 4)))
        t.batches[t.phase].append((step, 1000000 * step))
    report = t.summary()
    assert report["cpu_complement_used"] == 1
    assert report["stages"]["extend"]["demand_pages"] == 1
    assert report["stages"]["decode"]["demand_pages"] == 9
    assert report["stages"]["decode"]["small_wait_s"] == 0.009
    assert report["stages"]["discarded"]["small_wait_s"] == 0


@pytest.mark.parametrize("label", runner.matrix()[0])
def test_cold_accounting_rejects_extra_reads_or_host_residency(label):
    case = ex.parse(label, 512)
    cpu = int(case["ratio"] * 8155) * 28
    misses = 0 if label.endswith("full") else 5000
    gpu = 1008 + misses
    sample = dict(
        case=case,
        initial=dict(
            host_free=1,
            host_size=1,
            gpu_free=1,
            gpu_size=1,
            sparse_reserved_gpu_tokens=0,
            catalog=dict(retained_kv_payload_bytes=0),
        ),
        report=dict(
            host_size=32776 * 16,
            overlap=True,
            sparse_reserved_gpu_tokens=1024 * 16,
            layer_completion=dict(pending=0, failed=False),
        ),
        stats_delta=Counter(
            restore_extend_tokens=16,
            released=1,
            discarded_lookahead_request_steps=1,
            attention_batch_requests=513 * 28,
            attention_batch_calls=513 * 28,
            mixed_ssd_cpu_pages=cpu,
            prefetch_cpu_complement_pages=cpu,
            mixed_mixed_submissions=7 if cpu else 0,
            prefetch_history_d2h_pages=0 if misses else 1008,
            mixed_ssd_gpu_pages=gpu,
            ssd_reads=misses,
        ),
        io_delta=dict(
            cpu_write_bytes=917504,
            cpu_read_bytes=cpu * 32768,
            gpu_read_bytes=gpu * 32768,
            readv_commands=cpu + gpu,
            readv_segments=2 * (cpu + gpu),
        ),
        trace=dict(
            cpu_complement_pages=cpu,
            stages={
                name: dict(layers=steps * 28, demand_pages=n, ssd_pages=n)
                for name, steps, n in [
                    ("extend", 1, 0),
                    ("decode", 511, misses),
                    ("discarded", 1, 0),
                ]
            },
        ),
    )
    ex.validate(sample, 131072)
    sample["io_delta"]["cpu_read_bytes"] += 32768
    with pytest.raises(AssertionError):
        ex.validate(sample, 131072)
    sample["io_delta"]["cpu_read_bytes"] -= 32768
    sample["initial"]["host_free"] = 0
    with pytest.raises(AssertionError):
        ex.validate(sample, 131072)


def test_missing_dma_receipt_cannot_resume(tmp_path):
    ex.save(tmp_path / "dma-closed.json", dict(dma_closed=False))
    with pytest.raises(AssertionError):
        runner.audit(tmp_path)


def test_experiment_checkout_uses_reviewed_pairs(monkeypatch):
    branches = {"sglang": "xhk/sglang-main", "GranuleKV": "main"}
    dirty = set()

    def git(cmd, cwd, **kwargs):
        if cmd[1] == "status":
            return " M file" if cwd.name in dirty else ""
        if cmd[1] == "branch":
            return branches[cwd.name]
        assert cmd[1] == "rev-parse"
        return cwd.name + "-head"

    monkeypatch.setattr(runner.subprocess, "check_output", git)
    assert runner.checkout() == {repo: repo + "-head" for repo in branches}
    dirty.add("GranuleKV")
    with pytest.raises(RuntimeError, match="commit validated"):
        runner.checkout()
    dirty.clear()
    branches["sglang"] = "main"
    with pytest.raises(RuntimeError, match="Unreviewed"):
        runner.checkout()
