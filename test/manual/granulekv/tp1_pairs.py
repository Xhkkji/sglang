"""TP1 paired IO acceptance: one population, changes only at drained cold boundaries."""

from pathlib import Path
import os


def install():
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.storage.granulekv.readv import select_mode

    original = Scheduler.granulekv_experiment
    mode_file = Path(os.environ["GRANULEKV_TP1_PAIR"]) / "read-mode"

    def control(self, action, report_path=None):
        result = original(self, action, report_path)
        if action == "cold" and mode_file.exists():
            c = self.tree_cache.granulekv_sparse.runtime.connector
            c.read_limit = select_mode(mode_file.read_text(), c.read_capabilities)
        return result

    Scheduler.granulekv_experiment = control


def schedule(directory):
    """Three paired cold/hot B2 runs and one retained A→B control per method."""
    for trial, pair in enumerate((("16", "32"), ("32", "16"), ("16", "32"), ("auto",))):
        for mode in pair:
            (directory / "read-mode").write_text(mode)
            if trial == 0:
                yield "sequential", mode, trial
            yield "batched", mode, trial


def summarize(directory):
    import json
    from statistics import median
    from loogle_summary import daemon_batches

    data = json.loads((directory / "result.json").read_text())
    assert data["status"] == "PASS" and data["performance_eligible"]
    assert json.loads((directory / "dma-closed.json").read_text())["dma_closed"]
    (log,) = directory.glob("granulekv-daemon-*/daemon.log")
    events = list(daemon_batches(log))
    rows = {}
    for s in data["samples"]:
        mode, cache = s["io_mode"], s["cache"]
        local = [
            b
            for b in events
            if s["started_ns"] <= b["done_monotonic_ns"] <= s["finished_ns"]
        ]
        reads = [b for b in local if b["operation"] == "read"]
        nbytes = sum(b["transferred_bytes"] for b in reads)
        commands = sum(b["physical_command_count"] for b in reads)
        fragments = sum(b["logical_fragment_count"] for b in reads)
        requests = s["requests"]
        io = [r["io_delta"] for r in requests]
        assert sum(v["cpu_write_bytes"] for v in io) == sum(
            b["transferred_bytes"] for b in local if b["operation"] == "write"
        )
        assert (
            nbytes
            == sum(v["cpu_read_bytes"] + v["gpu_read_bytes"] for v in io)
            == (8191 * 917504 if cache == "cold" else 0)
        )
        assert fragments * 16384 == nbytes
        if mode == "16":
            assert commands == fragments
        else:
            assert sum(v.get("readv_commands", 0) for v in io) == commands
            assert sum(v.get("readv_segments", 0) for v in io) == fragments
            assert cache == "hot" or 0 < commands < fragments
        if s["mode"] == "batched":
            (r,) = requests
            rows.setdefault(f"{mode}-{cache}", []).append(
                dict(
                    trial=s["trial"],
                    duration=s["service_with_drain_seconds"],
                    ttft=max(r["ttft_seconds"]),
                    decode=max(r["output_finished_seconds"]) - max(r["ttft_seconds"]),
                    commands=commands,
                    fragments=fragments,
                    bytes=nbytes,
                )
            )
    assert {k: len(v) for k, v in rows.items()} == {
        f"{mode}-{cache}": (1 if mode == "auto" else 3)
        for mode in ("16", "32", "auto")
        for cache in ("cold", "hot")
    }
    return {
        label: {k: median(p[k] for p in pairs) for k in pairs[0] if k != "trial"}
        for label, pairs in rows.items()
    }


if __name__ == "__main__":
    import json, sys

    print(json.dumps(summarize(Path(sys.argv[1])), indent=2))
