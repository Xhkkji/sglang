"""Full-complement TP2 cold B2 gate. One separate instrumented pass after timing."""

import hashlib
import json
import os
import time
from collections import Counter
from functools import wraps
from pathlib import Path


def install():
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.storage.granulekv.runtime import GranuleKVRuntime
    from sglang.srt.mem_cache.storage.granulekv.sparse_mix_policy import VllmMixPrefetch
    from sglang.srt.mem_cache.storage.granulekv.sparse_mixed import MixedSparseTransport
    from sglang.srt.mem_cache.storage.granulekv.sparse_residency import PageKey

    root = Path(os.environ["GRANULEKV_TP_GATE_RUN"])
    original = Scheduler.granulekv_experiment
    selected = None
    totals = Counter()
    by_request = {}
    reason = "drain"
    arming = False

    def observe(cls, method, name):
        fn = getattr(cls, method)

        @wraps(fn)
        def timed(self, *args, **kw):
            nonlocal arming, reason
            if selected is None:
                return fn(self, *args, **kw)
            old = arming, reason
            label = name
            if name == "arm":
                arming = True
            elif name == "join":
                reason = "prefetch_join" if arming else "selected_join"
                label = reason
            elif name == "layer":
                selected.update(repr((args[0], args[1].history)).encode())
            elif name in ("submit", "build"):
                label = ("pre_" if kw.get("speculative") else "demand_") + name
            elif name == "finish":
                label = reason + "_finish"
            start = time.monotonic_ns()
            cpu = time.thread_time_ns()
            try:
                return fn(self, *args, **kw)
            finally:
                elapsed = time.monotonic_ns() - start
                cost = time.thread_time_ns() - cpu
                request = getattr(self, "request", None)
                if request is not None:
                    counts = by_request.setdefault(request.owner.request, Counter())
                    counts[label + "_ns"] += elapsed
                    counts[label + "_cpu_ns"] += cost
                totals[label + "_ns"] += elapsed
                totals[label + "_cpu_ns"] += cost
                totals[label + "_calls"] += 1
                arming, reason = old

        setattr(cls, method, timed)

    def report(self, action, report_path=None):
        nonlocal selected
        local = self.tree_cache.granulekv_sparse.tp_context.in_control
        result = original(self, action, report_path)
        if local and action == "cold" and (root / "diagnose").exists():
            # Install only after the last timed sample has completely drained.
            selected = hashlib.sha256()
            observe(VllmMixPrefetch, "_arm", "arm")
            observe(VllmMixPrefetch, "_wait_pending", "join")
            observe(VllmMixPrefetch, "before_layer", "layer")
            observe(MixedSparseTransport, "submit", "submit")
            observe(MixedSparseTransport, "progress", "finish")
            observe(MixedSparseTransport, "wait_gpu", "gpu_wait")
            observe(GranuleKVRuntime, "read_sparse_async", "build")
            observe(PageKey.storage_key, "func", "key_miss")
        elif local and action == "status" and selected is not None:
            Path(str(report_path) + ".probe").write_text(json.dumps(dict(
                selection=selected.hexdigest(), totals=totals, requests=by_request)))
            selected = None
        return result

    Scheduler.granulekv_experiment = report


def run(engine, control, ids, output, directory, results, native):
    from mix_performance import measure
    from mix_workloads import digest
    from multigpu_performance import check_rank

    repeats = int(os.environ["GRANULEKV_TP_COLD_REPEATS"])
    assert len(ids) == 131072 and output == 32 and results["overlap"]
    geometry = (48, 16, 98304)
    results.update(input_tokens=len(ids), input_sha256=digest(ids), geometry=geometry,
                   seed=42, chunk=1024, cuda_graph=False, stream_interval=1)
    control("cold")
    warm = engine.generate(input_ids=[ids] * 2, sampling_params=dict(
        temperature=0, max_new_tokens=2, ignore_eos=True))
    control("status")
    reference = None
    for i in range(repeats + 1):
        diagnostic = i == repeats
        if diagnostic:
            (directory / "diagnose").touch()
        before = control("cold")
        row = measure(engine, control, ids, 2, output)
        after = row.pop("report")
        row["rank_deltas"] = [
            check_rank(b, a, 2, output, "cold", geometry)
            for b, a in zip(before["ranks"], after["ranks"], strict=True)
        ]
        for rank in row["rank_deltas"]:
            io = rank["io"]
            assert io["gpu_read_bytes"] == 54 * 2**20
            assert io["cpu_read_bytes"] == 8155 * 48 * 32768
            assert io["readv_commands"] == 393168 and io["readv_segments"] == 786336
            assert rank["stats"]["mixed_mixed_submissions"] == 12
            assert rank["stats"]["ssd_reads"] == 0
        if reference is None:
            reference = row["outputs"][0]["output_ids"]
        assert all(o["output_ids"] == reference for o in row["outputs"])
        assert all(o["output_ids"] == reference[:2] for o in warm)
        assert native["output_ids"] == reference[:1]
        if diagnostic:
            probes = [json.loads(p.read_text()) for p in sorted(directory.glob("*.probe"))]
            assert len(probes) == 2 and probes[0]["selection"] == probes[1]["selection"]
            assert all(p["totals"]["layer_calls"] == 3168 for p in probes)
            results["diagnostic"] = dict(probes=probes, rank_deltas=row["rank_deltas"])
        else:
            row["tpot_ms"] = max((e - b) * 1000 / (output - 1) for b, e in zip(
                row["ttft_seconds"], row["output_finished_seconds"]))
            results["cases"].append(row)
            print("verified cold", i, max(row["ttft_seconds"]),
                  row["service_with_drain_seconds"], row["tpot_ms"], flush=True)
        (directory / "partial.json").write_text(json.dumps(results, indent=2))
