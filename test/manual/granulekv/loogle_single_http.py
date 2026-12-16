"""Timed TP1 HTTP, independent controls and offline IO/latency reconciliation."""

import json
import os
import numpy as np

from loogle_http import diagnostics, ensure, http, load, measure
from loogle_summary import aggregate, audit, daemon_batches
from sglang.srt.mem_cache.storage.granulekv.loogle_tp1 import MODEL, pool


def serve(engine, control, root, data):
    from transformers import AutoTokenizer
    from sglang.benchmark.datasets.frozen_prefix import FrozenPrefixDataset
    from pipeline_gc import freeze_after_warmup

    ensure(
        os.environ.get("SGLANG_IS_IN_CI", "").lower() not in ("1", "true"),
        "CI flush enabled",
    )
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rows = FrozenPrefixDataset(str(data / "A-8.json"), 8).load(tokenizer)
    cases = []
    traffic = os.environ["GKV_TP1_TRAFFIC"]
    high = float(os.environ["GKV_TP1_RATE"])
    freezing = os.environ["GKV_TP1_FREEZE"] == "1"
    with http(engine) as url:
        diagnostics(url, control, root, rows, ranks=1)
        if freezing:
            freeze_after_warmup(engine, control, root, ranks=1)

        def timed(group, rate, name):
            measure(
                url, root, data, control, tokenizer, group, 8, rate, name, bank=pool()
            )
            result = load(root / f"{name}.json")
            ensure(
                result["ranks"][0]["read_amplification"] == 1,
                "unexpected extra SSD read",
            )
            cases.append(name)
            print("HTTP PASS", name, result["http_s"], flush=True)
            return result

        if traffic == "terminal":
            from tp1_terminal import exercise

            exercise(url, root, rows, control)
        elif traffic in ("formal", "calibrate"):
            for group in "ABC":
                timed(group, -1, "probe-" + group)
            rate = timed("A", 0, "calibration")["throughput"]
            high = rate * 0.9
            if traffic == "formal":
                for size, factor in (("low", 0.5), ("high", 0.9)):
                    for group in "ABC":
                        timed(group, rate * factor, size + "-" + group)
        else:
            for i in range(2 if traffic == "gc" else 1):
                timed("A", high, "high-A-" + str(i))
    control("cold", "end-cold")
    final = control("verify", "end-verify")["ranks"][0]
    ensure(
        final["verified_pages"] == final["catalog"]["pages"] == 16255
        and final["gpu_size"] == final["gpu_free"]
        and final["host_size"] == final["host_free"],
        "final KV verification failed",
    )
    (root / "traffic.json").write_text(
        json.dumps(
            dict(
                cases=cases,
                high=high,
                freeze=freezing,
                read_limit=final["read_limit"],
                gpu_tokens=final["gpu_size"],
                cpu_tokens=final["host_size"],
            )
        )
    )


def intervals(values):
    return {
        k: float(x)
        for k, x in zip(
            ("p50", "p95", "p99", "max"), np.percentile(values, [50, 95, 99, 100])
        )
    }


def summarize(root):
    spec = load(root / "traffic.json")
    (log,) = root.glob("granulekv-daemon-*/daemon.log")
    batches = list(daemon_batches(log))
    groups = {}
    for label in spec["cases"]:
        row = load(root / f"{label}.json")
        audit(row, batches, single=True)
        groups[label] = row
    summary = {}
    for name in ("low", "high", "probe", "calibration"):
        cases = [g for key, g in groups.items() if key.split("-")[0] == name]
        if not cases:
            continue
        report = aggregate(cases)
        report["io"] = report.pop("io_both_ranks")
        readings = [
            load(root / (g["label"] + "-after.json.rank-0.json.gc")) for g in cases
        ]
        pauses = [b - a for r in readings for a, b in r["gen2"]]
        report["gc"] = dict(
            max_s=max(pauses, default=0),
            total_s=sum(pauses),
            rss=[r["rss"] for r in readings],
        )
        raw = [load(root / (g["label"] + ".jsonl")) for g in cases]
        itls = [v for r in raw for v in r["itls"]]
        report["itl"] = intervals([x for v in itls for x in v])
        report["worst_three_itls_s"] = max(
            sum(v[i : i + 3]) for v in itls for i in range(len(v) - 2)
        )
        report["ttft"] = intervals([x for r in raw for x in r["ttfts"]])
        summary[name] = report
    (root / "summary.json").write_text(json.dumps(summary, indent=2))
