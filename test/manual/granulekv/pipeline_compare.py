"""Pair frozen LooGLE traffic. Keep diagnostics, direction changes and text differences visible."""

import argparse
import json
from pathlib import Path

import numpy as np

from pipeline_report import load, analyze


def verify(folder):
    final = load(folder / "result.json")
    if not (
        final["status"] == "PASS"
        and final["dma_closed"]
        and final["mps_stopped"]
        and final["protected_prefix_untouched"]
        and load(folder / "model-result.json")["status"] == "PASS"
    ):
        raise ValueError("incomplete engine or DMA receipt")
    if (folder / "pipeline.json").exists() and load(folder / "pipeline.json")["trace"]:
        raise ValueError("instrumented runs cannot be used as timed samples")
    for rank in range(2):
        events = {
            e["rid"]: e
            for e in map(
                json.loads, (folder / f"events-{rank}.jsonl").read_text().splitlines()
            )
        }
        a, b = events["check-0"], events["check-1"]
        if (
            len(a["ids"]) != 4
            or a["ids"] != b["ids"]
            or a["selection"] != b["selection"]
        ):
            raise ValueError("cold selection control diverged")
    return a["ids"], a["selection"]


def compare(a, b):
    keys = ("label", "offset", "target_rps", "requests")
    if any(a.get(k) != b.get(k) for k in keys):
        raise ValueError("changed workload")
    changed = []
    for i, (x, y) in enumerate(
        zip(a["requests_detail"], b["requests_detail"], strict=True)
    ):
        if any(
            x.get(k) != y.get(k)
            for k in ("rid", "planned_s", "tokens", "prefix", "document", "answer")
        ):
            raise ValueError("changed request identity")
        if x.get("text", x["output"]) != y.get("text", y["output"]):
            changed.append(i + 1)
    io_delta = []
    for x, y in zip(a["ranks"], b["ranks"], strict=True):
        for item in (x, y):
            io = item["io"]
            if io["cpu_read_bytes"] + io["gpu_read_bytes"] != item["unique_bytes"]:
                raise ValueError("cold bytes differ from logical union")
        if x["unique_bytes"] != y["unique_bytes"]:
            raise ValueError("changed unique prefix bytes")
        io_delta.append(
            {k: v - x["io"][k] for k, v in y["io"].items() if v != x["io"][k]}
        )
    return dict(text_mismatch_indices=changed, io_delta=io_delta)


def burst(gaps, count=3):
    """Worst contiguous count ITLs for a request, not the sum of top outliers."""
    if count < 1 or len(gaps) < count:
        raise ValueError("not enough streaming samples")
    return max(sum(gaps[i : i + count]) for i in range(len(gaps) - count + 1))


def metrics(folder, cases):
    data = analyze(folder, cases)

    def stats(values):
        return dict(
            zip(
                ("p50", "p95", "p99", "max"),
                map(float, np.percentile(values, [50, 95, 99, 100])),
            )
        )

    rows = [r for v in data.values() for r in v["requests"]]
    gaps = [
        v for c in cases for row in load(folder / (c + ".jsonl"))["itls"] for v in row
    ]
    worst_three = [
        burst(row) for c in cases for row in load(folder / (c + ".jsonl"))["itls"]
    ]
    seconds = sum(v["seconds"] for v in data.values())
    return dict(
        http_s=seconds,
        requests=len(rows),
        rps=len(rows) / seconds,
        itl=stats(gaps),
        max_three_itls_per_request=stats(worst_three),
        **{
            k: stats([r[k] for r in rows])
            for k in ("ttft", "queue", "e2e", "tpot", "service", "itl_max")
        },
    )


def paired(left, right, cases):
    if verify(left) != verify(right):
        raise ValueError("different check-0 token IDs or selected pages")
    differences = {
        c: compare(load(left / (c + ".json")), load(right / (c + ".json")))
        for c in cases
    }
    return dict(
        differences=differences, left=metrics(left, cases), right=metrics(right, cases)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("left", type=Path)
    p.add_argument("right", type=Path)
    p.add_argument("--cases", required=True)
    args = p.parse_args()
    print(json.dumps(paired(args.left, args.right, args.cases.split(",")), indent=2))
