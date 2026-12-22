"""Audit and aggregate multi-query Engine results, including rejected or incomplete pairs."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from run_confidence import audit, read


def curve(sample):
    lines = []
    intervals = []
    n = sample["case"]["output"]
    for events in sample["token_timestamps_seconds"]:
        assert [e[1] for e in events] == list(range(1, n + 1))
        times = [e[0] for e in events]
        intervals.extend(y - x for x, y in zip(times, times[1:]))
        lines.append(times)
    return [max(cols) for cols in zip(*lines)], sorted(intervals)


def metrics(s):
    values, gaps = curve(s)
    trace = s["trace"]
    stages = trace["stages"]
    io = s["io_delta"]
    sl = s["stats_delta"]
    total = s["service_with_drain_seconds"]
    return dict(
        batch=s["batch"],
        tokens_out=s["case"]["output"],
        pages=s["case"]["pages"],
        mode=s["case"]["mode"],
        first_s=min(s["ttft_seconds"]),
        last_ttft_s=max(s["ttft_seconds"]),
        decode_s=max(s["output_finished_seconds"]) - values[0],
        drain_s=s["after_last_output_seconds"],
        total_s=total,
        tokens_s=s["output_tokens_per_second"],
        tpot_ms=(values[-1] - values[0]) * 1000 / (len(values) - 1),
        p95_ms=gaps[math.ceil(0.95 * len(gaps)) - 1] * 1000,
        p99_ms=gaps[math.ceil(0.99 * len(gaps)) - 1] * 1000,
        ssd_GiB=(io["cpu_read_bytes"] + io["gpu_read_bytes"]) / 2**30,
        cpu_GiB=io["cpu_read_bytes"] / 2**30,
        h2d_GiB=io["history_h2d_bytes"] / 2**30,
        commands=io["readv_commands"],
        evictions=sum(d.get("evictions", 0) for d in stages.values()),
        demand_batches=sum(
            d["demand_batches"] for k, d in stages.items() if k != "discarded"
        ),
        demand_pages=sum(
            d["demand_pages"] for k, d in stages.items() if k != "discarded"
        ),
        demand_wait_s=sum(
            d["demand_wait_s"] for k, d in stages.items() if k != "discarded"
        ),
        h2d_pages=sl.get("mixed_completed_h2d_pages", 0),
        selected_excludes_lookahead=trace.get("selected_excludes_lookahead", False),
        prefetched=trace["unique_prefetched"],
        selected=trace["unique_selected"],
        shared_selected=trace["shared_selected"],
        logical_selected=trace["logical_selected"],
    )


def summarize(root):
    rows, steps, pairs = [], [], []
    skipped = []
    for path in sorted(root.glob("*/trials.json")):
        directory = path.parent
        spec = read(path)
        if not spec.get("layout"):
            continue
        if (
            not (directory / "driver-after.json").is_file()
            or not (directory / "exit.json").is_file()
            or read(directory / "exit.json")["exit_code"]
        ):
            skipped.append(directory.name)
            continue
        data = audit(directory)
        if data["oracle"]:
            continue
        base = dict(
            run=directory.name,
            gpu=read(directory / "deployment.json")["gpu"],
            layout=spec["layout"],
            tokens=spec["tokens"],
            population_s=data["population_s"],
        )
        by_key = defaultdict(lambda: defaultdict(list))
        for i, s in enumerate(data["samples"]):
            c = s["case"]
            entry = dict(base, index=i, group=s["group"], **metrics(s))
            rows.append(entry)
            points, _ = curve(s)
            for j, value in enumerate(points, 1):
                steps.append(
                    dict(run=directory.name, index=i, token=j, elapsed_s=value)
                )
            if c["mode"] != "dense":
                key = (c["pages"], s["group"])
                by_key[key][c["mode"]].append((entry, s, points))
        for (pages, group), arms in by_key.items():
            baseline = arms.pop("solid")
            for name, other in arms.items():
                assert len(baseline) == len(other)
                for j, ((a, x, left), (b, y, right)) in enumerate(
                    zip(baseline, other), 1
                ):
                    assert x["output_sha256"] == y["output_sha256"]
                    assert x["trace"]["owners"] == y["trace"]["owners"]
                    last = max(
                        (
                            k
                            for k, (ssd, mix) in enumerate(zip(left, right), 1)
                            if ssd <= mix
                        ),
                        default=0,
                    )
                    pairs.append(
                        dict(
                            base,
                            group=group,
                            pages=pages,
                            mode=name,
                            repeat=j,
                            output=spec["output"],
                            solid_s=a["total_s"],
                            mix_s=b["total_s"],
                            speedup=a["total_s"] / b["total_s"],
                            ttft_cost=b["last_ttft_s"] - a["last_ttft_s"],
                            sustained_lead=last + 1 if last < len(left) else None,
                        )
                    )
    for filename, table in (("summary", rows), ("curves", steps), ("pairs", pairs)):
        if not table:
            continue
        with (root / (filename + ".csv")).open("w", newline="") as f:
            out = csv.DictWriter(f, fieldnames=table[0])
            out.writeheader()
            out.writerows(table)
    for key in sorted({(r["run"], r["pages"], r["mode"]) for r in pairs}):
        vals = [r for r in pairs if (r["run"], r["pages"], r["mode"]) == key]
        print(
            *key,
            "n",
            len(vals),
            "median",
            round(median(r["speedup"] for r in vals), 3),
            "lead",
            [r["sustained_lead"] for r in vals],
        )
    print("excluded", skipped)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    summarize(args.root)
