"""Compare the fixed outputs separately from dynamic batching. Only use closed runs."""

import argparse
import json
from pathlib import Path

from semantic_index import load
from semantic_summary import distribution


def summarize(runs):
    reports = {}
    shapes = {}
    arrivals = {}
    for root in runs:
        r = load(root / "result.json")
        if r["status"] != "PASS" or not all(
            r[k] for k in ("dma_closed", "mps_stopped", "protected_prefix_untouched")
        ):
            raise ValueError("run did not close")
        http = (root / "cases.json").exists()
        if http:
            files = [root / (k + ".json") for k in load(root / "cases.json")]
            files.sort(key=lambda p: not p.stem.endswith("-ssd"))
            events = [
                {
                    q["rid"]: q["ids"]
                    for q in map(
                        json.loads,
                        (root / f"events-{i}.jsonl").read_text().splitlines(),
                    )
                }
                for i in range(2)
            ]
        else:
            files = sorted((root / "samples").glob("*.json"))
        if not files:
            raise ValueError("no samples")
        for path in files:
            row = load(path)
            ranks = row["ranks" if http else "rank_deltas"]
            obs = row["observations"]
            if any(r.get("profile_cache") for r in obs):
                raise ValueError("profiling run cannot enter performance comparison")
            if len(ranks) != 2 or len(obs) != 2 or obs[0]["plans"] != obs[1]["plans"]:
                raise ValueError("TP2 plan disagreement")
            report = {"ranks": []}
            for sample, rank in zip(obs, ranks, strict=True):
                stats = sample["stats"]
                io = rank["io"]
                cache = sample.get("cache") or {}
                report["ranks"].append(
                    {
                        "cache": cache,
                        "policy_ms": stats.get("policy_ns", 0) / 1e6,
                        "feedback_ms": stats.get("feedback_ns", 0) / 1e6,
                        "background_pages": stats.get("background_pages", 0),
                        "proposed_groups": stats.get("proposed_groups", 0),
                        "rejected_candidates": stats.get("admission_skipped", 0),
                        "deadline_skips": stats.get("deadline_skips", 0),
                        "unused_eviction_fraction": (
                            cache.get("unused_evicted", 0) / cache["cpu_prefetched"]
                            if cache.get("cpu_prefetched")
                            else None
                        ),
                        "physical_commands": io["readv_commands"],
                        "ssd_to_cpu": io["cpu_read_bytes"],
                        "ssd_to_gpu": io["gpu_read_bytes"],
                        "h2d": io.get("history_h2d_bytes", 0),
                        "d2h": cache.get("retained", 0) * 32768
                        + io.get("history_d2h_bytes", 0),
                        "demand": {
                            phase: {
                                key: stats.get(phase + "_" + key, 0)
                                for key in ("pages", "batches", "wait_ns", "small_ns")
                            }
                            for phase in ("extend", "decode", "discarded")
                        },
                    }
                )
            if http:
                requests = row["requests_detail"]
                label = row["label"]
                raw = json.loads(
                    (root / (label + ".jsonl")).read_text().splitlines()[-1]
                )
                report.update(
                    {
                        k: distribution([q[k] for q in requests])
                        for k in ("ttft", "e2e", "tpot", "queue_s")
                    }
                )
                report.update(
                    itl=distribution([v for seq in raw["itls"] for v in seq]),
                    service=distribution([q["e2e"] - q["queue_s"] for q in requests]),
                    first_service=distribution(
                        [q["ttft"] - q["queue_s"] for q in requests]
                    ),
                    throughput=row["throughput"],
                    offered=row["target_rps"],
                    measured=row["actual_rps"],
                    differences=[],
                    requests=len(requests),
                )
                for first in (True, False):
                    subset = [q["ttft"] for q in requests if q["first"] == first]
                    report["first" if first else "return"] = (
                        distribution(subset) if subset else None
                    )
                trace = (label.split("-")[0], row["target_rps"])
                key = (trace, "schedule")
                schedule = [
                    (q["rid"].removeprefix(label + "-"), q["planned_s"], q["document"])
                    for q in requests
                ]
                if arrivals.setdefault(key, schedule) != schedule:
                    raise ValueError("different trace")
                for q in requests:
                    rid = q["rid"]
                    ids = events[0][rid]
                    if ids != events[1][rid] or len(ids) != 32:
                        raise ValueError("inconsistent HTTP reply")
                    ref = arrivals.setdefault(
                        (trace, rid.removeprefix(label + "-")), ids
                    )
                    if ids != ref:
                        report["differences"].append(
                            {
                                "rid": rid,
                                "token": next(
                                    i + 1
                                    for i, (a, b) in enumerate(zip(ids, ref))
                                    if a != b
                                ),
                            }
                        )
            else:
                key = (row["batch"], row["n"])
                for out in row["outputs"]:
                    ids = out["output_ids"]
                    if len(ids) != key[1] or shapes.setdefault(key, ids) != ids:
                        raise ValueError(f"output mismatch at {path}")
                if row["n"] == 4:
                    for o in obs:
                        if (
                            shapes.setdefault((key, "mask"), o["selection"])
                            != o["selection"]
                        ):
                            raise ValueError("selection mismatch")
                report.update({k: row[k] for k in ("ttft", "service", "decode")})
                times = row.get("token_timestamps_seconds")
                if (
                    times
                    and row["n"] > 1
                    and all(
                        [n for _, n in seq] == list(range(1, row["n"] + 1))
                        for seq in times
                    )
                ):
                    intervals = [
                        b[0] - a[0] for seq in times for a, b in zip(seq, seq[1:])
                    ]
                    report.update(
                        itl=distribution(intervals),
                        tpot=sum(intervals) / len(intervals),
                    )
            reports[str(path)] = report
    return reports


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    print(json.dumps(summarize(p.parse_args().runs), indent=2))
