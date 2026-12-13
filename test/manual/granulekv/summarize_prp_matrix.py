"""Paired Engine-level TP2 Mix results, with a separate 128-output confirmation."""

import json
import sys
from pathlib import Path
from statistics import median


def summarize(data):
    by_key = {}
    reference = None
    for row in data["cases"]:
        outputs = [r["output_ids"] for r in row["outputs"]]
        assert len(outputs) == row["batch"]
        for ids in outputs:
            n = len(ids)
            assert n == row["n"]
            if reference is not None:
                common = min(n, len(reference))
                assert ids[:common] == reference[:common]
            if reference is None or n > len(reference):
                reference = ids
        key = (row["n"], row["cache"], row["batch"], row["mode"])
        assert row["repeat"] == len(by_key.get(key, []))
        delta = row["rank_deltas"]
        by_key.setdefault(key, []).append(
            dict(
                ttft=max(row["ttft_seconds"]),
                service=row["service_with_drain_seconds"],
                tpot_ms=1000 * max(row["tpot_seconds"]),
                throughput=row["output_tokens_per_second"],
                wait_gpu_ms=max(r["stats"].get("mixed_wait_gpu_ns", 0) for r in delta)
                / 1e6,
                history_h2d=sum(r["io"]["history_h2d_bytes"] for r in delta),
                commands_per_rank=(
                    delta[0]["io"].get("readv_commands", 0)
                    if row["mode"] != "16"
                    else (
                        delta[0]["io"]["cpu_read_bytes"]
                        + delta[0]["io"]["gpu_read_bytes"]
                    )
                    // 16384
                ),
            )
        )
    assert len(by_key) == 15 and len(data["cases"]) == 51
    stats = {}
    for key, rows in by_key.items():
        n, cache, batch, mode = key
        base = by_key[n, cache, batch, "16"]
        assert len(rows) == len(base) == (5 if n == 32 else 1)
        entry = {k: median(r[k] for r in rows) for k in rows[0]}
        for k in ("ttft", "service", "tpot_ms"):
            entry[k + "_ratio"] = entry[k] / median(r[k] for r in base)
            entry[k + "_wins"] = sum(r[k] < b[k] for r, b in zip(rows, base))
            entry[k + "_regressions"] = sum(
                r[k] > 1.03 * b[k] for r, b in zip(rows, base)
            )
        stats[f"{n}-{cache}-b{batch}-{mode}"] = entry
    candidate = data["candidate"]
    cold = stats[f"32-cold-b2-{candidate}"]
    checks = {
        "ttft_drop_15_percent": cold["ttft_ratio"] <= 0.85,
        "cold_service": cold["service_ratio"] < 1 and cold["service_wins"] >= 4,
        "confirmation": all(
            stats[f"128-cold-b2-{candidate}"][k + "_ratio"] < 1
            for k in ("ttft", "service")
        ),
    }
    # A repeatable regression means both the median and a majority of
    # matched rounds deteriorate by >3%. Also report the single long trial.
    for workload in ("cold-b1", "cold-b2", "hot-b2"):
        row = stats[f"32-{workload}-{candidate}"]
        for k in (
            ("ttft", "service", "tpot_ms") if workload != "cold-b2" else ("tpot_ms",)
        ):
            checks[workload + "_" + k] = not (
                row[k + "_ratio"] > 1.03 and row[k + "_regressions"] >= 3
            )
    return dict(
        candidate=candidate,
        performance_pass=all(checks.values()),
        checks=checks,
        stats=stats,
    )


if __name__ == "__main__":
    root = Path(sys.argv[1])
    for name in (
        "result.json",
        "owner-closed.json",
        "runtime-closed.json.rank-0",
        "runtime-closed.json.rank-1",
    ):
        assert json.loads((root / name).read_text())["dma_closed"]
    data = json.loads((root / "model-result.json").read_text())
    assert data["status"] == "PASS"
    result = summarize(data)
    (root / "paired-results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["checks"])
    for key, value in sorted(result["stats"].items()):
        print(
            key,
            *(
                round(value[k], 4)
                for k in ("ttft", "service", "tpot_ms", "throughput", "wait_gpu_ms")
            ),
        )
