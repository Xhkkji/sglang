"""Report only completed runs. Pool requests for percentiles, not per-group averages."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from semantic_index import load


def distribution(values):
    a = np.asarray(values, float)
    return {
        k: float(v)
        for k, v in zip(
            ("p50", "p95", "p99", "max"), np.percentile(a, [50, 95, 99, 100])
        )
    }


def pressure(run):
    samples = defaultdict(list)
    for path in sorted((run / "samples").glob("*.json")):
        row = load(path)
        label = f"{row['name']}-b{row['batch']}-n{row['n']}-{row['mode']}"
        samples[label].append(row)
    results = {}
    for label, rows in samples.items():
        values = defaultdict(list)
        for row in rows:
            for metric in ("service", "ttft", "decode"):
                values[metric].append(row[metric])
            for key in (
                "cpu_read_bytes",
                "gpu_read_bytes",
                "readv_commands",
                "readv_segments",
                "history_h2d_bytes",
            ):
                values[key].append(sum(r["io"].get(key, 0) for r in row["rank_deltas"]))
            for key in (
                "extend_pages",
                "extend_batches",
                "decode_pages",
                "decode_batches",
                "discarded_pages",
                "prefetch_pages",
                "prefetch_batches",
                "extend_wait_ns",
                "decode_wait_ns",
                "decode_small_ns",
                "window_ready_ns",
                "finish_ns",
                "policy_ns",
                "feedback_ns",
                "background_join_ns",
                "background_pages",
                "background_batches",
            ):
                values[key].append(
                    max(r["stats"].get(key, 0) for r in row["observations"])
                )
        results[label] = {
            "medians": {k: float(np.median(v)) for k, v in values.items()},
            "runs": values["service"],
        }
    return results


def traffic(run):
    # Saturation changes batch shape. Compare the exact same arrival schedule.
    events = {
        q["rid"]: q["ids"]
        for q in map(json.loads, (run / "events-0.jsonl").read_text().splitlines())
    }
    groups = defaultdict(list)
    for key in load(run / "cases.json"):
        if key == "calibration":
            continue
        row = load(run / f"{key}.json")
        groups[(key.split("-")[0], row["arm"])].append(row)
    results = {}
    for (rate, name), rows in groups.items():
        assert sorted(r["group"] for r in rows) == list(
            load(run / "matrix.json").get("groups", "ABC")
        )
        details = [q for r in rows for q in r["requests_detail"]]
        obs = [r["observations"][0] for r in rows]
        matches = []
        divergences = []
        for row in rows:
            label = row["label"]
            base = f"{rate}-{row['group']}-full"
            reference = {
                q["rid"]: q for q in load(run / f"{base}.json")["requests_detail"]
            }
            for d in row["requests_detail"]:
                ref_id = base + d["rid"].removeprefix(label)
                ref = reference[ref_id]
                assert (
                    ref["planned_s"] == d["planned_s"]
                    and ref["document"] == d["document"]
                )
                a, b = events[ref_id], events[d["rid"]]
                assert len(a) == len(b) == 32
                matches.append((a == b, ref["output"] == d["output"], a[0] == b[0]))
                if a != b:
                    first = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
                    divergences.append(
                        {
                            "rid": d["rid"],
                            "token": first + 1,
                            "reference": a[first],
                            "actual": b[first],
                        }
                    )
        itl = []
        for r in rows:
            raw = json.loads(
                (run / (r["label"] + ".jsonl")).read_text().splitlines()[-1]
            )
            for stream in raw["itls"]:
                itl.extend(stream)
        item = {
            k: distribution([d[k] for d in details])
            for k in ("ttft", "tpot", "e2e", "queue_s")
        }
        item.update(
            itl=distribution(itl),
            divergences=divergences,
            same_ids=sum(m[0] for m in matches),
            same_text=sum(m[1] for m in matches),
            same_first=sum(m[2] for m in matches),
            requests=len(details),
            tokens_s=len(details) * 32 / sum(r["http_s"] for r in rows),
            target_rps=rows[0]["target_rps"],
            actual_rps=[r["actual_rps"] for r in rows],
            demand_batches=sum(
                o["stats"].get(p + "_batches", 0)
                for o in obs
                for p in ("extend", "decode")
            ),
            policy_s=sum(o["stats"]["policy_ns"] for o in obs) / 1e9,
        )
        # Preserve demand_batches (rank 0, both phases) for older reports.
        # These metrics aggregate each group's larger rank value, never their sum.
        for key in (
            "extend_batches",
            "decode_batches",
            "extend_pages",
            "decode_pages",
            "policy_ns",
            "decode_small_ns",
            "decode_wait_ns",
            "extend_wait_ns",
            "background_join_ns",
            "feedback_ns",
        ):
            item[key] = sum(
                max(o["stats"].get(key, 0) for o in r["observations"]) for r in rows
            )
        item["cpu_bytes"] = sum(
            rank["io"]["cpu_read_bytes"] for r in rows for rank in r["ranks"]
        )
        item["background_pages"] = sum(
            o["stats"].get("background_pages", 0) for o in obs
        )
        item["classes"] = {}
        for prefix in ("shortdep_qa", "longdep_qa"):
            # These are dataset labels, not prompt length bins.
            ids = [i for i, d in enumerate(details) if prefix + ":" in d["rid"]]
            item["classes"][prefix] = {
                "count": len(ids),
                "same_ids": sum(matches[i][0] for i in ids),
            }
        history = {k: v for o in obs for k, v in o["decisions"].items()}
        for tag, hot in (("first", False), ("repeat", True)):
            split = [d for d in details if d["first"] != hot]
            item[tag] = {
                "n": len(split),
                "ttft": distribution([d["ttft"] for d in split]) if split else None,
            }
        if name in ("assoc25", "frequency25", "D2", "D3", "D4", "D5"):
            for tag, prior in (("no_completed", False), ("with_completed", True)):
                split = [d for d in details if bool(history[d["rid"]]) == prior]
                item[tag] = {
                    "n": len(split),
                    "ttft": distribution([d["ttft"] for d in split]) if split else None,
                }
        results[f"{rate}-{name}"] = item
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    run = parser.parse_args().run
    receipt = load(run / "result.json")
    if (
        receipt["status"] != "PASS"
        or not receipt["dma_closed"]
        or not receipt["mps_stopped"]
    ):
        raise RuntimeError("missing closure")
    print(
        json.dumps(
            (traffic if (run / "cases.json").exists() else pressure)(run), indent=2
        )
    )


if __name__ == "__main__":
    main()
