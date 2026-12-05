"""Summarize event-window attribution, without equating windows with SM activity."""

import argparse
import json
import statistics
from pathlib import Path


def union_ms(intervals):
    total, end = 0.0, float("-inf")
    for start, stop in sorted(intervals):
        if stop < start:
            raise ValueError("reversed interval")
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return total


def overlap_ms(load, forwards):
    return union_ms(
        [
            (max(load["start_ms"], f["start_ms"]), min(load["end_ms"], f["end_ms"]))
            for f in forwards
            if max(load["start_ms"], f["start_ms"]) < min(load["end_ms"], f["end_ms"])
        ]
    )


def distribution(values):
    return (
        dict(
            count=len(values),
            total_ms=sum(values),
            median_ms=statistics.median(values),
            max_ms=max(values),
        )
        if values
        else dict(count=0, total_ms=0)
    )


def summarize(events):
    loads = [x for x in events if x["kind"] == "h2d"]
    forwards = [x for x in events if x["kind"] == "forward"]
    waits = [x for x in events if x["kind"] == "layer_wait"]
    result = dict(
        h2d=[],
        counts={},
        timing_scope="CUDA stream/event windows include host launch gaps; overlaps do not prove simultaneous active SM instructions",
    )
    for load in loads:
        related = [x for x in waits if x["load_id"] == load["load_id"]]
        prefill_waits = [x for x in related if x.get("mode") == "1"]
        result["h2d"].append(
            dict(
                load_id=load["load_id"],
                tokens=load["tokens"],
                h2d_ms=load["duration_ms"],
                decode_overlap_ms=overlap_ms(
                    load, [f for f in forwards if f["decode"]]
                ),
                prefill_overlap_ms=overlap_ms(
                    load, [f for f in forwards if not f["decode"]]
                ),
                wait_window_ms=union_ms(
                    [(w["start_ms"], w["end_ms"]) for w in related]
                ),
                pending_wait_window_ms=union_ms(
                    [
                        (w["start_ms"], w["end_ms"])
                        for w in related
                        if w["pending_at_host"]
                    ]
                ),
                wait_calls=len(related),
                prefill_wait_window_ms=union_ms(
                    [(w["start_ms"], w["end_ms"]) for w in prefill_waits]
                ),
                pending_wait_calls=sum(w["pending_at_host"] for w in related),
                requests=sorted(
                    {rid for w in related for rid in w.get("requests", [])}
                ),
                per_layer=[
                    dict(
                        layer=layer,
                        wait_window_ms=union_ms(
                            [
                                (w["start_ms"], w["end_ms"])
                                for w in related
                                if w.get("layer") == layer
                            ]
                        ),
                        calls=sum(w.get("layer") == layer for w in related),
                        pending_calls=sum(
                            w.get("layer") == layer and w["pending_at_host"]
                            for w in related
                        ),
                    )
                    for layer in sorted({w["layer"] for w in related if "layer" in w})
                ],
            )
        )
    for kind in ["bubble_retain", "bubble_continue", "bubble_resume"]:
        result["counts"][kind] = sum(x["kind"] == kind for x in events)
    for kind in [
        "schedule",
        "h2d_submit",
        "partition_delay_hits",
        "snapshot_candidates",
    ]:
        rows = [x for x in events if x["kind"] == kind]
        result[kind] = dict(
            cpu=distribution([x["cpu_ms"] for x in rows]),
            wall=distribution([x["wall_ms"] for x in rows]),
        )
    result["forward"] = dict(
        decode=distribution([x["duration_ms"] for x in forwards if x["decode"]]),
        prefill=distribution([x["duration_ms"] for x in forwards if not x["decode"]]),
    )
    result["ready_wait_overhead"] = distribution(
        [w["duration_ms"] for w in waits if not w["pending_at_host"]]
    )
    result["restore_schedule_cpu"] = distribution(
        [
            x["cpu_ms"]
            for x in events
            if x["kind"] == "schedule"
            and x.get("mode") == "1"
            and any(r.endswith("-restore") for r in x.get("requests", []))
        ]
    )
    result["restore_batches"] = [
        {
            k: x[k]
            for k in [
                "requests",
                "batch_size",
                "extend_tokens",
                "consumer",
                "duration_ms",
            ]
        }
        for x in forwards
        if not x["decode"]
        and any(r.endswith("-restore") for r in x.get("requests", []))
    ]
    result["d2h"] = distribution(
        [x["duration_ms"] for x in events if x["kind"] == "d2h"]
    )
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--events", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        p.error("output must be new")
    result = summarize([json.loads(line) for line in a.events.read_text().splitlines()])
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
