"""Attribute the old request's largest gap to the new request, with real per-rank IO deadlines."""

from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path

from pipeline_report import load, duration, dispatch_gaps


def details(spans, rid, newcomer, left, right):
    last_model = None
    own = []
    other = []
    ready = {}
    queued = []
    clipped = defaultdict(list)
    for tag, a, b, x in spans:
        if tag == "ready":
            ready[x["handle"]] = b
        if tag == "enqueue_to_submit" and x.get("rid") == newcomer:
            queued.append((a, b, x))
        if tag == "forward":
            if rid in x["rids"] and a < right and b > left:
                own.append((a, b))
            if newcomer in x["rids"] and x["mode"] == "EXTEND":
                other.append((a, b))
        if tag == "cuda_model" and rid in x["rids"] and a < left:
            last_model = b
        if a < right and b > left:
            clipped[tag].append((a, b))

    def time(tags):
        return duration([v for tag in tags.split() for v in clipped[tag]], left, right)

    waits = [(a, b) for _, a, b, x in dispatch_gaps(spans) if rid in x["rids"]]
    delays = sorted((x["window"], a, b, ready[x["handle"]]) for a, b, x in queued)
    return dict(
        launches_during_gap=len([a for a, b in own if a >= left]),
        own_forward=duration(own, left, right),
        new_extend=duration(other, left, right),
        wait_for_result_processing=duration(waits, left, right),
        previous_model_end_from_left_s=last_model - left
        if last_model is not None
        else None,
        reserve=time("reserve"),
        admit=time("admit"),
        input_identity=time("radix input_digest"),
        control=time("tp_control"),
        selection_with_tp_copy=time("tp_selection_and_copy"),
        window=time("window"),
        wait=time("gpu_wait join transfer_wait"),
        tail_drain=time("tail drain release"),
        h2d_events=time("cuda_h2d"),
        read_windows=len(delays),
        first_two_ready_s=(
            max(d for _, _, _, d in delays[:2]) - delays[0][1]
            if len(delays) >= 2
            else None
        ),
        first_two_after_arm_s=(
            max(d for _, _, _, d in delays[:2]) - delays[1][1]
            if len(delays) >= 2
            else None
        ),
    )


def attribute(folder, report, label):
    data = load(folder / (label + ".json"))
    index = 1 if label.startswith("high") else 0
    old = report[label]["requests"][index]
    rows = data["requests_detail"]
    newcomer = rows[index + 1]["rid"] if index + 1 < len(rows) else None
    left, right = [rows[0]["send"] + t for t in old["gap"]]
    return dict(
        old=old["rid"],
        new=newcomer,
        gap=right - left,
        sse_max=old["sse_max"],
        daemon_read_union=old["read_span"],
        ranks=[
            details(
                load(folder / (label + f"-after.json.rank-{rank}.json.spans")),
                old["rid"],
                newcomer,
                left,
                right,
            )
            for rank in (0, 1)
        ],
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    summary = load(args.folder / "report.json")
    print(
        json.dumps(
            {
                k: attribute(args.folder, summary, k)
                for k in summary
                if k.startswith(("high-", "D"))
            },
            indent=2,
        )
    )
