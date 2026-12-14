"""Offline TP2 HTTP attribution and Chrome trace. No model or CUDA imports."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path

import numpy as np

from loogle_summary import audit, daemon_batches


def load(path):
    return json.loads(path.read_text())


def union(intervals):
    out = []
    for a, b in sorted(intervals):
        if not math.isfinite(a + b) or b < a:
            raise ValueError("invalid event clock")
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        elif a < b:
            out.append((a, b))
    return out


def duration(intervals, lo=-math.inf, hi=math.inf):
    return sum(max(0, min(hi, b) - max(lo, a)) for a, b in union(intervals))


def overlap(left, right):
    a, b = union(left), union(right)
    i = j = 0
    s = 0
    while i < len(a) and j < len(b):
        x, y = a[i]
        u, v = b[j]
        s += max(0, min(y, v) - max(x, u))
        if y <= v:
            i += 1
        else:
            j += 1
    return s


def blocked(rows, entry, admit):
    changes = sorted(
        {entry, admit}
        | {r[k] for r in rows for k in ("admitted", "retired") if entry < r[k] < admit}
    )
    return sum(
        b - a
        for a, b in zip(changes, changes[1:])
        if sum(r["admitted"] <= a < r["retired"] for r in rows) >= 2
    )


def dispatch_gaps(spans):
    """FIFO is guaranteed by the original TP2 overlap loop, not by request timing."""
    launches = [e for e in spans if e[0] == "forward"]
    results = [e for e in spans if e[0] == "result"]
    for launch, result in zip(launches, results, strict=True):
        _, _, sent, attrs = launch
        _, processed, _, info = result
        if attrs["rids"] != info["rids"] or sent > processed:
            raise ValueError("invalid FIFO forward/result order")
        yield ("await_result_processing", sent, processed, attrs)


def summarize_spans(spans, io):
    by = defaultdict(list)
    reasons = Counter()
    step = defaultdict(Counter)
    for tag, a, b, x in spans:
        by[tag].append((a, b))
        if tag == "rolling":
            reasons.update({k: v for k, v in x.items() if k not in ("rid", "layer")})
        elif x.get("rids"):
            step["B" + str(len(x["rids"]))][tag] += b - a
    wait = by["gpu_wait"] + by["join"] + by["transfer_wait"]
    return dict(
        seconds={k: duration(v) for k, v in by.items()},
        rolling=dict(reasons),
        by_batch_s={k: dict(v) for k, v in step.items()},
        wait_union_s=duration(wait),
        read_wait_overlap_s=overlap(wait, io),
        read_attention_overlap_s=overlap(by["cuda_attention"], io),
    )


def report(folder, label, batches, events, trace=False):
    data = load(folder / (label + ".json"))
    audit(data, batches)
    raw = load(folder / (label + ".jsonl"))
    rows = data["requests_detail"]
    base = rows[0]["send"]
    end = base + data["through_release_s"]
    trace_rows = []

    def emit(pid, lane, name, a, b, attrs):
        if trace:
            trace_rows.append(
                dict(
                    name=name,
                    ph="X",
                    pid=pid,
                    tid=lane,
                    ts=(a - base) * 1e6,
                    dur=max(0.01, (b - a) * 1e6),
                    args=attrs,
                )
            )

    per_rank = []
    reads = []
    observed = []
    diagnostic = (folder / (label + "-after.json.rank-0.json.spans")).exists()
    if (
        (folder / "pipeline.json").exists()
        and load(folder / "pipeline.json")["trace"]
        and not diagnostic
    ):
        raise ValueError("diagnostic span file missing")
    for rank in (0, 1):
        io = []
        handles = set()
        for x in batches:
            t = x["done_monotonic_ns"] / 1e9
            if x["rank"] == rank and base <= t <= end:
                a = t - x["io_elapsed_ms"] / 1000
                emit(
                    rank,
                    "daemon " + x["operation"],
                    x["operation"],
                    a,
                    t,
                    dict(handle=str(x["request_id"]), size=x["transferred_bytes"]),
                )
                if x["operation"] == "read":
                    io.append((a, t))
                    handles.add(str(x["request_id"]))
        reads += io
        if diagnostic:
            spans = load(folder / (label + f"-after.json.rank-{rank}.json.spans"))
            if {x["handle"] for name, a, b, x in spans if name == "ready"} != handles:
                raise ValueError(f"incomplete IO observations {label} rank {rank}")
            spans.extend(list(dispatch_gaps(spans)))
            for name, a, b, x in spans:
                emit(rank, name, name, a, b, x)
                if rank == 0 and name in {
                    "forward",
                    "result",
                    "await_result_processing",
                    "cuda_attention",
                    "cuda_h2d",
                    "window",
                    "tp_control",
                    "read_plan",
                    "input_digest",
                    "radix",
                    "tp_reduce",
                    "stream",
                    "cuda_model",
                    "admit",
                    "summary",
                    "reserve",
                    "gpu_wait",
                    "join",
                    "transfer_wait",
                    "drain",
                    "tail",
                    "tp_selection_and_copy",
                }:
                    observed.append((name, a, b, x))
            per_rank.append(summarize_spans(spans, io))
    sse = defaultdict(list)
    if diagnostic:
        for rid, n, t in load(folder / "sse.json"):
            sse[rid].append((n, t))
    info = []
    prior = []
    for row, gaps in zip(rows, raw["itls"], strict=True):
        rid = row["rid"]
        event = events[rid]
        entry, adm, ret = [event[k] for k in ("arrival", "admitted", "retired")]
        first = row["send"] + row["ttft"]
        if not row["send"] <= entry <= adm <= first or not gaps:
            raise ValueError("inconsistent timestamps or missing ITL")
        for name, a, b in (
            ("ingress", row["send"], entry),
            ("queue", entry, adm),
            ("first", adm, first),
            ("generation", first, ret),
        ):
            emit(2, rid, name, a, b, {})
        i = int(np.argmax(gaps))
        left = first + sum(gaps[:i])
        r = left + gaps[i]
        t = first
        for j, gap in enumerate(gaps):
            emit(3, rid, "ITL", t, t + gap, {"index": j + 1})
            t += gap
        for n, t in sse[rid]:
            emit(4, rid, "SSE", t, t, {"tokens": n})
        item = dict(
            rid=rid,
            queue=adm - entry,
            full=blocked(prior, entry, adm),
            ingress=entry - row["send"],
            ttft=row["ttft"],
            service=first - adm,
            e2e=row["e2e"],
            tpot=(row["e2e"] - row["ttft"]) / (event["output"] - 1),
            itl_max=gaps[i],
            itl_p99=float(np.percentile(gaps, 99)),
            itl_median=float(np.median(gaps)),
            gap=[left - base, r - base],
            read_completions=sum(left <= b <= r for a, b in reads),
            read_span=duration(reads, left, r),
        )
        if diagnostic:
            if not sse[rid]:
                raise ValueError("SSE clock missing")
            item["sse_max"] = max(
                (b[1] - a[1] for a, b in zip(sse[rid], sse[rid][1:])), default=None
            )
            item["sse_samples"] = len(sse[rid])
            cuts = defaultdict(list)
            for name, a, b, x in observed:
                if name in (
                    "forward",
                    "result",
                    "cuda_model",
                    "await_result_processing",
                ):
                    name += "_own" if rid in x["rids"] else "_other"
                if a <= r and b >= left:
                    cuts[name].append((a, b))
            item["in_gap_s"] = {k: duration(v, left, r) for k, v in cuts.items()}
            item["in_gap_s"]["wait_union"] = duration(
                cuts["gpu_wait"] + cuts["join"] + cuts["transfer_wait"], left, r
            )
            item["in_gap_s"]["read_during_other_forward"] = overlap(
                [(max(left, a), min(r, b)) for a, b in cuts["forward_other"]], reads
            )
        prior.append(event)
        info.append(item)
    if trace:
        with gzip.open(folder / (label + ".trace.json.gz"), "wt") as f:
            json.dump(
                {"traceEvents": trace_rows}, f, separators=(",", ":"), allow_nan=False
            )
    return dict(
        requests=info, seconds=data["http_s"], ranks=per_rank, read_s=duration(reads)
    )


def analyze(folder, cases, trace=False):
    batches = list(daemon_batches(folder / "owner.log"))
    events = {}
    for rank in (0, 1):
        local = {}
        for line in (folder / f"events-{rank}.jsonl").read_text().splitlines():
            x = json.loads(line)
            if x["rid"] in local:
                raise ValueError("duplicate RID")
            local[x["rid"]] = x
        if rank == 0:
            events = local
        elif events.keys() != local.keys() or any(
            any(
                events[k].get(f) != local[k].get(f)
                for f in ("output", "prefix", "tokens", "ids", "selection")
            )
            for k in events
        ):
            raise ValueError("TP event mismatch")
    return {case: report(folder, case, batches, events, trace) for case in cases}


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("--cases")
    cli.add_argument("--trace", action="store_true")
    args = cli.parse_args()
    cases = (
        args.cases.split(",")
        if args.cases
        else load(args.folder / "pipeline.json")["cases"]
    )
    data = analyze(args.folder, cases, args.trace)
    print(json.dumps(data, indent=2, allow_nan=False))
