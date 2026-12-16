"""Offline pooled HTTP metrics. Never open a device or start the engine."""

from collections import Counter
import json
from pathlib import Path
import re
import string
import sys

import numpy as np


def tokens(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return re.sub(r"\b(a|an|the)\b", " ", text).split()


def scores(output, answer):
    guess, gold = tokens(output), tokens(answer)
    overlap = sum((Counter(guess) & Counter(gold)).values())
    return (int(guess == gold), 2 * overlap / max(1, len(guess) + len(gold)))


def aggregate(groups):
    rows = [r for group in groups for r in group["requests_detail"]]
    if not rows or len(rows) != sum(g["requests"] for g in groups):
        raise ValueError("missing HTTP responses")
    ranks = [rank for g in groups for rank in g["ranks"]]
    io = Counter()
    for rank in ranks:
        io.update(rank["io"])
    calls = sum(rank["stats"]["attention_batch_calls"] for rank in ranks)
    doubles = sum(rank["stats"].get("attention_batch_size_2", 0) for rank in ranks)
    duration = sum(g["http_s"] for g in groups)
    drifts = [
        abs(row["send"] - group["requests_detail"][0]["send"] - row["planned_s"])
        for group in groups
        for row in group["requests_detail"]
    ]
    em, f1 = np.mean([scores(r["output"], r["answer"]) for r in rows], axis=0)
    result = dict(
        requests=len(rows),
        http_s=duration,
        rps=len(rows) / duration,
        out_tokens_s=len(rows) * 32 / duration,
        b2_call_fraction=doubles / calls,
        through_release_s=sum(g["through_release_s"] for g in groups),
        max_send_drift_s=max(drifts),
        read_amplification=(io["cpu_read_bytes"] + io["gpu_read_bytes"])
        / sum(r["unique_bytes"] for r in ranks),
        io_both_ranks=dict(io),
        em=float(em),
        token_f1=float(f1),
    )

    def summary(vals):
        return dict(
            mean=float(np.mean(vals)),
            p50=float(np.median(vals)),
            p95=float(np.percentile(vals, 95)),
        )

    for key in ("ttft", "tpot", "e2e", "queue_s"):
        result[key] = summary([r[key] for r in rows])
    for name, first in (("first", True), ("reuse", False)):
        part = [r for r in rows if r["first"] == first]
        result[name] = dict(
            ttft=summary([r["ttft"] for r in part]),
            queue_s=summary([r["queue_s"] for r in part]),
            ttft_minus_queue_s=summary([r["ttft"] - r["queue_s"] for r in part]),
        )
    result["arrival_rps"] = [g["actual_rps"] for g in groups]
    return result


def daemon_batches(path):
    # The two daemon writers can put adjacent JSON objects on the same line.
    decoder = json.JSONDecoder()
    with path.open() as stream:
        for line in stream:
            for match in re.finditer(r'\{"tag": "GranuleKV_BATCH_DONE"', line):
                batch, _ = decoder.raw_decode(line, match.start())
                yield batch


def audit(group, batches, *, single=False):
    rows = group["requests_detail"]
    start = min(r["send"] for r in rows)
    end = start + group["through_release_s"]
    for rank, item in enumerate(group["ranks"]):
        io = item["io"]
        local = [
            b
            for b in batches
            if b["rank"] == (None if single else rank)
            and start <= b["done_monotonic_ns"] / 1e9 <= end
        ]
        reads = [b for b in local if b["operation"] == "read"]
        if single and not io.get("readv_segments"):
            # In the legacy path each K or V command is a single 16 KiB fragment.
            expect = (io["gpu_read_bytes"] + io["cpu_read_bytes"]) // 16384
            io = dict(io, readv_commands=expect, readv_segments=expect)
        writes = [b for b in local if b["operation"] == "write"]
        if (
            sum(b["transferred_bytes"] for b in reads)
            != io["gpu_read_bytes"] + io["cpu_read_bytes"]
            or sum(b["transferred_bytes"] for b in writes) != io["cpu_write_bytes"]
            or sum(b["physical_command_count"] for b in reads) != io["readv_commands"]
            or sum(b["logical_fragment_count"] for b in reads) != io["readv_segments"]
        ):
            raise ValueError(f"owner and rank {rank} disagree for {group['label']}")


def compare(left, right):
    def keyed(group):
        return {
            r["rid"].removeprefix(group["label"] + "-"): r
            for r in group["requests_detail"]
        }

    a, b = keyed(left), keyed(right)
    if len(a) != left["requests"] or len(b) != right["requests"] or list(a) != list(b):
        raise ValueError("different request identities or order")
    return [key for key in a if a[key]["output"] != b[key]["output"]]


def summarize(folder):
    def read(name):
        return json.loads((folder / (name + ".json")).read_text())

    if read("result")["status"] != "PASS" or read("model-result")["status"] != "PASS":
        raise ValueError("only summarize a completed acceptance run")
    batches = list(daemon_batches(folder / "owner.log"))
    for group in "ABC":
        for label in ("smoke", "low", "high"):
            audit(read(label + "-" + group), batches)
    for label in ("calibration", "auto-A"):
        audit(read(label), batches)
    result = {
        name: aggregate([read(name + "-" + g) for g in "ABC"])
        for name in ("low", "high")
    }
    for name in ("high-A", "auto-A"):
        result[name] = aggregate([read(name)])
    differences = {
        group: compare(read("low-" + group), read("high-" + group)) for group in "ABC"
    }
    differences["auto-A"] = compare(read("high-A"), read("auto-A"))
    return dict(
        matrix=read("matrix"),
        pair=read("pair"),
        owner_audited=True,
        different_text_ids=differences,
        **result,
    )


if __name__ == "__main__":
    print(json.dumps(summarize(Path(sys.argv[1])), indent=2, allow_nan=False))
