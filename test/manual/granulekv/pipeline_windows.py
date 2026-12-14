"""Check both TP histories against the physical reads and real forward intervals."""

from argparse import ArgumentParser
import json
from pathlib import Path

from loogle_summary import daemon_batches
from pipeline_report import load, duration, overlap


def audit_windows(events, rows, batches):
    out = []
    for req in rows:
        rid = req["rid"]
        arms = [x for x in events if x["event"] == "arm" and x["rid"] == rid]
        restore = [
            x
            for x in events
            if x["event"] == "forward" and x["mode"] == "EXTEND" and rid in x["rids"]
        ]
        if (
            len(restore) != 1
            or [x["start"] for x in arms] != [0, 4]
            or len({(x["generation"], x["step"]) for x in arms}) != 1
            or any(x["end"] > restore[0]["begin"] for x in arms)
        ):
            raise ValueError("missing, duplicated or late arm")
        start, forward = arms[0]["begin"], restore[0]["begin"]
        decodes = [
            (x["begin"], x["end"])
            for x in events
            if x["event"] == "forward"
            and x["mode"] == "DECODE"
            and x["begin"] >= start
            and x["end"] <= forward
        ]
        physical = []
        for x in batches:
            t = x["done_monotonic_ns"] / 1e9
            if x["operation"] == "read" and start <= t <= restore[0]["end"]:
                physical.append(
                    (t - x["io_elapsed_ms"] / 1000, t, x["transferred_bytes"])
                )
        # In synchronous B2 Extend both requests may share one physical batch.
        # Only attribute by time for an isolated restore; never assign peer bytes.
        single = len(restore[0]["rids"]) == 1
        io = [(a, b) for a, b, _ in physical] if single else []
        first = sum(x["gpu"] + x["cpu"] for x in arms)
        if single and first > sum(z for a, b, z in physical):
            raise ValueError("no matching physical read")
        out.append(
            dict(
                rid=rid,
                early_bytes=first,
                lead_s=forward - start,
                decode_steps=len(decodes),
                decode_s=duration(decodes),
                read_before_extend_s=duration(io, start, forward),
                read_decode_s=overlap(io, decodes),
                physical_window_count=len(io) if single else None,
                arm_s=arms[-1]["end"] - start,
                extend_s=restore[0]["end"] - forward,
            )
        )
    return out


def analyze(folder, labels):
    batches = list(daemon_batches(folder / "owner.log"))
    out = {}
    for label in labels:
        rows = load(folder / (label + ".json"))["requests_detail"]
        traces = [
            load(folder / f"{label}-after.json.rank-{rank}.json.pipeline")
            for rank in range(2)
        ]

        def identity(x):
            return tuple(
                x.get(k)
                for k in (
                    "event",
                    "rid",
                    "generation",
                    "step",
                    "start",
                    "mode",
                    "rids",
                    "lengths",
                    "decision",
                )
            )

        if list(map(identity, traces[0])) != list(map(identity, traces[1])):
            raise ValueError("TP2 execution mismatch")
        out[label] = [
            audit_windows(events, rows, [b for b in batches if b["rank"] == i])
            for i, events in enumerate(traces)
        ]
    return out


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--cases")
    args = p.parse_args()
    labels = (
        args.cases.split(",")
        if args.cases
        else load(args.folder / "pipeline.json")["cases"]
    )
    print(json.dumps(analyze(args.folder, labels), indent=2))
