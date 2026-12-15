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
        decisions = [x for x in events if x["event"] == "decision" and x["rid"] == rid]
        resume = [x for x in events if x["event"] == "resume" and x["rid"] == rid]
        hold = bool(decisions) and decisions[0]["decision"] == "hold"
        if (
            len(decisions) > 1
            or len(resume) != int(hold)
            or (decisions and decisions[0]["generation"] != arms[0]["generation"])
            or (
                hold
                and (
                    len(decodes) != 1
                    or resume[0]["decision"] != "resume"
                    or not start
                    <= decisions[0]["at"]
                    <= decodes[0][0]
                    < decodes[0][1]
                    <= resume[0]["at"]
                    <= forward
                    or decisions[0]["remaining"] < decisions[0]["cost"]
                    or not any(
                        e.get("begin") == decodes[0][0]
                        and e.get("rids") == [decisions[0]["old"]]
                        for e in events
                    )
                )
            )
            or (not hold and decodes)
        ):
            raise ValueError("inconsistent held batch or unauthorized Decode")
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
                decision=decisions[0] if decisions else None,
                hold_s=resume[0]["at"] - decisions[0]["at"] if hold else 0,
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


def audit_reads(sidecar, events, batches):
    """Correlate the client clock with this rank's real daemon receipts."""
    physical = {r["request_id"]: r for r in batches if r["operation"] == "read"}
    arms = {
        (e["rid"], e["generation"], e["start"]): e
        for e in events
        if e["event"] == "arm" and e["cpu"] + e["gpu"]
    }
    for r in sidecar["reads"]:
        arm = arms.pop((r["rid"], r["generation"], r["layer"]))
        io = physical.pop(r["request_id"])
        end = io["done_monotonic_ns"] / 1e9
        if not (
            arm["begin"] <= r["enqueued"] <= r["submitted"] <= r["complete"]
            and all(
                r["submitted"] <= r[k] <= r["complete"]
                for k in ("gpu_ready_at", "host_ready_at")
            )
            and arm["gpu"] + arm["cpu"] == io["transferred_bytes"]
            and r["submitted"] <= end <= r["complete"] + 0.01
        ):
            raise ValueError("invalid client timing or mismatched read receipt")
    if arms:
        raise ValueError("untimed early window")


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
                    "old",
                    "reason",
                    "remaining",
                    "cost",
                )
            )

        if list(map(identity, traces[0])) != list(map(identity, traces[1])):
            raise ValueError("TP2 execution mismatch")
        for i in range(2):
            clocks = folder / f"{label}-after.json.rank-{i}.json.reads"
            if clocks.exists():
                audit_reads(
                    load(clocks), traces[i], [b for b in batches if b["rank"] == i]
                )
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
