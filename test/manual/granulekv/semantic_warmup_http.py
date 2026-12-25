"""Fixed question splits; all arrivals use the existing SGLang streaming driver."""

import os
from pathlib import Path

from loogle_data import make_trace
from semantic_index import digest, load, write
from semantic_trace import cohort


def prepare(traffic, workload, protocol):
    path = traffic / "bundle.json"
    bundle = load(path)
    if digest(path) != protocol["bundle"]:
        raise ValueError("changed question bundle")
    questions = cohort(bundle)
    by_id = {q["id"]: q for q in bundle["requests"]}
    for g in "ABC":
        selected = [q for q in questions if q["group"] == g]

        def save(tag, rows, g=g):
            if len({q["document"] for q in rows}) != 4 or len(
                {q["id"] for q in rows}
            ) != len(rows):
                raise ValueError("invalid traffic cohort")
            trace = make_trace(rows, 42, 1.0)
            trace.update(bundle="bundle.json", bundle_sha256=protocol["bundle"])
            write(traffic / f"{g}-{tag}.json", trace)

        if workload == "high":
            save("32", selected)
        elif workload == "low":
            save("4", selected[::8])
        elif workload in ("history", "cached") and g == "C":
            training = [q for q in selected if q["seq"] < 4]
            if any(
                by_id[r["id"]]["token_sha256"] != r["sha"] for r in protocol["unseen"]
            ):
                raise ValueError("question identity changed")
            evaluation = [
                by_id[r["id"]]
                for r in protocol["unseen"]
                if by_id[r["id"]]["group"] == g
            ]
            if len(evaluation) != 16 or {q["id"] for q in training} & {
                q["id"] for q in evaluation
            }:
                raise ValueError("invalid holdout")
            save("train", training)
            save("16", evaluation)


def matrix(trial, traffic, run, rate):
    workload = os.environ["GKV_WORKLOAD"]
    training = workload in ("history", "cached")
    prepare(traffic, workload, load(Path(os.environ["GKV_DEMAND_PROTOCOL"])))
    if os.getenv("GKV_REFERENCE_MATRIX"):
        reference = load(Path(os.environ["GKV_REFERENCE_MATRIX"]))
        if (
            reference["workload"] != "standard"
            or reference["seed"] != 42
            or reference["policy"] != os.environ["GKV_DEMAND_POLICY"]
        ):
            raise ValueError("incompatible reference rate")
        rate = reference["rate"]
    arms = ["full", "D1", "D2", os.environ["GKV_DYNAMIC"]]
    n = {"low": 4, "standard": 8, "high": 32, "history": 16, "cached": 16}[workload]
    groups = "C" if training or workload == "high" else "ABC"
    write(
        run / "matrix.json",
        {
            "rate": rate,
            "arms": arms,
            "groups": groups,
            "seed": 42,
            "workload": workload,
            "policy": os.environ["GKV_DEMAND_POLICY"],
            "n": n,
        },
    )
    for factor in (50, 90):
        for j, group in enumerate(groups):
            shift = (j + int(factor == 90)) % len(arms)
            for name in arms[shift:] + arms[:shift]:
                label = f"t{factor}-{group}-{name}"
                if training:
                    trial(
                        name,
                        group,
                        rate * factor / 100,
                        "learn-" + label,
                        n=16,
                        training=True,
                    )
                trial(
                    name,
                    group,
                    rate * factor / 100,
                    label,
                    n=n,
                    retain=training,
                    cached=workload == "cached",
                )
