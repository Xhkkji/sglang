"""Explicit experimental gates and paired screening. No change to product flags."""

import os
from pathlib import Path


def options(parser, http=False):
    parser.add_argument("--demand-replay", type=Path)
    parser.add_argument("--demand-cost", type=Path)
    parser.add_argument("--warm-batch", type=int, choices=(32, 128, 512), default=128)
    parser.add_argument("--warm-period", type=int, choices=(1, 4, 8), default=4)
    if http:
        parser.add_argument("--reference-matrix", type=Path)
        parser.add_argument(
            "--workload", choices=("standard", "high", "low", "history", "cached")
        )
        parser.add_argument("--dynamic", choices=("D3", "D4", "D5"), default="D4")


def environment(parser, args, enabled):
    if not enabled:
        if (
            args.demand_cost
            or getattr(args, "reference_matrix", None)
            or args.demand_replay
            or (args.warm_batch, args.warm_period) != (128, 4)
        ):
            parser.error("warmup flags require --arm demand or --workload")
        return {"GKV_DEMAND_POLICY": ""}
    if not args.demand_cost or not args.demand_replay:
        parser.error("require --demand-cost and --demand-replay")
    from semantic_index import digest, load

    protocol = load(args.demand_replay / "protocol.json")
    if protocol["calibration"] != digest(args.demand_cost):
        parser.error("stale calibration")
    if hasattr(args, "data") and protocol["bundle"] != digest(
        args.data / "bundle.json"
    ):
        parser.error("wrong questions")
    ref = getattr(args, "reference_matrix", None)
    if ref:
        receipt = load(ref.parent / "result.json")
        if not (
            receipt["status"] == "PASS"
            and receipt["dma_closed"]
            and receipt["mps_stopped"]
        ):
            parser.error("incomplete rate calibration")
    return {
        "GKV_REFERENCE_MATRIX": str(ref.resolve()) if ref else "",
        "GKV_DEMAND_POLICY": load(args.demand_replay / "frozen.json")["winner"],
        "GKV_DEMAND_COST": str(args.demand_cost.resolve()),
        "GKV_DEMAND_PROTOCOL": str((args.demand_replay / "protocol.json").resolve()),
        "GKV_DEMAND_BATCH": str(args.warm_batch),
        "GKV_DEMAND_PERIOD": str(args.warm_period),
        "GKV_WORKLOAD": getattr(args, "workload", "") or "",
        "GKV_DYNAMIC": getattr(args, "dynamic", ""),
    }


def pressure(sample, stop, results):
    results.update(
        placement=os.environ["GKV_DEMAND_POLICY"],
        batch_limit=int(os.environ["GKV_DEMAND_BATCH"]),
        period=int(os.environ["GKV_DEMAND_PERIOD"]),
    )
    for b in (1, 2):
        for name in ("full", "D2", "D4", "ssd"):
            sample(name, b, 4, check=True)
    if stop == "probe":
        return
    short = {}
    for b in (1, 2):
        for name in ("ssd", "full", "D1", "D2", "D3", "D4", "D5"):
            short[b, name] = sample(name, b, 64)
    if stop == "short":
        return
    winner = min(("D3", "D4", "D5"), key=lambda k: short[2, k])
    names = ("full", "D1", "D2", winner)
    medium = {name: sample(name, 2, 256) for name in names}
    best = min(names[:-1], key=medium.get)
    results.update(dynamic=winner, baseline=best)
    if medium[winner] <= 1.05 * medium[best]:
        for rep in range(3):
            for name in (best, winner) if rep % 2 == 0 else (winner, best):
                sample(name, 2, 512, rep)
    else:
        results["long_skipped"] = "256-token service over 105% of best baseline"
    for name in (best, winner):
        sample(name, 2, 64, mode="auto")
