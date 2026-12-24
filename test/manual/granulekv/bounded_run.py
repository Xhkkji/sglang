"""Explicit experimental gates only. Launch one reviewed owner at a time."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIRS = ("6/16", "6/8", "6/4", "4/4", "4/2")
ROUTES = ("full", "ssd", "LRU", "D1", "D2", "D3", "D4", "J", "R")


def launch():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("build", "restore", "http"))
    p.add_argument("index", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument(
        "calibration", type=Path, help="directory containing cost.json and replay/"
    )
    p.add_argument("--pair", choices=("0,1", "2,3"), default="0,1")
    p.add_argument("--budget", choices=PAIRS, default="6/4")
    p.add_argument("--snapshot", type=Path)
    p.add_argument(
        "--routes",
        nargs="+",
        choices=ROUTES,
        default=["ssd", "D2", "D4", "LRU", "J", "R"],
    )
    p.add_argument("--base", choices=("D3", "D4"), default="D4")
    p.add_argument("--batch", type=int, nargs="+", choices=(1, 2), default=[1, 2])
    p.add_argument(
        "--outputs", type=int, nargs="+", choices=(4, 64, 256, 512), default=[4]
    )
    p.add_argument("--mode", choices=("32", "auto"), default="32")
    p.add_argument("--data", type=Path)
    p.add_argument("--fixed", type=Path, help="HTTP-only list of fixed-shape checks")
    p.add_argument(
        "--traces",
        nargs="+",
        choices=("mixed", "hot", "return", "all"),
        default=["mixed"],
    )
    a = p.parse_args()
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("GKV_LIMIT_", "GKV_SNAPSHOT", "GKV_BOUNDED_"))
    }
    if a.run.exists() or not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        p.error("new output directory and active Python assertions required")
    if a.fixed and a.task != "http":
        p.error("--fixed is only for HTTP diagnostics")
    if bool(a.snapshot) != (a.task == "restore") or bool(a.data) != (a.task == "http"):
        p.error("use --snapshot only for restore, --data only for http")
    if "full" in a.routes and (
        a.task != "restore" or a.routes != ["full"] or a.budget != "6/16"
    ):
        p.error("original full placement requires a dedicated 6/16 restore")
    if a.task != "build":
        gpu, cpu = a.budget.split("/")
        env.update(GKV_LIMIT_GPU=gpu, GKV_LIMIT_CPU=cpu, GKV_LIMIT_DYNAMIC=a.base)
    if a.task == "http":
        if a.budget not in ("6/8", "6/4") or a.mode != "32":
            p.error("HTTP needs 6/8 or 6/4 and fixed 32 KiB IO")
        if a.fixed:
            env.update(GKV_LIMIT_FIXED=str(a.fixed.resolve(strict=True)))
        env.update(GKV_LIMIT_HTTP=json.dumps([a.routes, a.traces]))
        args = [
            HERE / "loogle_run.py",
            "serve",
            a.data,
            a.run,
            "--semantic",
            "http",
            "--semantic-index",
            a.index,
            "--workload",
            "standard",
            "--dynamic",
            a.base,
        ]
    else:
        if a.task == "build":
            env["GKV_BOUNDED_BUILD"] = "1"
        else:
            rows = [
                [r, b, n, a.mode] for n in a.outputs for b in a.batch for r in a.routes
            ]
            if len(set(map(tuple, rows))) != len(rows):
                p.error("duplicated sample")
            env.update(
                GKV_SNAPSHOT=str(a.snapshot.resolve()),
                GKV_LIMIT_SAMPLES=json.dumps(rows),
            )
        args = [HERE / "semantic_pressure.py", a.index, a.run, "--arm", "demand"]
    subprocess.run(
        [
            sys.executable,
            *args,
            "--semantic-gpus",
            a.pair,
            "--demand-cost",
            a.calibration / "cost.json",
            "--demand-replay",
            a.calibration / "replay",
        ],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    launch()
