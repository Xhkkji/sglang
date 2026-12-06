"""Plan or run matched LooGLE seeds/rates through the validated single-run entry.

No baseline is inferred from a requested rate: provide a completed native pilot
directory. The default only prints commands and estimated trace arrival spans.
Execution is serial on one explicitly selected idle GPU, stopping on failure.
"""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

ROUTES = (
    ("native", "none"),
    ("native", "memcpy-hicache"),
    ("strata", "io-only"),
    ("strata", "balanced-only"),
    ("strata", "no-bubble"),
    ("strata", "none"),
)


def matrix(args):
    if (
        not args.seeds
        or len(set(args.seeds)) != len(args.seeds)
        or not args.rate_factors
        or len(set(args.rate_factors)) != len(args.rate_factors)
        or any(not math.isfinite(f) or f <= 0 for f in args.rate_factors)
    ):
        raise ValueError("choose distinct seeds and positive finite rate factors")
    manifest = json.loads((args.pilot / "manifest.json").read_text())
    summary = json.loads((args.pilot / "summary.json").read_text())
    if (
        manifest["status"] != "completed"
        or manifest["route"] != "native"
        or manifest["ablation"] != "none"
        or summary["errors"]
        or summary["completed"] != manifest["expected_requests"]
    ):
        raise ValueError("need a fully completed original-native pilot")
    rate = summary["request_throughput"]
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError("pilot has no positive achieved completion rate")
    # Inherit the actual accepted pilot's common budgets, not a second default.
    source = manifest["server"]
    model = source[source.index("--model-path") + 1]
    gpu_tokens = source[source.index("--max-total-tokens") + 1]
    execution = manifest.get("definition", {}).get("execution_profile")
    if execution is None:
        # Historical pilots had no profile; inherit their actual switches.
        execution = (
            "eager"
            if "--disable-decode-cuda-graph" in source
            else "decode-graph"
            if "--disable-prefill-cuda-graph" in source
            else "graphs"
            if "--disable-overlap-schedule" in source
            else "overlap"
        )
    routes = {
        "all": ROUTES,
        "paper": (("native", "none"), ("native", "memcpy-hicache"), ("strata", "none")),
        "paper-io": (
            ("native", "none"),
            ("native", "memcpy-hicache"),
            ("strata", "io-only"),
            ("strata", "none"),
        ),
        "scheduling": (("strata", "io-only"), ("strata", "none")),
    }[args.comparison]
    rows = []
    for seed in args.seeds:
        trace_path = args.trace_dir / f"trace-{seed}.json"
        trace = json.loads(trace_path.read_text())
        requests = (
            trace["requests"]
            if args.num_prompts == -1
            else trace["requests"][: args.num_prompts]
        )
        if not requests or (
            args.num_prompts != -1 and len(requests) != args.num_prompts
        ):
            raise ValueError("invalid matrix request count")
        for factor in args.rate_factors:
            for route, ablation in routes:
                name = f"{route}-{ablation}-seed{seed}-rate{factor}"
                command = [
                    sys.executable,
                    str(Path(__file__).with_name("run_experiment.py")),
                    "--route",
                    route,
                    "--ablation",
                    ablation,
                    "--model",
                    model,
                    "--trace",
                    str(trace_path),
                    "--gpu",
                    args.gpu,
                    "--port",
                    str(args.port),
                    "--gpu-tokens",
                    gpu_tokens,
                    "--host-gb",
                    str(args.host_gb),
                    "--load-compute-ratio",
                    str(args.load_compute_ratio),
                    "--execution",
                    execution,
                    "--max-concurrency",
                    manifest["client"][
                        manifest["client"].index("--max-concurrency") + 1
                    ],
                    "--num-prompts",
                    str(args.num_prompts),
                    "--rate",
                    str(rate * factor),
                    "--output",
                    str(args.output / name),
                ]
                rows.append(
                    dict(
                        name=name,
                        command=command,
                        rate_factor=factor,
                        minimum_arrival_span_s=requests[-1]["timestamp_ms"]
                        / 1000
                        * trace["request_rate"]
                        / (rate * factor),
                    )
                )
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, required=True)
    p.add_argument("--trace-dir", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpu", required=True)
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--num-prompts", type=int, default=-1)
    p.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    p.add_argument(
        "--rate-factors", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1, 1.25]
    )
    p.add_argument(
        "--comparison",
        choices=("all", "paper", "paper-io", "scheduling"),
        default="all",
        help="paper: GPU-only/memcpy/Strata; paper-io adds the IO-only control; scheduling isolates added scheduling with kernel IO held fixed",
    )
    p.add_argument("--host-gb", type=int, default=128)
    p.add_argument("--load-compute-ratio", type=float, default=87)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    if args.num_prompts != -1 and args.num_prompts <= 0:
        p.error("num-prompts must be positive or -1")
    rows = matrix(args)
    plan = dict(
        comparison=args.comparison,
        runs=rows,
        total_arrival_span_hours=sum(r["minimum_arrival_span_s"] for r in rows) / 3600,
        scope=(
            "full filtered cohort"
            if args.num_prompts == -1
            else f"first {args.num_prompts} requests per shuffled trace"
        ),
    )
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "matrix.json").write_text(json.dumps(plan, indent=2))
    for row in rows:
        print(row["name"], flush=True)
        # Each single run owns its server, checks GPU idleness and preserves all
        # evidence. No retries, forced process cleanup or skipped failed points.
        subprocess.run(row["command"] + ["--execute"], check=True)


if __name__ == "__main__":
    main()
