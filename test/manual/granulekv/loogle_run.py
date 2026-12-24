"""Standalone TP2 experiments. Only the dedicated build may write the bank."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from loogle_data import MODEL, documents
from pipeline_observe import PIPELINES

HERE = Path(__file__).resolve().parent

if __name__ == "__mp_main__" and os.environ.get("GKV_LOOGLE_TASK") == "serve":
    from loogle_observe import install
    import prp_performance

    prp_performance.install()
    install()
    if os.getenv("GKV_SEMANTIC") == "trace":
        from semantic_trace import install as observe

        observe()
    elif os.getenv("GKV_SEMANTIC") == "http":
        from semantic_online import install as online

        online()
    if os.environ.get("GKV_PIPELINE") in PIPELINES[1:]:
        import pipeline_observe

        pipeline_observe.install(os.environ["GKV_PIPELINE"])
    if os.environ.get("GKV_TRACE") == "1":
        import pipeline_trace

        pipeline_trace.install()


def check(data, building):
    from sglang.srt.mem_cache.storage.granulekv.multigpu import corpus

    rows = corpus.load(data / "prefixes.json")
    corpus.require(
        [(r["document"], len(r["ids"])) for r in rows] == list(documents().items()),
        "unknown document cohort",
    )
    corpus.preflight(data, building)


def worker(run, task, data):
    import sglang as sgl
    from sglang.srt.mem_cache.storage.granulekv.multigpu.corpus import load, require

    building = task == "build"
    if task == "serve":
        (run / "read-mode").write_text("32 time")
        if os.getenv("GKV_SEMANTIC") == "http":
            (run / "trial.json").write_text(json.dumps(dict(name="full", check=False)))
    result = dict(status="FAIL", task=task)
    start = time.perf_counter()
    host_size=16*1024**3/1e9
    if os.getenv("GKV_LIMIT_HTTP"):
        from bounded_trial import budgets
        if task!="serve" or os.getenv("GKV_SEMANTIC")!="http" or budgets()[0]!=65536:
            raise ValueError("unexpected bounded HTTP setup")
        host_size=budgets()[1]
    engine = sgl.Engine(
        model_path=MODEL,
        dtype="bfloat16",
        tp_size=2,
        context_length=34816,
        max_total_tokens=None if building else 65536,
        max_running_requests=2,
        page_size=16,
        mem_fraction_static=0.90 if building else 0.8,
        random_seed=42,
        attention_backend="dual_chunk_flash_attn",
        cache_io_backend="granulekv",
        disable_cuda_graph=True,
        disable_overlap_schedule=False,
        enable_mixed_chunk=False,
        chunked_prefill_size=1024,
        enable_hierarchical_cache=False,
        hicache_size=host_size,
        hicache_mem_layout="layer_first",
        hicache_io_backend="kernel",
        hicache_host_memory_mode="cache",
        hicache_write_policy="write_through",
        incremental_streaming_output=False,
        stream_interval=1,
        dist_timeout=180,
        skip_server_warmup=True,
        host="127.0.0.1",
        port=int(os.environ.get("GKV_LOOGLE_PORT", "31871")),
    )
    result["startup_s"] = time.perf_counter() - start

    def control(action, label=None):
        path = run / ((label or action) + ".json")
        deadline = time.monotonic() + 180
        while True:
            try:
                engine.collective_rpc(
                    "granulekv_experiment", action=action, report_path=str(path)
                )
                return load(path)
            except AssertionError as exc:
                if "idle engine" not in str(exc) or time.monotonic() > deadline:
                    raise
                time.sleep(0.05)

    try:
        rows = load(data / "prefixes.json")
        n = sum(len(r["ids"]) // 16 for r in rows)
        if building:
            control("populate")
            for i, row in enumerate(rows):
                response = engine.generate(
                    input_ids=row["ids"],
                    sampling_params=dict(
                        temperature=0, max_new_tokens=1, ignore_eos=True
                    ),
                )
                require(len(response["output_ids"]) == 1, "failed Prefill")
                for rank in control("status", f"doc-{i}")["ranks"]:
                    require(
                        rank["catalog"]["prefixes"] == i + 1
                        and not rank["sparse_reserved_gpu_tokens"],
                        "incomplete Prefill",
                    )
                print("completed", i + 1, "of", len(rows), flush=True)
        else:
            control("corpus-import")
        before = control("cold")
        for rank in before["ranks"]:
            require(
                rank["catalog"]["prefixes"] == 12
                and rank["catalog"]["pages"] == n
                and rank["host_free"] == rank["host_size"]
                and rank["gpu_free"] == rank["gpu_size"],
                "incomplete cold reset",
            )
        start = time.perf_counter()
        for rank in control("verify")["ranks"]:
            require(rank["verified_pages"] == n, "incomplete readback")
        result["readback_s"] = time.perf_counter() - start
        if building:
            control("corpus-export")
        elif os.getenv("GKV_SEMANTIC") == "trace":
            from semantic_trace import collect

            collect(engine, control, run, data)
        elif os.getenv("GKV_SEMANTIC") == "http":
            from semantic_http import serve

            serve(engine, control, run, data)
        elif task == "serve":
            from loogle_http import serve

            serve(engine, control, run, data)
        else:
            for group in "ABC":
                control("corpus-group-" + group)
        result.update(status="PASS", pages=n)
    finally:
        engine.shutdown()
        (run / "model-result.json").write_text(json.dumps(result, indent=2))


def main():
    if sys.argv[1] in ("--worker", "check"):
        task = os.environ["GKV_LOOGLE_TASK"]
        data = Path(os.environ["GKV_LOOGLE_DATA"])
        if sys.argv[1] == "check":
            check(data, task == "build")
        else:
            worker(Path(sys.argv[2]), task, data)
        return
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("build", "verify", "serve"))
    p.add_argument("data", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--pipeline", choices=PIPELINES)
    p.add_argument("--semantic", choices=("trace", "http"), default="")
    p.add_argument("--semantic-index", type=Path)
    p.add_argument(
        "--serial-check",
        help="A frozen question id for a paired two-question diagnostic",
    )
    p.add_argument("--semantic-gpus", choices=("0,1", "2,3"))
    p.add_argument("--history", choices=("history25", "history50"), default="history25")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--cases", default="D0,D1,D2,D3,D4,D5,high-A")
    p.add_argument(
        "--offset", type=float, help="Fixed D0 eighth-token timestamp in seconds"
    )
    from semantic_warmup_matrix import environment, options

    options(p, http=True)
    args = p.parse_args()
    demand = environment(
        p, args, bool(args.workload or (args.serial_check and args.demand_replay))
    )
    if args.workload and (args.semantic != "http" or args.serial_check):
        p.error("workload requires standalone semantic HTTP")
    if args.semantic and (args.pipeline or args.task != "serve"):
        p.error("semantic experiments need standalone serve")
    if args.serial_check and args.semantic != "http":
        p.error("--serial-check requires semantic HTTP")
    if args.semantic_gpus and args.semantic != "http":
        p.error("--semantic-gpus requires semantic HTTP")
    if bool(args.semantic_index) != (args.semantic == "http"):
        p.error("--semantic-index is required only for semantic HTTP")
    if args.pipeline:
        from pipeline_cases import validate

        validate(args.task, args.cases, args.offset)
    elif args.trace or args.offset is not None:
        p.error("trace and offset require a pipeline")

    env = dict(
        os.environ,
        GKV_SEMANTIC=args.semantic,
        GKV_SERIAL_CHECK=args.serial_check or "",
        GKV_SEMANTIC_GPUS=args.semantic_gpus or "2,3",
        GKV_SEMANTIC_INDEX=str(args.semantic_index.resolve())
        if args.semantic_index
        else "",
        GKV_SEMANTIC_HISTORY=args.history,
        GKV_PIPELINE=args.pipeline or "",
        GKV_CASES=args.cases,
        GKV_OFFSET=str(args.offset or 0),
        GKV_TRACE="1" if args.trace else "0",
        GRANULEKV_TP_MODEL_GATE="1",
        GRANULEKV_TP_GATE_TOKENS="32768",
        GRANULEKV_TP_GATE_OVERLAP="1",
        GRANULEKV_TP_GATE_OUTPUT="128" if args.pipeline else "32",
        GKV_LOOGLE_TASK=args.task,
        GKV_LOOGLE_DATA=str(args.data.resolve()),
    )
    env.update(demand)
    subprocess.run(
        [
            sys.executable,
            str(HERE / "run_multigpu_daemon_gate.py"),
            "--run",
            str(args.run.resolve()),
        ],
        check=True,
        env=env,
    )
    if args.task == "build":
        from sglang.srt.mem_cache.storage.granulekv.multigpu.corpus import finish_build

        finish_build(args.run)


if __name__ == "__main__":
    main()
