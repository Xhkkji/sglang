"""Matched native/Strata LooGLE runs on one idle GPU; no diagnostic patches.

The default prints commands. --execute creates a new evidence directory, owns
one server, replays the frozen trace, and drains that server and its CUDA workers.
Run with the same Python environment used to install this SGLang checkout.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import urlopen


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--route", choices=("native", "strata"), required=True)
    p.add_argument(
        "--ablation",
        choices=(
            "none",
            "memcpy-hicache",
            "kernel-hicache",
            "io-only",
            "balanced-only",
            "no-bubble",
        ),
        default="none",
        help="Experiment controls, not additional product routes",
    )
    p.add_argument("--model", required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--gpu", required=True, help="An idle GPU UUID, never an index")
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--num-prompts", type=int, default=64)
    p.add_argument(
        "--rate", type=float, default=1, help="Requested Poisson rate in req/s"
    )
    p.add_argument("--max-concurrency", type=int, default=128)
    p.add_argument("--gpu-tokens", type=int, default=65536)
    p.add_argument(
        "--host-gb",
        type=int,
        default=128,
        help="Integer decimal GB, as required by HiCache",
    )
    p.add_argument("--load-compute-ratio", type=float, default=87)
    p.add_argument(
        "--execution",
        choices=("eager", "decode-graph", "graphs", "overlap"),
        default="overlap",
        help="Shared execution profile for every route; eager reproduces earlier runs",
    )
    p.add_argument("--startup-timeout", type=float, default=600)
    p.add_argument("--benchmark-timeout", type=float, default=14400)
    p.add_argument("--execute", action="store_true")
    return p


def route_definition(args):
    """Paper-role labels, independent of where modern upstream hosts the code.

    native/kernel-hicache is a historical CLI alias for the IO-only control;
    its results must never be labeled as the paper's unmodified SGLang baseline.
    All configurations use our frozen modern engine, not the authors' v0.4.5.
    """
    allowed = (
        {"none", "memcpy-hicache", "kernel-hicache"}
        if args.route == "native"
        else {"none", "io-only", "balanced-only", "no-bubble"}
    )
    if args.ablation not in allowed:
        raise ValueError("ablation does not belong to the selected route")
    definitions = {
        ("native", "none"): (
            "sglang-gpu-only",
            "SGLang GPU-only",
            "paper_baseline",
            False,
            "none",
            "none",
            1,
            False,
        ),
        ("native", "memcpy-hicache"): (
            "sglang-hicache-memcpy",
            "SGLang-HiCache (memcpy)",
            "paper_baseline",
            True,
            "direct",
            "layer_first",
            32,
            False,
        ),
        ("strata", "io-only"): (
            "strata-io",
            "Strata-IO (modern upstream kernel HiCache)",
            "io_ablation",
            True,
            "kernel",
            "page_first",
            1,
            False,
        ),
        ("strata", "balanced-only"): (
            "strata-balanced",
            "Strata-IO + balanced batching",
            "scheduling_ablation",
            True,
            "kernel",
            "page_first",
            1,
            True,
        ),
        ("strata", "no-bubble"): (
            "strata-no-bubble",
            "Strata without Bubble",
            "scheduling_ablation",
            True,
            "kernel",
            "page_first",
            1,
            True,
        ),
        ("strata", "none"): (
            "strata-full",
            "Strata (IO + scheduling)",
            "full_system",
            True,
            "kernel",
            "page_first",
            1,
            True,
        ),
    }
    key = (args.route, args.ablation)
    if key == ("native", "kernel-hicache"):
        key = ("strata", "io-only")
    identity, label, role, hicache, io, layout, page, balanced = definitions[key]
    return dict(
        id=identity,
        label=label,
        role=role,
        hierarchical_cache=hicache,
        io_backend=io,
        host_layout=layout,
        page_size=page,
        schedule_policy="strata-balanced" if balanced else "fcfs",
        delay_hit=balanced and args.ablation != "balanced-only",
        bubble=balanced and args.ablation == "none",
        write_policy="write_through" if hicache else "none",
        historical_engine_reproduction=False,
        execution_profile=args.execution,
    )


def validate_server_route(info, definition):
    execution = definition.get("execution_profile", "eager")
    expected = dict(
        # Shared execution settings, NOT switches mandated by the paper.
        # Old saved definitions predate execution profiles and used eager.
        disable_radix_cache=False,
        disable_overlap_schedule=execution != "overlap",
        disable_decode_cuda_graph=execution == "eager",
        disable_prefill_cuda_graph=execution in ("eager", "decode-graph"),
        enable_mixed_chunk=False,
        speculative_algorithm=None,
        hicache_storage_backend=None,
        enable_lmcache=False,
        enable_hisparse=False,
        enable_two_batch_overlap=False,
        enable_single_batch_overlap=False,
        enable_hierarchical_cache=definition["hierarchical_cache"],
        page_size=definition["page_size"],
        schedule_policy=definition["schedule_policy"],
        enable_strata_bubble_filling=definition["bubble"],
        strata_delay_hit_threshold=100 if definition["delay_hit"] else None,
    )
    if definition["schedule_policy"] == "fcfs":
        expected["strata_load_compute_ratio"] = None
    if definition["hierarchical_cache"]:
        expected.update(
            hicache_io_backend=definition["io_backend"],
            hicache_mem_layout=definition["host_layout"],
            hicache_write_policy=definition["write_policy"],
        )
    mismatches = {
        k: (v, info.get(k))
        for k, v in expected.items()
        if k not in info or info[k] != v
    }
    if mismatches:
        raise RuntimeError(f"server does not implement the labeled route: {mismatches}")
    if execution != "eager":
        graph = info.get("cuda_graph_config", {})
        expected_graph = dict(
            decode="full",
            prefill="disabled" if execution == "decode-graph" else "breakable",
        )
        if any(graph.get(k, {}).get("backend") != v for k, v in expected_graph.items()):
            raise RuntimeError(
                "server graph backends do not implement the labeled route"
            )


def commands(args, trace_rate):
    definition = route_definition(args)
    if not args.gpu.startswith("GPU-"):
        raise ValueError("select an idle device by GPU UUID")
    for value in (args.rate, trace_rate, args.host_gb, args.load_compute_ratio):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("rates, host budget and calibrated ratio must be positive")
    if args.num_prompts != -1 and args.num_prompts <= 0:
        raise ValueError("num-prompts must be positive or -1")
    if args.gpu_tokens < 32768 or args.max_concurrency < 1:
        raise ValueError(
            "full-document recipe requires >=32768 GPU tokens and concurrency >=1"
        )
    server = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        args.model,
        "--dtype",
        "float16",
        "--context-length",
        "32768",
        "--tp-size",
        "1",
        "--max-total-tokens",
        str(args.gpu_tokens),
        "--max-running-requests",
        "16",
        "--chunked-prefill-size",
        "1024",
        "--attention-backend",
        "flashinfer",
        "--page-size",
        str(definition["page_size"]),
        "--schedule-policy",
        definition["schedule_policy"],
        "--mem-fraction-static",
        "0.80",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--random-seed",
        "42",
        "--enable-cache-report",
    ]
    if args.execution == "eager":
        server += ["--disable-decode-cuda-graph"]
    else:
        server += ["--cuda-graph-backend-decode", "full"]
    if args.execution in ("eager", "decode-graph"):
        server += ["--disable-prefill-cuda-graph"]
    else:
        server += ["--cuda-graph-backend-prefill", "breakable"]
    if args.execution != "overlap":
        server += ["--disable-overlap-schedule"]
    if definition["hierarchical_cache"]:
        server += [
            "--enable-hierarchical-cache",
            "--hicache-size",
            str(args.host_gb),
            "--hicache-mem-layout",
            definition["host_layout"],
            "--hicache-io-backend",
            definition["io_backend"],
            "--hicache-write-policy",
            "write_through",
        ]
    if definition["schedule_policy"] == "strata-balanced":
        server += [
            "--strata-load-compute-ratio",
            str(args.load_compute_ratio),
        ]
        if definition["delay_hit"]:
            server += ["--strata-delay-hit-threshold", "100"]
        if definition["bubble"]:
            server += ["--enable-strata-bubble-filling"]
    client = [
        sys.executable,
        "-m",
        "sglang.benchmark.serving",
        "--backend",
        "sglang",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--model",
        args.model,
        "--dataset-name",
        "frozen-prefix",
        "--dataset-path",
        str(args.trace.resolve()),
        "--num-prompts",
        str(args.num_prompts),
        "--use-trace-timestamps",
        "--mooncake-slowdown-factor",
        str(trace_rate / args.rate),
        "--max-concurrency",
        str(args.max_concurrency),
        "--warmup-requests",
        "1",
        "--flush-cache",
        "--cache-report",
        "--output-details",
        "--output-file",
        str(args.output.resolve() / "requests.jsonl"),
    ]
    return server, client


def check_idle_gpu(uuid):
    devices = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=uuid,name,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    rows = [r for r in devices.splitlines() if r.split(",")[0].strip() == uuid]
    if len(rows) != 1:
        raise RuntimeError("GPU UUID not found")
    processes = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
            "--format=csv,noheader",
        ],
        text=True,
    )
    if any(r.split(",")[0].strip() == uuid for r in processes.splitlines()):
        raise RuntimeError("selected GPU has a compute process; leave it untouched")
    if float(rows[0].split(",")[2]) > 64:
        raise RuntimeError(
            "selected GPU has unexplained memory use; leave it untouched"
        )
    return rows[0]


def summarize(result):
    import statistics

    def latency(values):
        values = sorted(x for x in values if x is not None)
        return (
            {
                "mean_s": statistics.mean(values),
                "p99_s": values[max(0, math.ceil(0.99 * len(values)) - 1)],
            }
            if values
            else None
        )

    return {
        "completed": result["completed"],
        "duration_s": result["duration"],
        "request_throughput": result["request_throughput"],
        "output_throughput": result["output_throughput"],
        "http_ttft": latency(result["ttfts"]),
        "ttft_with_client_queue": latency(result["ttfts_with_client_queue"]),
        "client_queue_wait": latency(result["client_queue_waits"]),
        "host_hit_tokens": sum(
            (x or {}).get("host", 0) for x in result.get("cached_tokens_details", [])
        ),
        "errors": [error for error in result["errors"] if error],
    }


def wait_owned_gpu_release(owned_pids, timeout=60):
    """HTTP parent exit can precede CUDA child teardown; wait, never kill."""
    deadline = time.monotonic() + timeout
    while True:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
            text=True,
        )
        active = {
            int(line.strip()) for line in output.splitlines() if line.strip().isdigit()
        }
        if not active.intersection(owned_pids):
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(1)


def check_available_port(port):
    # Match the HTTP server's reuse of closed TIME_WAIT sockets while still
    # refusing an actual listener. SO_REUSEPORT is deliberately not enabled.
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))


def execute(args, server_cmd, client_cmd, manifest):
    gpu = check_idle_gpu(args.gpu)
    check_available_port(args.port)
    args.output.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=args.gpu, SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND="python"
    )
    # Test delays and forced load serialization invalidate measured overlap.
    forbidden = [k for k in env if k.startswith("SGLANG_TEST_")]
    if forbidden:
        raise RuntimeError(f"remove diagnostic environment variables: {forbidden}")
    root = Path(__file__).resolve().parents[3]
    manifest.update(
        gpu=gpu,
        runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        git_head=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        git_status=subprocess.check_output(
            ["git", "status", "--short"], cwd=root, text=True
        ),
        environment={
            k: v
            for k, v in env.items()
            if k.startswith("SGLANG_") or k in ("CC", "CXX", "CUDA_HOME")
        },
    )
    manifest_path = args.output / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    process = None
    try:
        with (args.output / "server.log").open("w") as log:
            process = subprocess.Popen(
                server_cmd,
                env=env,
                cwd=root,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        manifest["server_pid"] = process.pid
        manifest_path.write_text(json.dumps(manifest, indent=2))
        deadline = time.monotonic() + args.startup_timeout
        while True:
            if process.poll() is not None:
                raise RuntimeError("owned server exited; inspect server.log")
            try:
                # server_info can respond before startup warmup has drained.
                with urlopen(f"http://127.0.0.1:{args.port}/ready", timeout=2):
                    pass
                with urlopen(
                    f"http://127.0.0.1:{args.port}/server_info", timeout=2
                ) as response:
                    info = json.load(response)
                (args.output / "server-info.json").write_text(
                    json.dumps(info, indent=2)
                )
                validate_server_route(info, route_definition(args))
                manifest["route_verified"] = True
                break
            except (OSError, ValueError):
                if time.monotonic() >= deadline:
                    raise TimeoutError("server startup timed out")
                time.sleep(1)
        with (args.output / "client.log").open("w") as log:
            subprocess.run(
                client_cmd,
                env={**env, "CUDA_VISIBLE_DEVICES": ""},
                cwd=root,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=args.benchmark_timeout,
            )
        rows = (args.output / "requests.jsonl").read_text().splitlines()
        if len(rows) != 1:
            raise RuntimeError("expected exactly one benchmark result")
        summary = summarize(json.loads(rows[0]))
        (args.output / "summary.json").write_text(json.dumps(summary, indent=2))
        if summary["errors"] or summary["completed"] != manifest["expected_requests"]:
            raise RuntimeError("incomplete replay; do not treat this point as accepted")
        manifest["status"] = "completed"
        print(json.dumps(summary, indent=2), flush=True)
    except BaseException as error:
        manifest.update(status="failed", error=repr(error))
        raise
    finally:
        if process is not None and process.poll() is None:
            import psutil

            try:
                owned_pids = {process.pid} | {
                    p.pid for p in psutil.Process(process.pid).children(recursive=True)
                }
            except psutil.NoSuchProcess:
                owned_pids = {process.pid}
            try:
                # Let the HTTP supervisor drain and retire its own workers.
                # Signalling workers simultaneously looks like a child crash
                # to that supervisor and triggers its crash-diagnostic path.
                process.terminate()
            except ProcessLookupError:
                pass  # The owned parent may exit between poll and signal.
            try:
                process.wait(timeout=60)
                manifest["server_exit_code"] = process.returncode
                manifest["server_shutdown"] = (
                    "terminated"
                    if wait_owned_gpu_release(owned_pids)
                    else "pending owned CUDA children; inspect before reusing GPU"
                )
            except subprocess.TimeoutExpired:
                manifest["server_shutdown"] = (
                    "pending; inspect owned process before reusing GPU"
                )
        manifest_path.write_text(json.dumps(manifest, indent=2))


def main():
    args = parser().parse_args()
    trace = json.loads(args.trace.read_text())
    server, client = commands(args, trace["request_rate"])
    count = len(trace["requests"])
    if args.num_prompts > count:
        raise ValueError("requested more rows than the frozen trace")
    manifest = dict(
        definition=route_definition(args),
        route=args.route,
        ablation=args.ablation,
        server=server,
        client=client,
        trace_sha256=hashlib.sha256(args.trace.read_bytes()).hexdigest(),
        expected_requests=count if args.num_prompts == -1 else args.num_prompts,
        requested_rate=args.rate,
        nominal_host_budget_bytes=(
            0
            if args.route == "native" and args.ablation == "none"
            else int(args.host_gb * 1e9)
        ),
        timing="unpatched HTTP; client queue reported separately",
        status="planned",
    )
    if args.execute:
        execute(args, server, client, manifest)
    else:
        print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
