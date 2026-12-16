"""Select SGLang native or GranuleKV Dense/Mix. Serve on TP1 or reproduce TP1/TP2 experiments.

Strata routes are declared but cannot execute until scheduling is integrated.
Use --dry-run to inspect readiness without importing CUDA or touching devices.
Historical native and granulekv --policy mix commands remain available.
"""

import argparse
import json
import os
import runpy
import signal
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent
PYTHON = Path(sys.executable)
MODEL = Path(os.environ.get("GKV_MODEL_7B", ROOT / "models/Qwen2.5-7B-Instruct"))
MANUAL = REPO / "test/manual/granulekv"
DEPLOY = runpy.run_path(str(REPO / "scripts/cache_deployment.py"))
GPU = os.getenv("GKV_GPU", "GPU-c71993c2-1a63-2462-2d0c-33c8bf79108c")
BAM_WRAPPER = "/usr/local/sbin/granulekv-bam-g202"

ROUTES = {
    ("sglang", "native"): dict(
        ready=True,
        backend="native",
        io_policy=None,
        scheduler="sglang",
        attention="full",
        missing=[],
    ),
    ("sglang", "strata"): dict(
        ready=False,
        backend="native",
        io_policy=None,
        scheduler="strata",
        attention="full",
        missing=[
            "native HiCache Strata adapter and calibrated balanced-batch scheduling",
            "in-flight delay-hit lifecycle and load-stall bubble filling",
            "A40 model correctness and baseline workload validation",
        ],
    ),
    ("granulekv", "dense"): dict(
        ready=True,
        backend="granulekv",
        io_policy="dense",
        scheduler="sglang",
        attention="full",
        missing=[],
    ),
    ("granulekv", "mixsparse_strata"): dict(
        ready=False,
        backend="granulekv",
        io_policy="mix",
        scheduler="strata",
        attention="sparse",
        missing=[
            "active Strata scheduling; current shadow hook only observes",
            "shared Mix runtime integration and model/lifecycle validation",
        ],
    ),
    # Compatibility route for the previously accepted implementation. Never
    # relabel it as Strata or discard its benchmark entry points.
    ("granulekv", "mix"): dict(
        ready=True,
        backend="granulekv",
        io_policy="mix",
        scheduler="sglang",
        attention="sparse",
        missing=[],
    ),
}


def resolve_route(mode, policy=None):
    if mode == "native":
        if policy is not None:
            raise ValueError(
                "legacy native alias takes no --policy; use sglang --policy native/strata"
            )
        mode, policy = "sglang", "native"
    elif policy is None:
        policy = "native" if mode == "sglang" else "dense"
    try:
        route = ROUTES[(mode, policy)]
    except KeyError:
        raise ValueError(f"unsupported route: {mode}/{policy}") from None
    return dict(mode=mode, policy=policy, **route)


def route_environment(environment, route):
    env = environment.copy()
    # Diagnostics must not leak from a preceding experiment into a baseline.
    for key in tuple(env):
        if key.startswith(("SGLANG_GRANULEKV_", "GRANULEKV_", "GKV_")) and key not in {
            "SGLANG_GRANULEKV_CONFIG",
            "SGLANG_GRANULEKV_BRIDGE",
            "SGLANG_GRANULEKV_ROOT",
            "GKV_MODEL_7B",
            "GKV_MODEL_14B",
            "GKV_INPUTS",
            "GKV_FLASHINFER",
            "GKV_NARRATIVE_QA",
        }:
            env.pop(key)
    if route["io_policy"] is not None:
        env["SGLANG_GRANULEKV_POLICY"] = route["io_policy"]
    return env


def build_command(mode, policy=None):
    route = resolve_route(mode, policy)
    if not route["ready"]:
        raise ValueError(
            f"{route['mode']}/{route['policy']} is not implemented: "
            + "; ".join(route["missing"])
        )
    mode, policy = route["backend"], route["io_policy"]
    command = [
        str(PYTHON),
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(MODEL),
        "--dtype",
        "float16",
        "--context-length",
        "16384",
        "--max-total-tokens",
        "20000",
        "--max-running-requests",
        "2",
        "--page-size",
        "16",
        "--mem-fraction-static",
        "0.80",
        "--random-seed",
        "42",
        "--host",
        "127.0.0.1",
        "--port",
        "30000",
    ]
    if mode == "native":
        command += [
            "--enable-hierarchical-cache",
            "--hicache-size",
            "8",
            "--hicache-host-memory-mode",
            "cache",
            "--hicache-write-policy",
            "write_through",
            "--hicache-io-backend",
            "kernel",
            "--hicache-mem-layout",
            "page_first",
        ]
    elif mode == "granulekv":
        command += [
            "--cache-io-backend",
            "granulekv",
            "--enable-hierarchical-cache",
            "--hicache-size",
            "8",
            "--hicache-host-memory-mode",
            "cache",
            "--hicache-write-policy",
            "write_through",
            "--hicache-io-backend",
            "kernel",
            "--hicache-mem-layout",
            "layer_first",
        ]
    else:
        raise ValueError(mode)
    if mode == "granulekv" and policy == "mix":
        command[command.index("--max-total-tokens") + 1] = "40048"
        command += [
            "--disable-cuda-graph",
            "--disable-overlap-schedule",
            "--attention-backend",
            "flashinfer",
            "--chunked-prefill-size",
            "1024",
        ]
    return command


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "mode", choices=["sglang", "granulekv", "native"], nargs="?", default="sglang"
    )
    parser.add_argument(
        "--policy",
        choices=sorted({p for _, p in ROUTES}),
        help="sglang: native (default), strata; granulekv: dense (default), mix, mixsparse_strata",
    )
    parser.add_argument(
        "--task",
        choices=("serve", "compare", "loogle"),
        default="serve",
        help="TP1 service, fixed-input comparison or HTTP replay of READY prefixes",
    )
    parser.add_argument(
        "--tp",
        type=int,
        choices=(1, 2),
        default=1,
        help="TP2 requires Mix compare or loogle",
    )
    parser.add_argument(
        "--gpu", help="one GPU UUID for TP1; TP2 uses the reviewed g202 pair"
    )
    parser.add_argument("--run", type=Path, help="new result directory")
    parser.add_argument("--data", type=Path, help="prepared LooGLE trace directory")
    parser.add_argument(
        "--tokens", type=int, choices=(1024, 32768, 131072), help="compare input length"
    )
    parser.add_argument(
        "--output", type=int, choices=(18, 32, 64, 512), help="compare output length"
    )
    parser.add_argument(
        "--dense-streaming",
        action="store_true",
        help="compare Dense with bounded layer cache",
    )
    parser.add_argument(
        "--io-mode",
        choices=("16", "32", "64", "auto"),
        help="Mix reads, KiB (default 32)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="inspect routing without importing CUDA or opening devices",
    )
    args = parser.parse_args(argv)
    try:
        route = resolve_route(args.mode, args.policy)
    except ValueError as error:
        parser.error(str(error))
    args.mode, args.policy = route["mode"], route["policy"]
    if args.tp == 2:
        if args.gpu or args.task == "serve" or args.policy != "mix":
            parser.error("TP2 supports Mix compare/loogle on the fixed g202 pair only")
        args.gpu = ",".join(DEPLOY["TP2_GPUS"])
    else:
        args.gpu = args.gpu or GPU
        if not args.gpu.startswith("GPU-") or "," in args.gpu:
            parser.error("--gpu must be one GPU UUID")
    if args.task != "serve" and args.policy not in ("dense", "mix"):
        parser.error("experiments require granulekv --policy dense or mix")
    if args.task == "loogle" and args.policy != "mix":
        parser.error("LooGLE requires Mix")
    if args.data and args.task != "loogle":
        parser.error("--data requires loogle")
    if args.dense_streaming and (args.policy != "dense" or args.task != "compare"):
        parser.error("--dense-streaming requires dense compare")
    if args.io_mode and (
        args.policy != "mix" or (args.tp == 2 and args.task == "loogle")
    ):
        parser.error(
            "select the IO mode for Mix only; TP2 LooGLE runs its own IO matrix"
        )
    if args.task == "compare":
        args.tokens = args.tokens or (131072 if args.tp == 2 else 1024)
        args.output = args.output or 32
        if args.tp == 2 and (args.tokens != 131072 or args.output != 32):
            parser.error(
                "TP2 compare is restricted to the verified 128K input / 32 output profile"
            )
        if (
            args.tokens == 131072
            and args.policy == "dense"
            and not args.dense_streaming
        ):
            parser.error("128K exceeds resident Dense capacity; use --dense-streaming")
    elif args.tokens or args.output:
        parser.error("--tokens and --output require compare")
    if args.task == "loogle":
        suffix = (
            "gkv_tp1_migrate_20261216" if args.tp == 1 else "gkv_loogle_tp2_20261214"
        )
        args.data = (
            args.data
            or Path(
                os.getenv(
                    f"GKV_LOOGLE_TP{args.tp}_DATA",
                    ROOT / "experiments" / suffix / "data",
                )
            )
        ).resolve()
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
    args.run = (
        args.run
        or Path(os.getenv("GKV_RESULTS", ROOT / "experiments"))
        / f"cache_{args.mode}_{args.policy}_{args.task}_tp{args.tp}_{stamp}"
    ).resolve()
    return args


def invocation(args):
    """Build the exact command and the experiment-specific environment."""
    extra = {}
    if args.io_mode:
        extra["GRANULEKV_TP1_IO_MODE" if args.tp == 1 else "GRANULEKV_TP_IO_MODE"] = (
            args.io_mode
        )
    if args.task == "serve":
        return build_command(args.mode, args.policy), extra
    if args.tp == 1:
        cmd = [
            str(PYTHON),
            str(REPO / "scripts/bench_granulekv_mix.py"),
            "--overlap",
            "--gpu",
            args.gpu,
            "--run",
            str(args.run),
        ]
        if args.task == "loogle":
            cmd += ["--stage", "loogle-serve", "--data", str(args.data)]
        else:
            cmd += [
                "--stage",
                "comparison",
                "--tokens",
                str(args.tokens),
                "--output",
                str(args.output),
                "--policy",
                "dense-streaming" if args.dense_streaming else args.policy,
            ]
        if args.io_mode:
            cmd += ["--io-mode", args.io_mode]
    elif args.task == "loogle":
        cmd = [
            str(PYTHON),
            str(MANUAL / "loogle_run.py"),
            "serve",
            str(args.data),
            str(args.run),
        ]
    else:
        cmd = [
            str(PYTHON),
            str(MANUAL / "run_multigpu_model_gate.py"),
            "--run",
            str(args.run),
        ]
        extra.update(
            GRANULEKV_TP_PERFORMANCE="1",
            GRANULEKV_TP_GATE_OVERLAP="1",
            GRANULEKV_TP_GATE_TOKENS=str(args.tokens),
            GRANULEKV_TP_GATE_OUTPUT=str(args.output),
        )
    return cmd, extra


def describe(args, route):
    command, extra = invocation(args) if route["ready"] else (None, {})
    tp2 = args.tp == 2
    model = (
        os.getenv("GKV_MODEL_14B", "/data/xhk/models/Qwen2.5-14B-Instruct-1M")
        if tp2
        else MODEL
    )
    if args.task == "compare":
        slots = (
            max(65536, args.tokens + 2048)
            if tp2
            else max(40048, (args.tokens + args.output + 32) // 16 * 16)
        )
        host = (
            (16 * 1024**3 if args.tokens > 65536 else 8 * 10**9)
            if tp2
            else ((32776 if args.tokens > 65536 else 8200) * 16 - 8) * 57344
        )
    elif args.task == "loogle":
        slots, host = (65536, 16 << 30) if tp2 else (40048, 8 << 30)
    else:
        slots, host = (40048 if args.policy == "mix" else 20000), 8 * 10**9
    reads = "32 + Auto" if tp2 and args.task == "loogle" else args.io_mode or "32"
    required = [
        Path(model),
        Path(os.getenv("GKV_FLASHINFER", ROOT / "dependencies/flashinfer-0.6.18-4401"))
        / "manifest.json",
    ]
    if args.mode == "granulekv":
        required.extend(
            [
                Path(
                    os.getenv("SGLANG_GRANULEKV_CONFIG", ROOT / "granulekv-local.json")
                ),
                ROOT / "GranuleKV/gids_module/build/libgranulekv_cuda_ipc.so",
                Path(
                    os.getenv(
                        "SGLANG_GRANULEKV_BRIDGE",
                        ROOT / "dependencies/sglang-granulekv-torch-bridge",
                    )
                ),
            ]
        )
        required.extend(
            DEPLOY["required_metadata"](args.tp if args.task == "loogle" else None)
        )
    if args.data:
        required.extend(
            args.data / file
            for file in ("prefixes.json", "weights.json", "bundle.json")
        )
    if args.task == "compare":
        if args.tp == 1 and args.tokens == 131072:
            required.append(
                Path(
                    os.getenv(
                        "GKV_NARRATIVE_QA",
                        ROOT / "datasets/strata_sources/narrative_qa.jsonl",
                    )
                )
            )
        else:
            required.append(
                Path(
                    os.getenv(
                        "GKV_INPUTS",
                        ROOT / "experiments/strata_a40_20261128_071856/inputs.jsonl",
                    )
                )
            )
    return dict(
        missing_paths=[str(p) for p in required if not p.exists()],
        route=route,
        task=args.task,
        tp=args.tp,
        gpu=args.gpu,
        model=str(model),
        dtype="bfloat16" if tp2 else "float16",
        gpu_token_slots=slots,
        host_bytes=host,
        read_kib=reads if args.policy == "mix" or args.dense_streaming else None,
        dense_streaming=args.dense_streaming,
        run=str(args.run),
        command=command,
        environment=extra,
    )


def main():
    args = parse_args()
    for name in (
        "GKV_INPUTS",
        "GKV_NARRATIVE_QA",
        "GKV_MODEL_7B",
        "GKV_MODEL_14B",
        "GKV_FLASHINFER",
        "SGLANG_GRANULEKV_CONFIG",
        "SGLANG_GRANULEKV_BRIDGE",
    ):
        if name in os.environ and not Path(os.environ[name]).is_absolute():
            raise SystemExit(f"{name} requires an absolute path")
    route = resolve_route(args.mode, args.policy)
    report = describe(args, route)
    if args.dry_run:
        print(json.dumps(report, indent=2))
        return
    if not route["ready"]:
        raise SystemExit(
            f"{args.mode}/{args.policy} is not implemented: "
            + "; ".join(route["missing"])
        )
    if report["missing_paths"]:
        raise SystemExit(
            "Missing local files. See GRANULEKV_QUICKSTART.md\n"
            + "\n".join(report["missing_paths"])
        )
    command = report["command"]
    run = args.run
    if run.exists():
        raise SystemExit(f"Use a new output directory: {run}")
    env = route_environment(os.environ, route)
    env.update(report["environment"])
    env["PYTHONPATH"] = str(REPO / "python")
    repos = (REPO,)
    if args.mode == "granulekv":
        DEPLOY["check_ready"](args.tp if args.task == "loogle" else None)
        gkv = ROOT / "GranuleKV"
        repos += (gkv,)
        env.update(
            SGLANG_GRANULEKV_ROOT=str(gkv),
            SGLANG_GRANULEKV_CONFIG=env.get(
                "SGLANG_GRANULEKV_CONFIG", str(ROOT / "granulekv-local.json")
            ),
            LD_LIBRARY_PATH=str(gkv / "bam/build/lib")
            + os.pathsep
            + env.get("LD_LIBRARY_PATH", ""),
        )
        env["PYTHONPATH"] += os.pathsep + str(gkv / "gids_module")
    print(f"Output directory: {run}", flush=True)
    if args.task != "serve":
        # Existing experiment runners own MPS, DMA and the entire engine lifecycle.
        os.chdir(REPO)
        os.execve(command[0], command, env)
    if args.mode == "granulekv":
        DEPLOY["check_checkout"]()
    dependency = runpy.run_path(
        str(REPO / "scripts/dependencies/flashinfer-4401/runtime.py")
    )["configure"](env)
    clients = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        text=True,
    )
    if args.gpu in clients:
        raise SystemExit(f"{args.gpu} is occupied; no existing process will be stopped")
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 30000)) == 0:
            raise SystemExit("Port 30000 is already occupied")
    cfg = None
    if args.mode == "granulekv":
        if os.environ.get("SGLANG_GRANULEKV_TP_DEPLOYMENT"):
            raise SystemExit("TP1 cannot use a TP deployment")
        cfg = runpy.run_path(
            str(REPO / "python/sglang/srt/mem_cache/storage/granulekv/config.py")
        )["load_config"]()
    run.mkdir(parents=True, exist_ok=False)
    toolkit = PYTHON.parent.parent / "lib/python3.11/site-packages/nvidia/cu13"
    env.update(
        CUDA_VISIBLE_DEVICES=args.gpu,
        CUDA_HOME=str(toolkit),
        CC="/usr/bin/gcc-13",
        CXX="/usr/bin/g++-13",
        NVCC_CCBIN="/usr/bin/g++-13",
        SGLANG_BUILD_RUST_EXTS="none",
        SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND="python",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PATH=str(PYTHON.parent)
        + ":"
        + str(toolkit / "bin")
        + ":"
        + env.get("PATH", ""),
    )
    (run / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    for repo in repos:
        (run / (repo.name + ".patch")).write_bytes(
            subprocess.check_output(["git", "diff", "--binary"], cwd=repo)
        )
        (run / (repo.name + ".head")).write_bytes(
            subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo)
        )
    (run / "deployment.json").write_text(
        json.dumps(
            dict(
                mode=args.mode,
                policy=args.policy,
                gpu=args.gpu,
                route=route,
                python=str(PYTHON),
                storage=cfg,
                flashinfer=dependency,
            ),
            indent=2,
        )
        + "\n"
    )
    code = 1
    server = None
    mps_here = bam_bound = False
    helper = (
        ROOT / "GranuleKV/.agents/skills/granulekv-bam-bringup/scripts/mps_control.py"
    )
    mps_args = [
        "--pipe",
        str(run / "mps-pipe"),
        "--log",
        str(run / "mps-log"),
        "--gpu-uuid",
        args.gpu,
    ]

    def stop(_sig, _frame):
        if server is not None and server.poll() is None:
            server.send_signal(signal.SIGTERM)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        if args.mode == "granulekv":
            state = json.loads(
                subprocess.check_output(
                    ["sudo", "-n", BAM_WRAPPER, "status"], text=True
                )
            )
            driver = state["drivers"][cfg["bdf"]]
            if (
                driver != "libnvm helper"
                or any(
                    value != "nvme"
                    for bdf, value in state["drivers"].items()
                    if bdf != cfg["bdf"]
                )
                or state["allowed_bdf"] != cfg["bdf"]
                or state["receipt"]["identity"]["serial"] != cfg["serial"]
            ):
                raise SystemExit("SSD49 not ready. No driver changes performed.")
            bam_bound = True
            env["VLLM_GRANULEKV_SERVICE_LIFETIME"] = "io_active"
            env["SGLANG_GRANULEKV_CLOSED_RECEIPT"] = str(run / "dma-closed.json")
            subprocess.run([str(PYTHON), str(helper), "start", *mps_args], check=True)
            mps_here = True
            env.update(
                CUDA_MPS_PIPE_DIRECTORY=str(run / "mps-pipe"),
                CUDA_MPS_LOG_DIRECTORY=str(run / "mps-log"),
            )
        print(f"mode={args.mode} logs={run}", flush=True)
        with (run / "server.log").open("x") as log:
            server = subprocess.Popen(
                command,
                cwd=REPO,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            code = server.wait()
        (run / "exit.json").write_text(json.dumps(dict(exit_code=code)) + "\n")
    finally:
        # Never kill a possibly DMA-active worker. Cleanup only after it exits.
        exited = server is None or server.poll() is not None
        receipt = run / "dma-closed.json"
        clean = server is None or (
            receipt.is_file()
            and json.loads(receipt.read_text()).get("dma_closed") is True
        )
        if exited and mps_here and clean:
            subprocess.run([str(PYTHON), str(helper), "stop", *mps_args], check=True)
        if args.mode == "granulekv" and not clean:
            print(
                f"No DMA-close receipt: retained SSD driver and MPS. Inspect {run} before cleanup.",
                file=sys.stderr,
            )
            code = code or 1
        # User policy: keep the assigned SSD on BaM between runs. Only an
        # explicitly requested restore (or a workload requiring nvme) switches it.
        if bam_bound and clean:
            print(
                "Assigned SSD remains bound to BaM; no automatic driver restore.",
                flush=True,
            )
    raise SystemExit(code)


if __name__ == "__main__":
    main()
