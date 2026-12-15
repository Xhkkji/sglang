"""Select sglang native/strata or granulekv dense/mixsparse_strata.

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
PYTHON = Path("/home/xhk/miniconda3/envs/sglang-strata-a40/bin/python")
GPU = "GPU-c71993c2-1a63-2462-2d0c-33c8bf79108c"
BRANCH = "xhk/GranuleKV-sglang-multigpu"
BAM_WRAPPER = "/usr/local/sbin/granulekv-bam-g202"

ROUTES = {
    ('sglang', 'native'): dict(ready=True, backend='native', io_policy=None,
        scheduler='sglang', attention='full', missing=[]),
    ('sglang', 'strata'): dict(ready=False, backend='native', io_policy=None,
        scheduler='strata', attention='full', missing=[
            'native HiCache Strata adapter and calibrated balanced-batch scheduling',
            'in-flight delay-hit lifecycle and load-stall bubble filling',
            'A40 model correctness and baseline workload validation']),
    ('granulekv', 'dense'): dict(ready=True, backend='granulekv', io_policy='dense',
        scheduler='sglang', attention='full', missing=[]),
    ('granulekv', 'mixsparse_strata'): dict(ready=False, backend='granulekv', io_policy='mix',
        scheduler='strata', attention='sparse', missing=[
            'active Strata scheduling; current shadow hook only observes',
            'shared Mix runtime integration and model/lifecycle validation']),
    # Compatibility route for the previously accepted implementation. Never
    # relabel it as Strata or discard its benchmark entry points.
    ('granulekv', 'mix'): dict(ready=True, backend='granulekv', io_policy='mix',
        scheduler='sglang', attention='sparse', missing=[]),
}


def resolve_route(mode, policy=None):
    if mode == 'native':
        if policy is not None:
            raise ValueError('legacy native alias takes no --policy; use sglang --policy native/strata')
        mode, policy = 'sglang', 'native'
    elif policy is None:
        policy = 'native' if mode == 'sglang' else 'dense'
    try:
        route = ROUTES[(mode, policy)]
    except KeyError:
        raise ValueError(f'unsupported route: {mode}/{policy}') from None
    return dict(mode=mode, policy=policy, **route)


def route_environment(environment, route):
    env = environment.copy()
    # Diagnostics must not leak from a preceding experiment into a baseline.
    for key in ('GRANULEKV_STRATA_SHADOW', 'GRANULEKV_PRESSURE_GATE',
                'GRANULEKV_SHARED_ORACLE', 'SGLANG_GRANULEKV_POLICY'):
        env.pop(key, None)
    if route['io_policy'] is not None:
        env['SGLANG_GRANULEKV_POLICY'] = route['io_policy']
    return env


def build_command(mode, policy=None):
    route = resolve_route(mode, policy)
    if not route['ready']:
        raise ValueError(f"{route['mode']}/{route['policy']} is not implemented: "
                         + '; '.join(route['missing']))
    mode, policy = route['backend'], route['io_policy']
    command = [
        str(PYTHON),
        "-m",
        "sglang.launch_server",
        "--model-path",
        str(ROOT / "models/Qwen2.5-7B-Instruct"),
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
    if mode == 'granulekv' and policy == 'mix':
        command[command.index('--max-total-tokens') + 1] = '40048'
        command += ['--disable-cuda-graph', '--disable-overlap-schedule',
                    '--attention-backend', 'flashinfer', '--chunked-prefill-size', '1024']
    return command


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["sglang", "granulekv", "native"], nargs="?", default="sglang",
        help="top-level backend; native is the historical alias for sglang/native",
    )
    parser.add_argument("--policy", choices=["native", "strata", "dense", "mixsparse_strata", "mix"],
        help="sglang: native/strata; granulekv: dense/mixsparse_strata (mix retains the old path)")
    parser.add_argument('--gpu', default=GPU, help='GPU UUID; existing GPU clients are never stopped')
    parser.add_argument('--dry-run', action='store_true', help='show route/readiness and runnable command without hardware access')
    args = parser.parse_args(argv)
    try:
        route = resolve_route(args.mode, args.policy)
    except ValueError as error:
        parser.error(str(error))
    args.mode, args.policy = route['mode'], route['policy']
    if not args.gpu.startswith('GPU-') or ',' in args.gpu:
        parser.error('--gpu must be one GPU UUID')
    return args


def main():
    args = parse_args()
    route = resolve_route(args.mode, args.policy)
    if args.dry_run:
        print(json.dumps(dict(route=route, gpu=args.gpu,
            command=build_command(args.mode,args.policy) if route['ready'] else None),indent=2))
        return
    if not route['ready']:
        raise SystemExit(f"{args.mode}/{args.policy} is not implemented: "
                         + '; '.join(route['missing']))
    command = build_command(args.mode, args.policy)
    # Both native and GranuleKV use the same validated dependency repair.
    # Keep the original conda installation intact for historical reproduction.
    dependency_env = route_environment(os.environ, route)
    dependency = runpy.run_path(
        str(REPO / 'scripts/dependencies/flashinfer-4401/runtime.py')
    )['configure'](dependency_env)
    repos = (REPO, ROOT / "GranuleKV") if args.mode == "granulekv" else (REPO,)
    for repo in repos:
        branch = subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=repo, text=True
        ).strip()
        if branch != BRANCH:
            raise SystemExit(f"Refuse unexpected branch: {repo}: {branch}")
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
        from sglang.srt.mem_cache.storage.granulekv.config import load_config

        cfg = load_config()  # Refuses unspecified SSD range before any mutation.
    run = (
        ROOT
        / "experiments"
        / (
            "cache_"
            + args.mode
            + "_"
            + args.policy
            + "_"
            + datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
        )
    )
    run.mkdir(parents=True)
    env = dependency_env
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
            if driver not in ("nvme", "libnvm helper"):
                raise RuntimeError(f"Unexpected assigned SSD driver: {driver}")
            if (
                driver == "libnvm helper"
                and state["receipt"]["identity"]["serial"] != cfg["serial"]
            ):
                raise RuntimeError("Bound SSD identity receipt differs")
            if driver == "nvme":
                subprocess.run(["sudo", "-n", BAM_WRAPPER, "bind"], check=True)
            bam_bound = True
            env["PYTHONPATH"] = os.pathsep.join(
                filter(
                    None,
                    [
                        str(REPO / "python"),
                        str(ROOT / "GranuleKV/gids_module"),
                        env.get("PYTHONPATH"),
                    ],
                )
            )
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
        clean = server is None or (run / "dma-closed.json").exists()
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
