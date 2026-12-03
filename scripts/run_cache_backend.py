"""Select native (default) or granulekv, with a dense/mix GranuleKV policy."""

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
BRANCH = "xhk/GranuleKV-sglang-cache-linker"
BAM_WRAPPER = "/usr/local/sbin/granulekv-bam-g202"


def build_command(mode, policy=None):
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
    if mode == 'granulekv' and (policy or 'mix') == 'mix':
        command[command.index('--max-total-tokens') + 1] = '40048'
        command += ['--disable-cuda-graph', '--disable-overlap-schedule',
                    '--attention-backend', 'flashinfer', '--chunked-prefill-size', '1024']
    return command


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["native", "granulekv"], nargs="?", default="native"
    )
    parser.add_argument("--policy", choices=["dense", "mix"])
    args = parser.parse_args(argv)
    if args.mode == "native" and args.policy is not None:
        parser.error("--policy requires granulekv mode")
    if args.mode == "granulekv" and args.policy is None:
        args.policy = "mix"
    return args


def main():
    args = parse_args()
    # Both native and GranuleKV use the same validated dependency repair.
    # Keep the original conda installation intact for historical reproduction.
    dependency_env = os.environ.copy()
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
    if GPU in clients:
        raise SystemExit("GPU0 is occupied; no existing process will be stopped")
    with socket.socket() as sock:
        if sock.connect_ex(("127.0.0.1", 30000)) == 0:
            raise SystemExit("Port 30000 is already occupied")
    cfg = None
    if args.mode == "granulekv":
        from sglang.srt.mem_cache.storage.granulekv.config import load_config

        cfg = load_config()  # Refuses unspecified SSD range before any mutation.
    run = (
        ROOT
        / "experiments"
        / (
            "cache_"
            + args.mode
            + "_"
            + datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
        )
    )
    run.mkdir(parents=True)
    env = dependency_env
    if args.mode == "granulekv":
        env["SGLANG_GRANULEKV_POLICY"] = args.policy
    else:
        env.pop("SGLANG_GRANULEKV_POLICY", None)
    toolkit = PYTHON.parent.parent / "lib/python3.11/site-packages/nvidia/cu13"
    env.update(
        CUDA_VISIBLE_DEVICES=GPU,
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
    command = build_command(args.mode, args.policy)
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
                gpu=GPU,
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
        GPU,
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
