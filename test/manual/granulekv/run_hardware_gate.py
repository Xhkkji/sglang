"""Stage 2: bounded CPU writes, mixed CPU/GPU reads and 8GB host registration.

Run in xhk's conda environment after sourcing the existing A40 env.sh.
Requires SGLANG_GRANULEKV_CONFIG pointing to the reviewed 49/2GiB config.
Never switches drivers or uses an occupied GPU. Results go in a fresh directory.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
GPU = "GPU-c71993c2-1a63-2462-2d0c-33c8bf79108c"


def worker(run, cfg):
    import torch
    from granulekv.io import GranuleKVIO
    from sglang.srt.mem_cache.storage.granulekv.config import verify_bound_device
    from sglang.srt.mem_cache.storage.granulekv.ownership import claim_device

    verify_bound_device(cfg)
    result = dict(status="FAIL", config=cfg, rounds=[], host_registration_bytes=0)
    io = None
    claim = claim_device()
    try:
        if Path("/sys/module/libnvm/refcnt").read_text().strip() != "0":
            raise RuntimeError(
                "BaM has active references; refuse controller initialization"
            )

        # 64KiB aligned views retain their original tensor allocation owners.
        def buffer(size, device):
            raw = torch.empty(
                size + 65536,
                dtype=torch.uint8,
                device=device,
                pin_memory=device == "cpu",
            )
            offset = (-raw.data_ptr()) % 65536
            return raw, raw[offset : offset + size]

        size = 65536
        cpu_owner, cpu = buffer(4 * size, "cpu")
        gpu_owner, gpu = buffer(size, "cuda")
        io = GranuleKVIO(
            ssd_list=(0,),
            queue_depth=64,
            num_queues=2,
            request_capacity=16,
            region_capacity=2,
        )
        io.set_allowed_range(cfg["ssd_offset"], cfg["ssd_bytes"])
        host_id = io.register_host_region(cpu.data_ptr(), cpu.numel())
        gpu_id = io.register_cuda_region(gpu.data_ptr(), gpu.numel())
        base = cfg["ssd_offset"]

        def transfer(ops, addresses, regions, offsets, lengths):
            handle = io.submit(
                operations=ops,
                ssd_byte_offsets=addresses,
                region_ids=regions,
                region_offsets=offsets,
                lengths=lengths,
            )
            deadline = time.monotonic() + 30
            while handle not in io.progress():
                if time.monotonic() > deadline:
                    raise TimeoutError("Hardware gate I/O exceeded 30 seconds")
                time.sleep(0.0005)
            counts = io.completed_regions(handle)
            assert sum(counts) == len(ops)
            io.finish(handle)
            io.stop_service()  # allow ordinary tensor synchronization between rounds
            assert io.available_slots == io.request_capacity

        # Both invalid descriptors are rejected by the existing native bounds
        # checks before submission. These are READ requests, never writes.
        for address in (base - 4096, base + cfg["ssd_bytes"]):
            try:
                io.submit(
                    operations=[0],
                    ssd_byte_offsets=[address],
                    region_ids=[host_id],
                    region_offsets=[0],
                    lengths=[4096],
                )
            except (RuntimeError, ValueError):
                pass
            else:
                raise AssertionError("Out-of-range request was accepted")
        # Preserve and re-read an adjacent page INSIDE the assigned range.
        transfer([0], [base + 2 * size], [host_id], [3 * size], [4096])
        guard = cpu[3 * size : 3 * size + 4096].clone()
        for pattern in (0x39, 0xC6):
            cpu[:size].fill_(pattern)
            cpu[size : 2 * size].fill_(pattern ^ 0xFF)
            transfer(
                [1, 1], [base, base + size], [host_id, host_id], [0, size], [size, size]
            )
            cpu[2 * size : 3 * size].zero_()
            gpu.zero_()
            torch.cuda.synchronize()
            transfer(
                [0, 0],
                [base, base + size],
                [gpu_id, host_id],
                [0, 2 * size],
                [size, size],
            )
            assert torch.equal(gpu.cpu(), cpu[:size])
            assert torch.equal(cpu[2 * size : 3 * size], cpu[size : 2 * size])
            transfer([0], [base + 2 * size], [host_id], [3 * size], [4096])
            assert torch.equal(guard, cpu[3 * size : 3 * size + 4096])
            result["rounds"].append(
                dict(pattern=pattern, write_bytes=2 * size, mixed_read_equal=True)
            )
        io.drain()
        result["runtime_stats"] = io.runtime_stats
        io.close()
        io = None
        del cpu, gpu, cpu_owner, gpu_owner
        # Same size as the current page16 Qwen HiCache allocation. Registration
        # is a separate gate, not inferred from successful tiny transfers.
        host_owner, host = buffer(8000634880, "cpu")
        io = GranuleKVIO(
            ssd_list=(0,),
            queue_depth=64,
            num_queues=2,
            request_capacity=16,
            region_capacity=1,
        )
        io.set_allowed_range(base, cfg["ssd_bytes"])
        io.register_host_region(host.data_ptr(), host.numel())
        io.close()
        io = None
        result["host_registration_bytes"] = host.numel()
        del host, host_owner
        result["status"] = "PASS"
    except BaseException as exc:
        result["error"] = repr(exc)
        raise
    finally:
        try:
            if io is not None:
                io.close()
            (run / "dma-closed.json").write_text('{"dma_closed": true}\n')
            claim.close()
        finally:
            (run / "result.json").write_text(json.dumps(result, indent=2) + "\n")


def main():
    raise SystemExit("Retired: the former 2 GiB area contains the protected 256K prefix. Use the unified compare task.")


def _historical_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    from sglang.srt.mem_cache.storage.granulekv.config import load_config

    cfg = load_config()
    if (cfg["ssd_offset"], cfg["ssd_bytes"]) != (4096, 2147483648):
        raise RuntimeError("This gate accepts only the reviewed 49/2GiB region")
    if args.worker:
        worker(args.run, cfg)
        return
    run = args.run.resolve()
    query = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        text=True,
    )
    if GPU in query:
        raise SystemExit("GPU0 occupied; no process or MPS state changed")
    for repo in (ROOT / "sglang", ROOT / "GranuleKV"):
        branch = subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=repo, text=True
        ).strip()
        if branch != "xhk/GranuleKV-sglang-cache-linker":
            raise RuntimeError(f"Wrong branch: {repo}: {branch}")
    run.mkdir(parents=True, exist_ok=False)
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=GPU,
        VLLM_GRANULEKV_SERVICE_LIFETIME="io_active",
        CUDA_MPS_PIPE_DIRECTORY=str(run / "mps-pipe"),
        CUDA_MPS_LOG_DIRECTORY=str(run / "mps-log"),
    )
    env["PYTHONPATH"] = os.pathsep.join(
        [
            str(ROOT / "sglang/python"),
            str(ROOT / "GranuleKV/gids_module"),
            env.get("PYTHONPATH", ""),
        ]
    )
    helper = (
        ROOT / "GranuleKV/.agents/skills/granulekv-bam-bringup/scripts/mps_control.py"
    )
    common = [
        "--pipe",
        env["CUDA_MPS_PIPE_DIRECTORY"],
        "--log",
        env["CUDA_MPS_LOG_DIRECTORY"],
        "--gpu-uuid",
        GPU,
    ]
    subprocess.run([sys.executable, str(helper), "start", *common], check=True, env=env)
    try:
        with (run / "worker.log").open("x") as log:
            subprocess.run(
                [sys.executable, __file__, str(run), "--worker"],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
    finally:
        if (run / "dma-closed.json").exists():
            subprocess.run(
                [sys.executable, str(helper), "stop", *common], check=True, env=env
            )
        else:
            print(
                f"DMA close unconfirmed; preserve MPS and inspect {run}",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
