"""Stage 3 correctness (not performance): completed full-page SSD writeback.

Default uses mock SSD. Real I/O requires GRANULEKV_TEST_REAL=1, an owned MPS
environment, and GRANULEKV_HARDWARE_GATE pointing to a passed stage-2 result.
"""

import json
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
RUN = Path(os.environ["GRANULEKV_TEST_RUN"])
TOKENS = int(os.environ.get("GRANULEKV_TEST_TOKENS", "1024"))
OUTPUT = int(os.environ.get("GRANULEKV_TEST_OUTPUT", "32"))
BATCH = int(os.environ.get("GRANULEKV_TEST_BATCH", "1"))
REAL = os.environ.get("GRANULEKV_TEST_REAL") == "1"
NATIVE = os.environ.get("GRANULEKV_TEST_NATIVE") == "1"
REFERENCE = os.environ.get("GRANULEKV_TEST_REFERENCE")
assert not (REAL and NATIVE)
reference = (
    json.loads((Path(REFERENCE) / "result.json").read_text()) if REFERENCE else None
)
if reference is not None:
    assert reference["status"] == "PASS" and reference["native"]
    assert (reference["input_tokens"], reference["output_tokens"], reference["batch"]) == (
        TOKENS, OUTPUT, BATCH
    )
assert TOKENS in (1024, 8192) and OUTPUT in (32, 512) and BATCH in (1, 2)
os.environ["STRATA_CASE_DIR"] = str(RUN)
os.environ["SGLANG_GRANULEKV_POLICY"] = "dense"
os.environ["SGLANG_GRANULEKV_CLOSED_RECEIPT"] = str(RUN / "dma-closed.json")
os.environ["GRANULEKV_TEST_VERIFY_FINISH"] = "0" if NATIVE else "1"
os.environ["GRANULEKV_TEST_TOP8"] = "1"
os.environ["STRATA_PROBE_MODE"] = "performance"  # no large KV/logits dumps

if REAL:
    gate = json.loads(Path(os.environ["GRANULEKV_HARDWARE_GATE"]).read_text())
    from sglang.srt.mem_cache.storage.granulekv.config import load_config

    assert gate["status"] == "PASS" and gate["host_registration_bytes"] == 8000634880
    assert gate["config"] == load_config()
    assert os.environ.get("CUDA_MPS_PIPE_DIRECTORY")
elif not NATIVE:
    from mock_io import install_mock

    install_mock()
from diagnostic_hooks import install

install()


if __name__ == "__main__":
    import sglang as sgl

    gpu = os.environ.get("GRANULEKV_TEST_GPU", "GPU-c71993c2-1a63-2462-2d0c-33c8bf79108c")
    allowed_visible = ("0", gpu) if gpu == "GPU-c71993c2-1a63-2462-2d0c-33c8bf79108c" else (gpu,)
    if not gpu.startswith("GPU-") or os.environ.get("CUDA_VISIBLE_DEVICES") not in allowed_visible:
        raise RuntimeError("Dense model gate requires explicitly selected physical GPU")
    if REAL and gpu != "GPU-c71993c2-1a63-2462-2d0c-33c8bf79108c":
        raise RuntimeError("Real SSD gate retains its reviewed GPU0/MPS deployment")
    clients = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        text=True,
    )
    if REAL and gpu in clients:
        # Imports can initialize this test's MPS context before Engine exists.
        # Accept only same-user servers of the explicitly selected private pipe,
        # and only this parent process as a client. Never ignore arbitrary MPS.
        def mps_query(command):
            return subprocess.run(
                ["/usr/bin/nvidia-cuda-mps-control"],
                input=command + "\n",
                text=True,
                capture_output=True,
                check=True,
            ).stdout.strip()

        servers = {
            int(p) for p in mps_query("get_server_list").splitlines()
            if p.strip().isdigit()
        }
        for pid in servers:
            proc = Path(f"/proc/{pid}")
            assert proc.stat().st_uid == os.getuid()
            assert (proc / "exe").resolve().name == "nvidia-cuda-mps-server"
            env = (proc / "environ").read_bytes().split(b"\0")
            pipe = "CUDA_MPS_PIPE_DIRECTORY=" + os.environ["CUDA_MPS_PIPE_DIRECTORY"]
            assert pipe.encode() in env
            owned_clients = {
                int(p) for p in mps_query(f"get_client_list {pid}").splitlines()
                if p.strip().isdigit()
            }
            assert owned_clients <= {os.getpid()}, "Other clients use the test MPS server"
        selected = {
            int(row.split(",")[1]) for row in clients.splitlines() if gpu in row
        }
        assert selected <= servers | {os.getpid()}, "GPU0 has unrelated compute clients"
        clients = ""
    if gpu in clients:
        # Test-only opt-in for the user's explicit shared-GPU correctness run.
        # Real BaM/MPS remains subject to its exclusive bring-up preflight.
        shared_mock = os.environ.get("GRANULEKV_TEST_SHARED_MOCK") == "1"
        free_mib = int(subprocess.check_output(
            ["nvidia-smi", "-i", gpu, "--query-gpu=memory.free",
             "--format=csv,noheader,nounits"], text=True
        ).strip())
        if REAL or not shared_mock or free_mib < 24576:
            raise SystemExit("GPU0 occupied or lacks 24GiB mock-test headroom")
    if (RUN / "result.json").exists():
        raise RuntimeError("Use a fresh run directory")
    rows = [
        json.loads(line)
        for line in (ROOT / "experiments/strata_a40_20261128_071856/inputs.jsonl")
        .read_text()
        .splitlines()
    ]
    ids = next(row["input_ids"] for row in rows if len(row["input_ids"]) >= TOKENS)[
        :TOKENS
    ]
    params = dict(temperature=0, max_new_tokens=OUTPUT, ignore_eos=True)
    result = dict(
        status="FAIL",
        real_ssd=REAL,
        native=NATIVE,
        reference=REFERENCE,
        input_tokens=TOKENS,
        output_tokens=OUTPUT,
        batch=BATCH,
        cases={},
        performance_claim=False,
    )
    engine = None

    def timeout_handler(*args):
        raise TimeoutError("Dense correctness case exceeded 1800 seconds")

    signal.signal(signal.SIGALRM, timeout_handler)
    try:
        engine = sgl.Engine(
            model_path=str(ROOT / "models/Qwen2.5-7B-Instruct"),
            dtype="float16",
            context_length=16384,
            max_total_tokens=20000,
            max_running_requests=2,
            page_size=16,
            mem_fraction_static=0.80,
            random_seed=42,
            attention_backend="flashinfer",
            cache_io_backend="native" if NATIVE else "granulekv",
            enable_hierarchical_cache=True,
            hicache_size=8,
            hicache_host_memory_mode="cache",
            hicache_write_policy="write_through",
            hicache_io_backend="kernel",
            hicache_mem_layout="page_first" if NATIVE else "layer_first",
        )

        def control(action, **kwargs):
            deadline = time.monotonic() + 30
            while True:
                try:
                    return engine.collective_rpc(
                        "strata_control", action=action, **kwargs
                    )
                except AssertionError as exc:
                    if (
                        "requires fully idle serving" not in str(exc)
                        or time.monotonic() > deadline
                    ):
                        raise
                    time.sleep(0.05)

        baseline = None
        for phase in ("populate", "cold", "hot"):
            if phase == "populate":
                control("reset")
            else:
                control(
                    "evict_ssd" if phase == "cold" and not NATIVE else "evict_gpu",
                    input_ids=ids[: TOKENS - 16],
                )
            control("begin_measure", label=phase)
            started = time.monotonic()
            signal.alarm(1800)
            try:
                outputs = engine.generate(
                    input_ids=[ids] * BATCH, sampling_params=params
                )
            finally:
                signal.alarm(0)
            output_seconds = time.monotonic() - started
            control("end_measure", label=phase)
            elapsed = time.monotonic() - started
            tokens = [item["output_ids"] for item in outputs]
            # Persist evidence before any numerical assertion can abort the case.
            (RUN / f"outputs_{phase}.json").write_text(
                json.dumps({"output_ids": tokens}, indent=2) + "\n"
            )
            assert all(len(t) == OUTPUT for t in tokens)
            if baseline is None:
                baseline = tokens
            else:
                if tokens != baseline:
                    differences = []
                    for request, (previous, restored) in enumerate(
                        zip(baseline, tokens)
                    ):
                        for position, (expected, actual) in enumerate(
                            zip(previous, restored)
                        ):
                            if expected != actual:
                                differences.append(
                                    dict(
                                        request=request,
                                        position=position,
                                        expected=expected,
                                        actual=actual,
                                    )
                                )
                                break
                    result["output_mismatch"] = {
                        "phase": phase,
                        "first_differences": differences,
                    }
                if not NATIVE and reference is None:
                    assert tokens == baseline, (
                        "Dense restored outputs differ from recomputation"
                    )
            if reference is not None:
                assert tokens == reference["cases"][phase]["output_ids"], (
                    "Outputs differ from native in the same cache state"
                )
                import torch
                expected = [
                    json.loads(x) for x in
                    (Path(REFERENCE) / f"top8_{phase}.jsonl").read_text().splitlines()
                ]
                actual = [
                    json.loads(x) for x in
                    (RUN / f"top8_{phase}.jsonl").read_text().splitlines()
                ]
                assert len(actual) == len(expected), "Native logit trace length differs"
                for a, b in zip(actual, expected):
                    assert a["position"] == b["position"] and a["ids"] == b["ids"], (
                        "Native top8 candidates differ"
                    )
                    assert torch.allclose(
                        torch.tensor(a["values"]), torch.tensor(b["values"]),
                        atol=0.03, rtol=0.01,
                    ), "Native top8 logits differ"
            observations = json.loads((RUN / f"observations_{phase}.json").read_text())[
                "events"
            ]
            finished = [
                e for e in observations if e["event"] == "finished_ssd_verified"
            ]
            delta = {}
            if NATIVE and phase != "populate":
                assert any(
                    e["event"] == "forward_batch"
                    and any(r["host_hit_length"] >= TOKENS - 16 for r in e["reqs"])
                    for e in observations
                ), "Native reference did not restore the expected host prefix"
            if not NATIVE:
                assert len(finished) == BATCH
                # At least output-1 KV rows have been computed; the last sampled
                # token itself may not have KV yet. Only completed pages are saved.
                minimum = (TOKENS + OUTPUT - 1) // 16 * 16
                assert all(e["computed_full_tokens"] >= minimum for e in finished)
                assert all(
                    e["history_h2d_bytes"] == 0 and e["drain_complete"] for e in finished
                )
                assert not any(e["event"] == "h2d_submitted" for e in observations)
                begin_stats = next(
                    e["stats"]
                    for e in observations
                    if e["event"] == "granulekv_stats_begin"
                )
                end_stats = next(
                    e["stats"] for e in observations if e["event"] == "granulekv_stats_end"
                )
                delta = {k: end_stats[k] - begin_stats[k] for k in end_stats}
                if phase != "populate":
                    assert (
                        delta["gpu_read_bytes"] > 0
                    ), "GPU hit cannot stand in for SSD restore"
                    assert any(e["event"] == "restore_source_verified" for e in observations)
            result["cases"][phase] = dict(
                output_ids=tokens,
                output_seconds=output_seconds,
                service_with_diagnostic_readback_seconds=elapsed,
                finished=finished,
                stats_delta=delta,
            )
        result["status"] = "PASS"
    except BaseException as exc:
        result["error"] = repr(exc)
        raise
    finally:
        try:
            if engine is not None:
                engine.shutdown()
                assert NATIVE or (RUN / "dma-closed.json").exists()
                result["clean_shutdown"] = True
        except BaseException as exc:
            result.update(status="FAIL", shutdown_error=repr(exc))
            raise
        finally:
            (RUN / "result.json").write_text(json.dumps(result, indent=2) + "\n")
