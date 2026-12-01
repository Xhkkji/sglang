"""Model correctness gate with fixed tolerances and explicit token positions."""

import json
import os
import shutil
import signal
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[4]
RUN = Path(
    os.environ.setdefault(
        "GRANULEKV_TEST_RUN",
        str(
            ROOT
            / "experiments"
            / (
                "granulekv_mock_"
                + datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f")
            )
        ),
    )
)
os.environ["STRATA_CASE_DIR"] = str(RUN)
os.environ["SGLANG_GRANULEKV_CLOSED_RECEIPT"] = str(RUN / "dma-closed.json")

NATIVE = os.environ.get("GRANULEKV_TEST_NATIVE") == "1"
TOKENS = int(os.environ.get("GRANULEKV_TEST_TOKENS", "1024"))
DENSE = not NATIVE and os.environ.get("SGLANG_GRANULEKV_POLICY", "mix") == "dense"
from mock_io import install_mock  # noqa: E402 - configure experiment before hooks

if not NATIVE:
    install_mock()
from diagnostic_hooks import install  # noqa: E402 - install mock before SGLang

install()  # also runs in multiprocessing spawn children


if __name__ == "__main__":
    import torch

    import sglang as sgl

    if (RUN / "correctness-result.json").exists():
        raise RuntimeError("Use a fresh output directory; preserve previous results")
    shutil.copy2(
        Path(
            os.environ.get(
                "GRANULEKV_TEST_INPUTS",
                str(ROOT / "experiments/strata_a40_20261128_071856/inputs.jsonl"),
            )
        ),
        RUN / "inputs.jsonl",
    )
    print(
        f"{'Native HiCache' if NATIVE else 'Test-only mock I/O'}; no SSD access. Results: {RUN}",
        flush=True,
    )
    tolerance = {
        "recompute_kv_atol": 0.03,
        "recompute_kv_rtol": 0.01,
        "logits_atol": 0.03,
        "logits_rtol": 0.01,
        "restored_prefix_kv": "bitwise equal",
        "generated_token_ids": "exactly equal",
        "input_tokens": TOKENS,
        "snapshot_prefix_tokens": TOKENS - 16,
        "output_tokens": 4,
        "note": "Diagnostic synchronization and dumps; no performance numbers from this run",
    }
    tolerance_path = RUN / "numerical-tolerance.json"
    if tolerance_path.exists():
        assert json.loads(tolerance_path.read_text()) == tolerance
    else:
        tolerance_path.write_text(json.dumps(tolerance, indent=2) + "\n")
    rows = [json.loads(x) for x in (RUN / "inputs.jsonl").read_text().splitlines()]
    ids = next(r["input_ids"] for r in rows if len(r["input_ids"]) >= TOKENS)[:TOKENS]
    prefix = ids[: TOKENS - 16]
    result = {
        "status": "starting",
        "tolerance": tolerance,
        "requests": {},
        "comparisons": {},
        "policy": "native" if NATIVE else "dense" if DENSE else "mix",
    }
    engine = None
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
            deadline = time.monotonic() + 10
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

        def timeout_handler(signum, frame):
            raise TimeoutError("Correctness sample exceeded preset 180 seconds")

        signal.signal(signal.SIGALRM, timeout_handler)
        phases = ["recompute_a", "recompute_b", "gpu_hit", "cpu_restore"]
        if not NATIVE:
            phases += ["ssd_mock_restore", "cpu_after_ssd", "ssd_tail_restore"]
        for phase in phases:
            control("label", label=None)
            if phase.startswith("recompute"):
                control("reset")
            elif phase == "ssd_tail_restore":
                control("evict_tail", input_ids=prefix)
            elif phase in ("cpu_restore", "ssd_mock_restore", "cpu_after_ssd"):
                control(
                    "evict_ssd" if phase == "ssd_mock_restore" else "evict_gpu",
                    input_ids=prefix,
                )
            control("label", label=phase)
            started = time.monotonic()
            signal.alarm(180)
            try:
                out = engine.generate(
                    input_ids=ids,
                    sampling_params={
                        "temperature": 0,
                        "max_new_tokens": 4,
                        "ignore_eos": True,
                    },
                )
            finally:
                signal.alarm(0)
            assert (
                time.monotonic() - started < 180
            ), "Correctness sample exceeded preset timeout"
            result["requests"][phase] = out
            control("snapshot", label=phase, input_ids=prefix)
            print(phase, out, flush=True)
        control("label", label=None)
        base_kv = torch.load(RUN / "kv_recompute_a.pt", weights_only=True)
        for phase in phases[1:]:
            kv = torch.load(RUN / f"kv_{phase}.pt", weights_only=True)
            ok = torch.allclose(base_kv, kv, atol=0.03, rtol=0.01)
            restored_equal = (
                torch.equal(torch.load(RUN / "kv_gpu_hit.pt", weights_only=True), kv)
                if phase
                in (
                    "cpu_restore",
                    "ssd_mock_restore",
                    "cpu_after_ssd",
                    "ssd_tail_restore",
                )
                else None
            )

            def emitted_logits(label):
                by_position = {}
                for path in RUN.glob(f"logits_{label}_*.pt"):
                    positions = json.loads(
                        path.with_name(path.name.replace("logits_", "positions_"))
                        .with_suffix(".json")
                        .read_text()
                    )
                    assert len(positions) == 1
                    if TOKENS <= positions[0] < TOKENS + 4:
                        assert positions[0] not in by_position
                        by_position[positions[0]] = path
                assert set(by_position) == set(range(TOKENS, TOKENS + 4))
                return [by_position[p] for p in range(TOKENS, TOKENS + 4)]

            # Compare the same emitted-token positions. Intermediate chunked
            # prefills and trailing overlap forwards do not produce these tokens.
            a_files = emitted_logits("recompute_a")
            b_files = emitted_logits(phase)
            logits_ok = True
            max_diff = 0.0
            for af, bf in zip(a_files[:4], b_files[:4]):
                a, b = torch.load(af, weights_only=True), torch.load(
                    bf, weights_only=True
                )
                max_diff = max(max_diff, (a - b).abs().max().item())
                logits_ok &= torch.allclose(a, b, atol=0.03, rtol=0.01)
            tokens_equal = (
                result["requests"]["recompute_a"]["output_ids"]
                == result["requests"][phase]["output_ids"]
            )
            result["comparisons"][phase] = {
                "kv_close": bool(ok),
                "kv_max_abs_diff": (base_kv - kv).abs().max().item(),
                "restored_kv_bitwise_equal": restored_equal,
                "logits_close": bool(logits_ok),
                "logits_max_abs_diff": max_diff,
                "output_ids_equal": tokens_equal,
            }
            assert ok and logits_ok and tokens_equal and restored_equal is not False, (
                phase,
                result["comparisons"][phase],
            )
        events = [
            json.loads(x)
            for x in (RUN / "diagnostic-events.jsonl").read_text().splitlines()
        ]
        assert any(
            e["event"] == "controlled_gpu_eviction"
            and e["after_device_tokens"] == 0
            and e["after_host_tokens"] >= len(prefix)
            for e in events
        )
        assert NATIVE or any(
            e["event"] == "ssd_mock_completed"
            and e["label"] == "ssd_mock_restore"
            and e["bytes"] > 0
            for e in events
        )
        if not NATIVE:
            state = json.loads((RUN / "state_ssd_mock_restore.json").read_text())
            stats = state["granulekv_stats"]
            assert state["restore_complete"]
            if DENSE:
                # cpu_restore is CPU-hot and ssd_mock_restore is CPU-cold.
                hot = json.loads((RUN / "state_cpu_restore.json").read_text())
                hot_stats = hot["granulekv_stats"]
                assert hot_stats["dense_restores"] == 1
                assert stats["dense_restores"] == 2
                assert (
                    stats["gpu_read_bytes"] - hot_stats["gpu_read_bytes"]
                    == len(prefix) * 57344
                )
                assert hot_stats["gpu_read_bytes"] == len(prefix) * 57344
                assert stats["cpu_read_bytes"] == stats["history_h2d_bytes"] == 0
                assert not any(e["event"] == "h2d_completed" for e in events)
            else:
                assert stats["mixed_restores"] == 1
                assert stats["gpu_read_bytes"] == len(prefix) * 57344 * 4 // 28
                assert stats["cpu_read_bytes"] == stats["gpu_read_bytes"] * 6
            assert stats["cpu_write_bytes"] > 0
        # Two distinct requests with the same aligned prefix exercise shared
        # nodes, duplicate restoration, splits and host/SSD lease retirement.
        control("label", label=None)
        control("reset")
        pair = [ids, ids[:-1] + [ids[-2]]]
        sampling = {"temperature": 0, "max_new_tokens": 4, "ignore_eos": True}
        baseline = engine.generate(input_ids=pair, sampling_params=sampling)
        control("evict_gpu" if NATIVE else "evict_ssd", input_ids=prefix)
        restored = engine.generate(input_ids=pair, sampling_params=sampling)
        assert [x["output_ids"] for x in baseline] == [
            x["output_ids"] for x in restored
        ]
        result["shared_prefix_pair"] = {
            "output_ids_equal": True,
            "cached_tokens": [x["meta_info"]["cached_tokens"] for x in restored],
        }
        control("reset")
        result["status"] = "PASS"
        print(f"{TOKENS}-token correctness gate PASS", flush=True)
    except BaseException as exc:
        result.update(status="FAIL", error=repr(exc))
        raise
    finally:
        try:
            if engine is not None:
                engine.shutdown()
                assert (
                    NATIVE or (RUN / "dma-closed.json").exists()
                ), "Worker did not acknowledge I/O close"
                result["clean_shutdown"] = True
        except BaseException as exc:
            result.update(status="FAIL", shutdown_error=repr(exc))
            raise
        finally:
            (RUN / "correctness-result.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n"
            )
