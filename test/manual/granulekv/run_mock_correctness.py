"""1K recompute/GPU hit/CPU restore gate, with tolerance fixed before any run."""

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

from mock_io import install_mock

install_mock()
from diagnostic_hooks import install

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
    print(f"Test-only mock I/O; no SSD access. Results: {RUN}", flush=True)
    tolerance = {
        "recompute_kv_atol": 0.03,
        "recompute_kv_rtol": 0.01,
        "logits_atol": 0.03,
        "logits_rtol": 0.01,
        "restored_prefix_kv": "bitwise equal",
        "generated_token_ids": "exactly equal",
        "input_tokens": 1024,
        "snapshot_prefix_tokens": 1008,
        "output_tokens": 4,
        "note": "Diagnostic synchronization and dumps; no performance numbers from this run",
    }
    tolerance_path = RUN / "numerical-tolerance.json"
    if tolerance_path.exists():
        assert json.loads(tolerance_path.read_text()) == tolerance
    else:
        tolerance_path.write_text(json.dumps(tolerance, indent=2) + "\n")
    rows = [json.loads(x) for x in (RUN / "inputs.jsonl").read_text().splitlines()]
    ids = next(
        r["input_ids"]
        for r in rows
        if r.get("name") == "LEval_natural_question_11_body_1024"
    )
    prefix = ids[:1008]
    result = {
        "status": "starting",
        "tolerance": tolerance,
        "requests": {},
        "comparisons": {},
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
            cache_io_backend="granulekv",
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
        for phase in ["recompute_a", "recompute_b", "gpu_hit", "ssd_mock_restore"]:
            control("label", label=None)
            if phase.startswith("recompute"):
                control("reset")
            elif phase == "ssd_mock_restore":
                control("evict_gpu", input_ids=prefix)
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
        for phase in ["recompute_b", "gpu_hit", "ssd_mock_restore"]:
            kv = torch.load(RUN / f"kv_{phase}.pt", weights_only=True)
            ok = torch.allclose(base_kv, kv, atol=0.03, rtol=0.01)
            restored_equal = (
                torch.equal(torch.load(RUN / "kv_gpu_hit.pt", weights_only=True), kv)
                if phase == "ssd_mock_restore"
                else None
            )
            a_files = sorted(RUN.glob("logits_recompute_a_*.pt"))
            b_files = sorted(RUN.glob(f"logits_{phase}_*.pt"))
            # Overlap scheduling can launch one trailing forward whose token is
            # discarded after length termination. Compare the four emitted tokens.
            logits_ok = len(a_files) >= 4 and len(b_files) >= 4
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
            and e["after_host_tokens"] >= 1008
            for e in events
        )
        assert any(
            e["event"] == "ssd_mock_completed"
            and e["label"] == "ssd_mock_restore"
            and e["bytes"] > 0
            for e in events
        )
        result["status"] = "PASS"
        print("1K correctness gate PASS", flush=True)
    except BaseException as exc:
        result.update(status="FAIL", error=repr(exc))
        raise
    finally:
        try:
            if engine is not None:
                engine.shutdown()
                assert (
                    RUN / "dma-closed.json"
                ).exists(), "Worker did not acknowledge I/O close"
                result["clean_shutdown"] = True
        except BaseException as exc:
            result.update(status="FAIL", shutdown_error=repr(exc))
            raise
        finally:
            (RUN / "correctness-result.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2) + "\n"
            )
