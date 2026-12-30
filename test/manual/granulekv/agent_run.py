"""Isolated g202 Agent replay, using TP2 scratch only. Requires an idle GPU pair."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from bounded_trial import limits
from agent_policy import ROUTES, validate

HERE = Path(__file__).resolve().parent
MODEL = os.getenv("GKV_MODEL_14B", "/data/xhk/models/Qwen2.5-14B-Instruct-1M")
BUDGETS = ("6/4", "6/8", "16/32", "20/64")

if __name__ == "__mp_main__" and os.environ.get("GKV_AGENT"):
    from agent_growth import install

    opts = json.loads(os.environ["GKV_AGENT"])
    install(opts["route"], opts)


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def budget(opts):
    validate(opts["route"], opts.get("cpu_ratio"))
    if opts.get("trace_semantic"):
        require(
            opts.get("trace_access")
            and not opts.get("measure_access")
            and not opts.get("cancel")
            and opts["route"] == "mix",
            "semantic diagnostics require uncancelled --route mix --trace-access",
        )
    if opts.get("time_reads"):
        require(
            opts.get("measure_access") and not opts.get("trace_access"),
            "read clocks require measured Agent replay",
        )
    if opts.get("residual"):
        require(
            opts["residual"] in ("serial", "pair", "deadline")
            and opts["route"] == "historical"
            and opts.get("cpu_ratio") == 0.25
            and opts.get("measure_access")
            and not opts.get("trace_access")
            and opts.get("output") == 4
            and opts.get("calls") == 2
            and opts.get("ssd_pool") == "ssd49-489"
            and opts["budget"] == "16/32",
            "rolling P4 requires W3 16/32 2x4 measured historical 25%",
        )
    if opts["budget"] not in BUDGETS:
        raise ValueError("unexpected Agent configuration")
    return limits(*map(int, opts["budget"].split("/")))


def bound(traces, output, available):
    """All seeds coexist. A version can diverge only after the seed's common pages."""
    if not 1 <= output <= 512 or not traces:
        raise ValueError("invalid output or empty cohort")
    pages = 192
    for calls in traces:
        seed = calls[0]
        if len(seed) < 32 or any(
            len(ids) + output > 32768 or ids[: len(prev)] != prev
            for prev, ids in zip([seed] + calls[:-1], calls, strict=True)
        ):
            raise ValueError("invalid seed, changing base, or unsupported DCA window")
        pages += (max(map(len, calls)) + output + 15) // 16
    if pages * 16 * 98304 > available:
        raise ValueError("live Agent histories exceed the smaller rank scratch range")
    return pages


def check(run, opts):
    from transformers import AutoTokenizer
    from granulekv.multigpu.g202 import write_range
    from sglang.srt.mem_cache.storage.granulekv.multigpu.deployment import (
        read_deployment,
    )

    sys.path.insert(0, str(HERE / "agent_workloads"))
    from build_sets import check_call

    budget(opts)
    require(
        1 <= opts["sessions"] <= 64 and 2 <= opts["calls"] <= 4, "unreviewed trace size"
    )
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    traces = []
    with open(opts["input"]) as f:
        for _ in range(opts["sessions"]):
            row = json.loads(next(f))
            previous = []
            prompts = []
            for i, c in enumerate(row["calls"][: opts["calls"]]):
                ids, answer = check_call(
                    tok, row, c if i else dict(c, reusable_tokens=0), previous
                )
                prompts.append(ids)
                previous = ids + answer
            require(len(prompts) == opts["calls"], "missing call")
            traces.append(prompts)
    deployment, leases = read_deployment(os.environ["SGLANG_GRANULEKV_TP_DEPLOYMENT"])
    require(
        deployment.get("ssd_pool", "legacy") == opts.get("ssd_pool", "legacy"),
        "unexpected Agent SSD pool",
    )
    space = [write_range(lease)[1] for lease in leases]
    pages = bound(traces, opts["output"], min(space))
    encoded = json.dumps(traces).encode()
    (run / "agent-input.json").write_bytes(encoded)
    (run / "agent-lengths.json").write_text(
        json.dumps([[len(p) for p in seq] for seq in traces])
    )
    (run / "agent-check.json").write_text(
        json.dumps(
            dict(
                opts,
                pages=pages,
                scratch=space,
                sha256=hashlib.sha256(encoded).hexdigest(),
            ),
            indent=2,
        )
    )


def stream(url, ids, rid, salt, n, cancel=False):
    import requests

    start = time.perf_counter()
    first = None
    body = dict(
        input_ids=ids,
        rid=rid,
        cache_salt=salt,
        stream=True,
        sampling_params=dict(max_new_tokens=n, temperature=0, ignore_eos=True),
    )
    complete = 0
    with requests.post(
        url + "/generate", json=body, stream=True, timeout=240
    ) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1):
            if not line.startswith(b"data: {"):
                continue
            item = json.loads(line[6:])
            require("error" not in item, str(item.get("error"))[:180])
            meta = item["meta_info"]
            require(meta["id"] == rid, "wrong stream")
            complete = meta.get("completion_tokens", 0)
            if complete and first is None:
                first = time.perf_counter() - start
                if cancel:
                    requests.post(
                        url + "/abort_request",
                        json=dict(rid=rid, abort_all=False),
                        timeout=15,
                    ).raise_for_status()
    require(
        first is not None and (0 < complete < n if cancel else complete == n),
        "incomplete stream or missed cancellation",
    )
    return dict(
        rid=rid, ttft=first, elapsed=time.perf_counter() - start, generated=complete
    )


def replay(url, traces, opts, control):
    from agent_growth import history, segments

    versions = [0] * len(traces)
    latest = [ids[0][: len(ids[0]) // 16 * 16] for ids in traces]
    timings = []
    if opts["cancel"]:
        stream(url, traces[0][0], "ag-0-0-1", "ag-0", 32, True)
        after = control("status", "cancelled")
        require(
            all(not r["versions"] for r in after["ranks"]), "cancel advanced history"
        )
    for turn in range(opts["calls"]):
        for i, seq in enumerate(traces):
            for ids, n, final in segments(latest[i], seq[turn], opts["output"]):
                rid = f"ag-{i}-{versions[i]}-2"
                times = stream(url, ids, rid, f"ag-{i}", n)
                ranks = control("status", rid)["ranks"]
                require(
                    ranks[0]["versions"] == ranks[1]["versions"]
                    and len(ranks[0]["versions"]) == len(timings) + 1,
                    "unpaired version",
                )
                e = ranks[0]["versions"][-1]
                prefix = history(latest[i], ids)
                require(
                    e["rid"] == rid
                    and e["history"] == prefix
                    and len(e["output"]) == n
                    and e["version"] == versions[i] + 1,
                    "incorrect publication",
                )
                confirmed = ids + e["output"][:-1]
                latest[i] = confirmed[: len(confirmed) // 16 * 16]
                require(e["tokens"] == len(latest[i]), "unconfirmed KV")
                versions[i] += 1
                timings.append(
                    dict(
                        times,
                        turn=turn,
                        session=i,
                        final=final,
                        prompt=len(ids),
                        history=prefix,
                    )
                )
                print(timings[-1], flush=True)
    return timings


def worker(run, opts):
    import sglang as sgl
    from loogle_http import http

    gpu, host = budget(opts)
    payload = (run / "agent-input.json").read_bytes()
    require(
        hashlib.sha256(payload).hexdigest()
        == json.loads((run / "agent-check.json").read_text())["sha256"],
        "changed replay",
    )
    traces = json.loads(payload)
    result = dict(status="FAIL", options=opts, seeds=[])
    start = time.perf_counter()
    engine = sgl.Engine(
        model_path=MODEL,
        dtype="bfloat16",
        tp_size=2,
        context_length=34816,
        max_total_tokens=gpu,
        max_running_requests=2,
        page_size=16,
        mem_fraction_static=0.88,
        random_seed=42,
        attention_backend="dual_chunk_flash_attn",
        cache_io_backend="granulekv",
        disable_cuda_graph=True,
        disable_overlap_schedule=False,
        enable_mixed_chunk=False,
        chunked_prefill_size=1024,
        enable_hierarchical_cache=False,
        hicache_size=host,
        hicache_mem_layout="layer_first",
        hicache_io_backend="kernel",
        hicache_host_memory_mode="cache",
        hicache_write_policy="write_through",
        incremental_streaming_output=False,
        stream_interval=1,
        dist_timeout=180,
        skip_server_warmup=True,
        host="127.0.0.1",
        port=opts["port"],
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
                return json.loads(path.read_text())
            except AssertionError as exc:
                if "idle engine" not in str(exc) or time.monotonic() > deadline:
                    raise
                time.sleep(0.05)

    try:
        for rank in control("populate")["ranks"]:
            require(
                rank["gpu_size"] == gpu
                and rank["host_size"] == (int(host * 1e9 / 98304) // 16 + 1) * 16,
                "physical KV budget mismatch",
            )
        # TokenizerManager binds its receive task to the first generation loop.
        # Use the same ASGI loop for native Prefill and every restored request.
        with http(engine) as url:
            for i, seq in enumerate(traces):
                t = stream(url, seq[0], f"ag-{i}-0-0", f"ag-{i}", 1)
                result["seeds"].append(dict(prompt=len(seq[0]), elapsed=t["elapsed"]))
                print("seed", i, result["seeds"][-1], flush=True)
                for rank in control("status", f"seed-{i}")["ranks"]:
                    require(rank["catalog"]["prefixes"] == i + 1, "missing seed")
            pages = sum(len(seq[0]) // 16 for seq in traces)
            for rank in control("cold")["ranks"]:
                require(
                    rank["host_free"] == rank["host_size"]
                    and rank["gpu_free"] == rank["gpu_size"],
                    "incomplete reset",
                )
            for rank in control("verify")["ranks"]:
                require(rank["verified_pages"] == pages, "seed readback failed")
            result["timings"] = replay(url, traces, opts, control)
        control("cold", "final-cold")
        counts = [r["increment_pages"] for r in control("agent-verify")["ranks"]]
        require(counts[0] == counts[1] and counts[0] > 0, "missing incremental KV")
        result.update(status="PASS", initial_pages=pages, increment_pages=counts[0])
    finally:
        engine.shutdown()
        (run / "model-result.json").write_text(json.dumps(result, indent=2))


def main():
    if sys.argv[1:2] in (["check"], ["--worker"]):
        run = Path(os.environ["GRANULEKV_TP_GATE_RUN"])
        opts = json.loads(os.environ["GKV_AGENT"])
        (check if sys.argv[1] == "check" else worker)(run, opts)
        return
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--input", required=True)
    p.add_argument("--budget", required=True, choices=BUDGETS)
    p.add_argument("--pair", choices=("0,1", "2,3"), default="2,3")
    p.add_argument("--port", type=int, default=31871)
    p.add_argument("--sessions", type=int, default=2)
    p.add_argument("--calls", type=int, default=2)
    p.add_argument("--output", type=int, default=4)
    p.add_argument("--route", choices=ROUTES, default="mix")
    p.add_argument("--cpu-ratio", type=float, choices=(0.25, 0.5))
    p.add_argument("--trace-access", action="store_true")
    p.add_argument("--time-reads", action="store_true")
    p.add_argument("--residual", choices=("serial", "pair", "deadline"))
    p.add_argument("--trace-semantic", action="store_true")
    p.add_argument("--measure-access", action="store_true")
    p.add_argument("--cancel", action="store_true")
    p.add_argument(
        "--ssd-pool",
        choices=("legacy", "ssd49-489"),
        default="legacy",
        help="Choose the original scratch or the independent mapped TP2 pool",
    )
    opts = vars(p.parse_args())
    budget(opts)
    run = opts.pop("run").resolve()
    opts["input"] = str(Path(opts["input"]).resolve(strict=True))
    env = dict(
        os.environ,
        GKV_AGENT=json.dumps(opts),
        GKV_SEMANTIC_GPUS=opts["pair"],
        GRANULEKV_TP_MODEL_GATE="1",
        GRANULEKV_TP_IO_MODE="32",
        GRANULEKV_TP_GATE_TOKENS="32768",
        GRANULEKV_TP_GATE_OUTPUT="512",
        GRANULEKV_TP_GATE_OVERLAP="1",
    )
    subprocess.run(
        [sys.executable, HERE / "run_multigpu_daemon_gate.py", "--run", run],
        env=env,
        check=True,
    )


if __name__ == "__main__":
    main()
