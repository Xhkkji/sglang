"""Use the native ASGI app, streaming /generate and SGLang serving benchmark."""

import asyncio
import hashlib
from contextlib import contextmanager
import json
import os
import socket
import threading
import time
from types import SimpleNamespace as NS

import numpy as np
import requests
from loogle_data import MODEL, documents


def ensure(ok, message):
    if not ok:
        raise RuntimeError(message)


def load(path):
    return json.loads(path.read_text())


@contextmanager
def http(engine):
    import uvicorn
    from sglang.srt.entrypoints import http_server as s

    args = engine.server_args
    s.set_global_state(
        s._GlobalState(
            engine.tokenizer_manager,
            engine.template_manager,
            engine._scheduler_init_result.scheduler_infos[0],
        )
    )
    s.app.is_single_tokenizer_mode = True
    s.app.server_args = args
    s.app.warmup_thread_kwargs = dict(server_args=args)

    # Only experiment traffic goes through HTTP. Control stays on the Engine RPC socket.
    async def limited(scope, receive, send):
        if scope["type"] == "http" and scope["path"] not in {
            "/generate",
            "/server_info",
            "/abort_request",
            "/health",
        }:
            return await s.Response(status_code=404)(scope, receive, send)
        if os.environ.get("GKV_TRACE") == "1" and scope.get("path") == "/generate":

            async def traced_send(msg):
                await send(msg)
                if msg["type"] == "http.response.body":
                    for line in msg.get("body", b"").splitlines():
                        if line.startswith(b"data: {"):
                            meta = json.loads(line[6:]).get("meta_info", {})
                            output_times.append(
                                (
                                    meta.get("id"),
                                    meta.get("completion_tokens"),
                                    time.perf_counter(),
                                )
                            )

            return await s.app(scope, receive, traced_send)
        return await s.app(scope, receive, send)

    output_times = []
    server = uvicorn.Server(uvicorn.Config(limited, lifespan="on", log_level="warning"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", args.port))
        url = f"http://127.0.0.1:{args.port}"
        worker = threading.Thread(target=server.run, kwargs={"sockets": [sock]})
        worker.start()
        try:
            deadline = time.monotonic() + 90
            while not server.started:
                ensure(
                    worker.is_alive() and time.monotonic() < deadline,
                    "HTTP startup failed",
                )
                time.sleep(0.05)
            yield url
        finally:
            server.should_exit = True
            worker.join()
            if output_times:
                from pathlib import Path

                (Path(os.environ["GRANULEKV_TP_GATE_RUN"]) / "sse.json").write_text(
                    json.dumps(output_times)
                )


def events(run, rank):
    path = run / f"events-{rank}.jsonl"
    return (
        [json.loads(line) for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )


def request(url, ids, rid, *, cancel=False):
    body = dict(
        rid=rid,
        input_ids=ids,
        stream=True,
        sampling_params=dict(
            max_new_tokens=32 if cancel else 4, temperature=0, ignore_eos=True
        ),
    )
    with requests.post(url + "/generate", json=body, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines(chunk_size=1):
            if not line.startswith(b"data: ") or line.endswith(b"[DONE]"):
                continue
            item = json.loads(line[6:])
            ensure("error" not in item, str(item)[:180])
            if cancel and item.get("meta_info", {}).get("completion_tokens", 0):
                requests.post(
                    url + "/abort_request",
                    json={"rid": rid, "abort_all": False},
                    timeout=10,
                ).raise_for_status()
                cancel = False


def diagnostics(url, control, run, rows, *, ranks=2):
    for trial in (0, 1):
        control("corpus-group-A", f"diag-{trial}")
        request(url, rows[0].prompt, f"check-{trial}")
        control("status", f"drain-{trial}")
    ids = list(rows[0].prompt)
    ids[-1] = 1 if ids[-1] != 1 else 2
    request(url, ids, "check-different-token")
    control("status", "different-token")
    request(url, rows[1].prompt, "check-cancel", cancel=True)
    control("status", "cancel")
    for rank in range(ranks):
        log = {r["rid"]: r for r in events(run, rank)}
        a, b = log["check-0"], log["check-1"]
        ensure(
            a["selection"] == b["selection"] != hashlib.sha256().hexdigest()
            and len(a["ids"]) == 4
            and a["ids"] == b["ids"],
            "identical trajectory diverged",
        )
        ensure(
            log["check-different-token"]["prefix"] == a["prefix"]
            and 0 < log["check-cancel"]["output"] < 32,
            "suffix or cancellation mismatch",
        )


def metrics(values):
    if not len(values):
        return None
    return dict(
        mean=float(np.mean(values)),
        p50=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
    )


def delta(a, b):
    return {k: v - a.get(k, 0) for k, v in b.items() if isinstance(v, (float, int))}


def replay(url, run, tok, rows, rate, label, *, model=MODEL):
    from sglang.benchmark import serving

    n = len(rows)
    args = NS(
        dataset_name="frozen-prefix",
        backend="sglang",
        output_details=True,
        output_file=str(run / (label + ".jsonl")),
        num_prompts=n,
        # HiCache's tier split labels a logical Sparse prefix as device KV.
        # Use rank IO counters and daemon receipts for physical attribution.
        cache_report=False,
        plot_throughput=False,
        disable_stream=False,
        disable_ignore_eos=False,
        return_logprob=False,
        return_routed_experts=False,
        temperature=0.0,
        top_p=1.0,
        token_ids_logprob=None,
        top_logprobs_num=0,
        logprob_start_len=-1,
        sharegpt_output_len=None,
        random_input_len=0,
        random_output_len=0,
        random_range_ratio=0,
        warmup_requests=0,
        image_count=0,
        image_resolution=None,
    )
    serving.set_global_args(args)
    return asyncio.run(
        serving.benchmark(
            backend="sglang",
            api_url=url + "/generate",
            base_url=url,
            model_id=model,
            tokenizer=tok,
            input_requests=rows,
            request_rate=float("inf"),
            max_concurrency=None,
            disable_tqdm=True,
            lora_names=None,
            lora_request_distribution=None,
            lora_zipf_alpha=None,
            extra_request_body={},
            profile=False,
            flush_cache=False,
            warmup_requests=0,
            use_trace_timestamps=True,
            mooncake_slowdown_factor=1 / rate if rate > 0 else 1,
        )
    )


def measure(
    url, run, data, control, tok, group, n, rate, label, *,
    bank=None, partial=False, retained=False, trace_name=None, direct=False
):
    from sglang.benchmark.datasets.frozen_prefix import FrozenPrefixDataset

    path = data / f"{group}-{trace_name or n}.json"
    rows = FrozenPrefixDataset(str(path), n).load(tok)
    # A negative rate is the fixed-interval correctness probe. Zero is saturation.
    if rate <= 0:
        for i, row in enumerate(rows):
            row.timestamp = i * 250 if rate < 0 else 0
    for row in rows:
        row.extra_request_body["rid"] = label + "-" + row.extra_request_body["rid"]
    before = control("status" if retained else "corpus-group-" + group, label + "-before")
    for rank in before["ranks"]:
        if retained:
            ensure(
                rank["host_free"] < rank["host_size"] and rank["gpu_size"] == 65536,
                "expected retained corpus",
            )
            continue
        ensure(
            rank["host_free"] == rank["host_size"]
            and rank["gpu_free"] == rank["gpu_size"]
            and rank["gpu_size"] == (40048 if bank else 65536),
            "unexpected cold residency or GPU budget",
        )
    result = replay(
        url, run, tok, rows, rate, label, model=bank.layout["model"] if bank else MODEL
    )
    drain_start = time.perf_counter()
    after = control("status", label + "-after")
    drain_s = time.perf_counter() - drain_start
    ensure(
        result["completed"] == n
        and all(result["success"])
        and result["output_lens"] == [32] * n,
        f"incomplete HTTP response in {label}",
    )
    batch = []
    for rank, (old, new) in enumerate(zip(before["ranks"], after["ranks"])):
        stats = delta(old["stats"], new["stats"])
        io = delta(old["io"], new["io"])
        ensure(
            stats["restores"] == stats["released"] == n
            and not stats.get("rejected")
            and not stats.get("populate_requests")
            and (retained or (io["gpu_read_bytes"] > 0 and (io["cpu_read_bytes"] == 0 if direct else io["cpu_read_bytes"] > 0)))
            and not new["layer_completion"]["pending"]
            and not new["layer_completion"]["failed"],
            f"restore or drain failed {label}",
        )
        batch.append(
            dict(
                io=io,
                stats=stats,
                mean_batch=stats["attention_batch_requests"]
                / stats["attention_batch_calls"],
            )
        )
    times = result["send_times"]
    elapsed = max(a + b for a, b in zip(times, result["latencies"])) - min(times)
    count = 1 if bank else 2
    ensure(len(batch) == count, "wrong number of scheduler reports")
    logs = [{e["rid"]: e for e in events(run, i)} for i in range(count)]
    expected = (
        {r["document"]: len(r["ids"]) for r in load(data / "prefixes.json")}
        if bank
        else documents()
    )
    questions = {r["id"]: r for r in load(data / "bundle.json")["requests"]}
    seen = set()
    details = []
    for i, row in enumerate(rows):
        rid = row.extra_request_body["rid"]
        event = logs[0][rid]
        q = questions[rid[len(label) + 1 :]]
        doc = q["document"]
        ensure(
            all(
                log[rid]["prefix"] == expected[doc]
                and log[rid]["tokens"] == row.prompt_len
                and log[rid]["output"] == 32
                for log in logs
            ),
            "rank admission or request identity mismatch",
        )
        details.append(
            dict(
                rid=rid,
                document=doc,
                first=doc not in seen,
                ttft=result["ttfts"][i],
                e2e=result["latencies"][i],
                tpot=(result["latencies"][i] - result["ttfts"][i]) / 31,
                queue_s=event["queue_s"],
                prefix=event["prefix"],
                send=times[i],
                planned_s=row.timestamp / 1000 / (rate if rate > 0 else 1),
                retired=max(log[rid]["retired"] for log in logs),
                answer=q["answer"],
                output=result["generated_texts"][i],
            )
        )
        seen.add(doc)
    ensure(len(seen) == (load(path)["documents"] if group=="all" else 4), "incomplete document group")
    if bank:
        manifest_path = bank.manifest_path
    else:
        from sglang.srt.mem_cache.storage.granulekv.multigpu.corpus import manifest_path

    for rank, item in enumerate(batch):
        manifest = load(manifest_path(rank))
        unique_pages = len(
            {
                slot
                for doc in manifest["documents"]
                if doc["document"] in seen
                for slot in doc["slots"]
            }
        )
        io = item["io"]
        item["unique_bytes"] = unique_pages * (
            bank.layout["page_bytes"] if bank else 1572864
        )
        item["read_amplification"] = (
            io["gpu_read_bytes"] + io["cpu_read_bytes"]
        ) / item["unique_bytes"]
        if partial:
            total = io["gpu_read_bytes"] + io["cpu_read_bytes"]
            ensure(
                total == io["readv_segments"] * 16384 == io["readv_commands"] * 32768,
                "inconsistent partial read accounting",
            )
        elif not retained:
            ensure(item["read_amplification"] >= 1, "incomplete cold SSD population")
    summary = dict(
        label=label,
        retained=retained,
        group=group,
        requests=n,
        target_rps=rate,
        http_s=elapsed,
        idle_barrier_s=drain_s,
        through_release_s=max(elapsed, max(r["retired"] for r in details) - min(times)),
        throughput=n / elapsed,
        tokens_s=n * 32 / elapsed,
        ranks=batch,
        requests_detail=details,
        actual_rps=(n - 1) / (max(times) - min(times))
        if max(times) > min(times)
        else None,
    )
    for k in ("ttft", "tpot", "e2e", "queue_s"):
        summary[k] = metrics([r[k] for r in details])
    for name, first in (("first", True), ("reuse", False)):
        summary[name] = metrics([r["ttft"] for r in details if r["first"] == first])
    (run / f"{label}.json").write_text(json.dumps(summary, indent=2))
    print("HTTP PASS", label, elapsed, flush=True)
    return summary


def choose_size(seconds, rate, budget):
    # Two levels for each of three groups plus the A high-rate Auto pair.
    for n in (32, 16, 8):
        span = sum(
            max(seconds * n / 8, (n - 1) / (factor * rate)) for factor in (0.5, 0.9)
        )
        if 3 * span + (n - 1) / (0.9 * rate) <= budget:
            return n
    return 8


def serve(engine, control, run, data):
    from transformers import AutoTokenizer
    from sglang.benchmark.datasets.frozen_prefix import FrozenPrefixDataset

    ensure(
        os.environ.get("SGLANG_IS_IN_CI", "").lower() not in ("1", "true"),
        "CI flush enabled",
    )
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rows = FrozenPrefixDataset(str(data / "A-8.json"), 8).load(tok)
    with http(engine) as url:
        diagnostics(url, control, run, rows)
        if os.environ.get("GKV_PIPELINE"):
            from pipeline_cases import run_cases
            from pipeline_observe import PIPELINES

            level = PIPELINES.index(os.environ["GKV_PIPELINE"])

            if level >= 3:
                from pipeline_gc import freeze_after_warmup

                freeze_after_warmup(engine, control, run)
            run_cases(url, run, data, control, tok)
            if level >= 2:
                from pipeline_cancel import cancel_held

                cancel_held(url, run, rows, control)
                if level == 6:
                    cancel_held(url, run, rows, control, step=2)
            if level >= 4:
                from pipeline_shapes import exercise_shapes

                exercise_shapes(
                    url,
                    run,
                    data,
                    control,
                    tok,
                    delivery=level >= 5,
                )
        else:
            original_matrix(url, run, data, control, tok)
    control("cold", "end-cold")
    final = control("verify", "end-verify")
    for rank in final["ranks"]:
        ensure(
            rank["verified_pages"] == rank["catalog"]["pages"]
            and rank["gpu_size"] == rank["gpu_free"]
            and rank["host_size"] == rank["host_free"],
            "final KV verification failed",
        )


def original_matrix(url, run, data, control, tok):
    start = time.monotonic()
    for group in "ABC":
        measure(url, run, data, control, tok, group, 8, -1, "smoke-" + group)
    pilot = measure(url, run, data, control, tok, "A", 8, 0, "calibration")
    rate = pilot["throughput"]
    n = choose_size(pilot["http_s"], rate, 1450 - (time.monotonic() - start))
    (run / "matrix.json").write_text(json.dumps(dict(seed=42, n=n, rps=rate)))
    for group in "ABC":
        for factor, label in ((0.5, "low"), (0.9, "high")):
            measure(
                url,
                run,
                data,
                control,
                tok,
                group,
                n,
                rate * factor,
                label + "-" + group,
            )
    (run / "read-mode").write_text("auto time")
    auto = measure(url, run, data, control, tok, "A", n, rate * 0.9, "auto-A")
    baseline = load(run / "high-A.json")
    for old, new in zip(baseline["ranks"], auto["ranks"], strict=True):
        ensure(
            old["io"]["readv_segments"] == new["io"]["readv_segments"]
            and old["io"]["readv_commands"] > new["io"]["readv_commands"],
            "Auto did not reduce commands over the same SSD payload",
        )
    pairs = list(zip(baseline["requests_detail"], auto["requests_detail"], strict=True))
    (run / "pair.json").write_text(
        json.dumps(
            dict(
                same_text=sum(a["output"] == b["output"] for a, b in pairs),
                requests=n,
                baseline_s=baseline["http_s"],
                auto_s=auto["http_s"],
            )
        )
    )
