"""Paired TP1 placement study. No changes to model selection, cache capacity or IO per arm."""

from collections import Counter
import json
import os
import time

from mix_performance import measure
from mix_workloads import digest


def parse(label, output):
    budget, mode = label.split("-")
    ratio = {
        "full": 1.0,
        "solid": 0.0,
        "confidence10": 0.1,
        "confidence25": 0.25,
        "semantic25": 0.25,
        "confidence50": 0.5,
    }.get(mode)
    if int(budget) not in (1024, 1152, 1280, 1536, 2135, 4096) or ratio is None:
        raise ValueError("unsupported GPU budget or placement")
    return dict(
        label=label,
        pages=int(budget),
        mode="confidence" if mode.startswith("confidence") else mode,
        ratio=ratio,
        output=output,
    )


def preflight(args, parser):
    smoke = args.tokens == [1024] and args.output == 4 and args.validate
    timed = args.tokens == [131072] and args.output == 512 and not args.validate
    batched = getattr(args, "batch_layout", None)
    if batched:
        from confidence_batch import preflight_batch
        preflight_batch(args, parser, smoke)
        timed = not smoke
    if (
        not (smoke or timed)
        or (not batched and args.batches != [1])
        or not args.trials
        or not args.overlap
        or args.io_mode != "32"
        or args.policy != "mix"
        or args.hot
        or args.allow_shared_gpu
        or args.data
        or args.lifecycle
        or args.pressure
        or args.strata_shadow
    ):
        parser.error(
            "confidence requires exclusive Mix B1 --overlap --io-mode 32 --trials, 131072/512 or 1024/4 --validate"
        )
    blocked = [
        "GRANULEKV_MIX_TIMELINE",
        "GRANULEKV_MIX_NUMERIC",
        "GRANULEKV_PAIR_OBSERVE",
        "GRANULEKV_PERSISTENT_RUN",
        "GRANULEKV_TP1_PAIR",
        "GKV_TP1_TASK",
        "GKV_TRACE",
        "GRANULEKV_STRATA_SHADOW",
        "SGLANG_GRANULEKV_PREFIX_BUILD",
        "GRANULEKV_PAIR_DENSE",
    ]
    if not args.worker:
        blocked += ["GRANULEKV_SHARED_ORACLE", "GKV_TP1_CONFIDENCE"]
    elif (
        os.environ.get("GKV_TP1_CONFIDENCE") != str(args.run.resolve())
        or bool(os.environ.get("GRANULEKV_SHARED_ORACLE")) != smoke
    ):
        parser.error("missing confidence worker environment or invalid diagnostic mode")
    if any(os.environ.get(k) for k in blocked):
        parser.error("incompatible diagnostic or policy environment")
    if batched:
        return
    try:
        for label in args.trials:
            case = parse(label, args.output)
            if smoke and case["pages"] > 2135:
                raise ValueError("smoke test needs a smaller GPU budget")
    except ValueError as exc:
        parser.error(str(exc))


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def delta(end, start):
    return Counter({k: v - start.get(k, 0) for k, v in end.items()})


def validate(sample, count):
    case = sample["case"]
    before, after = sample["initial"], sample["report"]
    stats = Counter(sample["stats_delta"])
    io = Counter(sample["io_delta"])
    trace = sample["trace"]
    output = case["output"]
    n = count // 16 - 1
    cpu = int((n - 36) * case["ratio"]) * 28
    assert (
        before["host_free"] == before["host_size"]
        and before["gpu_free"] == before["gpu_size"]
    )
    assert (
        before["catalog"]["retained_kv_payload_bytes"]
        == before["sparse_reserved_gpu_tokens"]
        == 0
    )
    assert after["host_size"] == 16 * (32776 if count == 131072 else 8200)
    assert (
        after["overlap"] and after["sparse_reserved_gpu_tokens"] == case["pages"] * 16
    )
    assert (
        after["layer_completion"]["pending"] == 0
        and not after["layer_completion"]["failed"]
    )
    assert stats["restore_extend_tokens"] == 16
    assert stats["released"] == 1 and stats["discarded_lookahead_request_steps"] == 1
    assert (
        stats["attention_batch_requests"]
        == stats["attention_batch_calls"]
        == (output + 1) * 28
    )
    assert stats["mixed_ssd_cpu_pages"] == stats["prefetch_cpu_complement_pages"] == cpu
    assert stats["mixed_mixed_submissions"] == (7 if cpu else 0)
    assert trace["cpu_complement_pages"] == cpu
    assert stats["prefetch_history_d2h_pages"] == (
        36 * 28 if case["mode"] == "full" else 0
    )
    assert (
        stats["mixed_ssd_gpu_pages"]
        == 36 * 28 + stats["ssd_reads"] + stats["prefetch_rolling_ssd_candidates"]
    )
    stages = trace["stages"]
    assert {k: v["layers"] for k, v in stages.items()} == dict(
        extend=28, decode=28 * (output - 1), discarded=28
    )
    assert sum(s["demand_pages"] for s in stages.values()) == stats["ssd_reads"]
    assert all(s["demand_pages"] == s["ssd_pages"] for s in stages.values())
    if case["mode"] == "full":
        assert stats["ssd_reads"] == 0
    if count == 1024:
        assert (
            stats["oracle_attention_layers"] == (output + 1) * 28
            and stats["oracle_ssd_pages"] > 0
        )
    else:
        assert not stats["oracle_attention_layers"] and not stats["oracle_ssd_pages"]
        assert io["cpu_read_bytes"] == cpu * 32768
        assert io["gpu_read_bytes"] == stats["mixed_ssd_gpu_pages"] * 32768
        assert (
            io["readv_commands"] * 32768 == io["cpu_read_bytes"] + io["gpu_read_bytes"]
        )
        assert io["readv_segments"] == io["readv_commands"] * 2
        assert (
            io["cpu_write_bytes"] > 0
            and io["history_h2d_bytes"] == stats["mixed_completed_h2d_pages"] * 32768
        )


def run(engine, control, ids, run, output, populate_s):
    spec = json.loads((run / "trials.json").read_text())
    build = json.loads((run / "build.json").read_text())
    build["population_s"] = populate_s
    build["native_prefill_and_control_s"] = populate_s - sum(
        build[k]
        for k in ("staging_and_summaries_s", "write_drain_publish_s", "ranking_s")
    )
    count = len(ids)
    assert spec["tokens"] == count and spec["output"] == output
    if count == 131072:
        assert (
            digest(ids)
            == "38e0fea1e8ffb7547bba089e191b7800ee1f60df6de621e91ebc92d5415d2226"
        )
    data = dict(
        build=build,
        input_sha256=digest(ids),
        samples=[],
        skipped=[],
        oracle=count == 1024,
    )
    progress = run / "progress.json"
    save(progress, data)
    if count != 1024:
        save(run / "current.json", parse("1024-full", 2))
        control("cold")
        measure(engine, control, ids, 1, 2)
    reference = None
    for label in spec["trials"]:
        case = parse(label, output)
        if case["mode"] in ("confidence", "semantic25") and "ranking_error" in build:
            data["skipped"].append(label)
            save(progress, data)
            continue
        save(run / "current.json", case)
        before = control("cold")
        t0 = time.monotonic_ns()
        sample = measure(engine, control, ids, 1, output)
        end = time.monotonic_ns()
        after = sample["report"]
        trace = json.loads((run / "trace.json").read_text())
        decode = sample["output_finished_seconds"][0] - sample["ttft_seconds"][0]
        sample.update(
            case=case,
            initial=before,
            started_ns=t0,
            finished_ns=end,
            trace=trace,
            decode_s=decode,
            tpot_ms=decode * 1000 / (output - 1),
            stats_delta=delta(after["stats"], before["stats"]),
            io_delta=delta(after["io"], before["io"]),
            output_sha256=digest(sample["outputs"][0]["output_ids"]),
            population_plus_service_s=populate_s + sample["service_with_drain_seconds"],
            validated=False,
        )
        data["samples"].append(sample)
        save(progress, data)
        validate(sample, count)
        identity = sample["output_sha256"], trace["selection_sha256"]
        if reference is None:
            reference = identity
        assert reference == identity, "outputs or actual attention pages differ"
        sample["validated"] = True
        save(progress, data)
        print("validated", label, sample["service_with_drain_seconds"], flush=True)
    if data["skipped"]:
        raise RuntimeError("Prefill ranking unavailable, confidence arms skipped")
