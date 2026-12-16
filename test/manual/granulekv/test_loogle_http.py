import json
from types import SimpleNamespace as NS


def test_frozen_requests_use_timestamp_replay(tmp_path, monkeypatch):
    import asyncio
    from sglang.benchmark import serving
    from sglang.benchmark.datasets import DatasetRow
    from loogle_http import choose_size

    args = NS(
        dataset_name="frozen-prefix",
        backend="sglang",
        output_details=True,
        output_file=str(tmp_path / "summary.jsonl"),
        cache_report=False,
        random_input_len=0,
        random_output_len=0,
        random_range_ratio=0,
        sharegpt_output_len=None,
        plot_throughput=False,
        warmup_requests=0,
    )
    monkeypatch.setattr(serving, "args", args, raising=False)
    monkeypatch.setattr(
        serving.requests, "get", lambda *_a, **_kw: NS(status_code=200, json=lambda: {})
    )
    seen = []

    async def reply(request_func_input, pbar):
        seen.append(request_func_input.prompt)
        return serving.RequestFuncOutput(
            success=True,
            generated_text="ok",
            output_len=2,
            prompt_len=2,
            latency=0.02,
            ttft=0.01,
            itl=[0.01],
            start_time=serving.time.perf_counter(),
        )

    monkeypatch.setitem(serving.ASYNC_REQUEST_FUNCS, "sglang", reply)
    rows = [
        DatasetRow(prompt=[i, i], prompt_len=2, output_len=2, timestamp=i * 10)
        for i in (2, 1)
    ]
    result = asyncio.run(
        serving.benchmark(
            backend="sglang",
            api_url="local",
            base_url="local",
            model_id="test",
            tokenizer=NS(encode=lambda *a, **kw: [1, 2]),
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
            mooncake_slowdown_factor=2,
        )
    )
    assert seen == [[1, 1], [2, 2]]
    assert result["send_times"][1] - result["send_times"][0] >= 0.015
    assert json.loads((tmp_path / "summary.jsonl").read_text())["success"] == [True] * 2
    assert choose_size(2, 4, 1450) == 32 and choose_size(100, 0.08, 200) == 8


def test_release_records_array_without_affecting_result(tmp_path, monkeypatch):
    from array import array
    import loogle_observe
    from sglang.srt.mem_cache.storage.granulekv.multigpu.tp import TPCoordinator
    from sglang.srt.mem_cache.storage.granulekv.sparse_session import SparseSession

    req = NS(
        rid="check-array",
        output_ids=array("q", [1, 2]),
        time_stats=NS(
            wait_queue_entry_time=1, forward_entry_time=2, get_queueing_time=lambda: 1
        ),
        granulekv_sparse_prefix_len=16,
        origin_input_ids=[0] * 17,
    )
    context = NS(sessions={}, requests={req.rid: req}, tp_context=NS(rank=0))

    def admit(self, scheduler, running_batch):
        self.sessions[req.rid] = object()

    monkeypatch.setenv("GRANULEKV_TP_GATE_RUN", str(tmp_path))
    monkeypatch.setattr(TPCoordinator, "prepare_restore_batch", admit)
    monkeypatch.setattr(TPCoordinator, "release", lambda self, req: True)
    monkeypatch.setattr(SparseSession, "prepare_layer", lambda *a, **kw: None)
    loogle_observe.install()
    TPCoordinator.prepare_restore_batch(context, None, None)
    assert TPCoordinator.release(context, req)
    event = json.loads((tmp_path / "events-0.jsonl").read_text())
    assert event["ids"] == [1, 2] and event["output"] == 2
    loogle_observe.record(tmp_path / "missing" / "log", event)


def test_combined_rate_excludes_intergroup_reset():
    from loogle_summary import aggregate, scores

    assert scores("The first!", "first") == (1, 1)
    assert scores("first second", "second third") == (0, 0.5)
    rank = dict(
        io=dict(cpu_read_bytes=3, gpu_read_bytes=1),
        unique_bytes=4,
        stats=dict(attention_batch_calls=4, attention_batch_size_2=1),
    )
    rows = [
        dict(
            ttft=1,
            e2e=2,
            tpot=1 / 31,
            queue_s=0,
            first=i == 0,
            output="test",
            answer="test",
            send=i + 25,
            planned_s=i,
        )
        for i in range(2)
    ]
    group = dict(
        requests=2,
        requests_detail=rows,
        ranks=[rank, rank],
        http_s=3,
        through_release_s=4,
        actual_rps=1,
    )
    result = aggregate([group, group])
    assert (
        result["requests"] == 4
        and result["rps"] == 4 / 6
        and result["through_release_s"] == 8
    )
    assert result["b2_call_fraction"] == 0.25 and result["read_amplification"] == 1
    assert result["first"]["ttft_minus_queue_s"]["mean"] == 1
    assert result["io_both_ranks"]["cpu_read_bytes"] == 12


def test_daemon_byte_and_command_audit(tmp_path):
    import pytest
    from loogle_summary import audit, daemon_batches

    item = dict(
        tag="GranuleKV_BATCH_DONE",
        rank=0,
        done_monotonic_ns=1_500_000_000,
        operation="read",
        transferred_bytes=32768,
        logical_fragment_count=2,
        physical_command_count=1,
    )
    log = tmp_path / "owner.log"
    log.write_text(
        "banner\n" + json.dumps(item) + json.dumps(dict(item, operation="write")) + "\n"
    )
    io = dict(
        gpu_read_bytes=16384,
        cpu_read_bytes=16384,
        cpu_write_bytes=32768,
        readv_commands=1,
        readv_segments=2,
    )
    group = dict(
        label="test",
        requests_detail=[dict(send=1)],
        through_release_s=1,
        ranks=[dict(io=io)],
    )
    batches = list(daemon_batches(log))
    audit(group, batches)
    io["readv_commands"] = 2
    with pytest.raises(ValueError, match="disagree"):
        audit(group, batches)
