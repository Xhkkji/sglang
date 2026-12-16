import pytest
from pipeline_cases import validate
from pipeline_report import union, duration, overlap, blocked, summarize_spans


def test_no_double_count():
    assert union([(4, 6), (3, 5), (4, 4), (8, 9)]) == [(3, 6), (8, 9)]
    assert duration([(1, 8), (2, 5)], 0, 4) == 3
    assert overlap([(0, 5), (4, 6)], [(2, 3), (4, 8)]) == 3
    assert (
        blocked([dict(admitted=0, retired=5), dict(admitted=2, retired=4)], 1, 6) == 2
    )
    with pytest.raises(ValueError):
        union([(1, 0)])


def test_overlapping_waits():
    s = summarize_spans(
        [
            ("gpu_wait", 1, 2, {}),
            ("join", 1, 3, {}),
            ("transfer_wait", 2, 4, {}),
            ("cuda_attention", 5, 7, {}),
        ],
        [(0, 3), (5, 6)],
    )
    assert (
        s["wait_union_s"] == 3
        and s["read_wait_overlap_s"] == 2
        and s["read_attention_overlap_s"] == 1
    )


def test_frozen_offset():
    validate("serve", "D0,D1,D1-2,high-A", None)
    validate("serve", "D1,D2,D3,D4,D5", 7.8)
    for args in [
        ("serve", "D1", None),
        ("build", "D0", None),
        ("serve", "D1,D1", 1),
        ("serve", "high-A", float("nan")),
    ]:
        with pytest.raises(ValueError):
            validate(*args)


def test_analysis_rejects_missing_rank_and_unpaired_record(tmp_path):
    import json
    from pipeline_report import analyze

    (tmp_path / "owner.log").write_text("")
    (tmp_path / "events-0.jsonl").write_text(
        json.dumps(dict(rid="a", tokens=17)) + "\n"
    )
    (tmp_path / "events-1.jsonl").write_text("")
    with pytest.raises(ValueError, match="mismatch"):
        analyze(tmp_path, [])
    (tmp_path / "events-0.jsonl").write_text('{"rid":"a"}\n' * 2)
    with pytest.raises(ValueError, match="duplicate"):
        analyze(tmp_path, [])


def test_short_trace_reconstruction(tmp_path):
    import json
    from pipeline_report import report

    row = dict(rid="x", send=2, ttft=1, e2e=5)
    req = dict(arrival=2.1, admitted=2.9, retired=7, output=3)
    (tmp_path / "d.json").write_text(
        json.dumps(dict(requests_detail=[row], through_release_s=5, http_s=5, ranks=[]))
    )
    (tmp_path / "d.jsonl").write_text(json.dumps(dict(itls=[[3, 1]])))
    r = report(tmp_path, "d", [], dict(x=req), trace=True)
    assert r["requests"][0]["gap"] == [1, 4]
    assert (tmp_path / "d.trace.json.gz").is_file()


def test_fifo_producer_consumer():
    from pipeline_report import dispatch_gaps

    a, b = dict(rids=["a"]), dict(rids=["b"])
    spans = [
        ("forward", 1, 2, a),
        ("forward", 2, 5, b),
        ("result", 5, 6, a),
        ("result", 6, 7, b),
    ]
    assert list(dispatch_gaps(spans))[0][1:3] == (2, 5)
    with pytest.raises(ValueError):
        list(dispatch_gaps(spans[:2] + spans[3:]))


def test_pairing_rejects_workload_and_volume_drift():
    from pipeline_compare import compare

    x = dict(
        label="D1",
        offset=7,
        requests_detail=[dict(rid="x", output="a")],
        ranks=[dict(io=dict(cpu_read_bytes=1, gpu_read_bytes=2), unique_bytes=3)],
    )
    assert compare(x, dict(x, requests_detail=[dict(rid="x", output="b")]))[
        "text_mismatch_indices"
    ] == [1]
    with pytest.raises(ValueError):
        compare(x, dict(x, offset=8))
    with pytest.raises(ValueError):
        compare(x, dict(x, ranks=[dict(x["ranks"][0], unique_bytes=4)]))


def test_diagnostic_clips_nested_waits_and_separates_consumption():
    from pipeline_stalls import details

    a = dict(rids=["old"], mode="DECODE")
    b = dict(rids=["cold"], mode="EXTEND")
    s = [
        ("forward", 0, 1, a),
        ("forward", 2, 5, b),
        ("join", 2, 4, {}),
        ("transfer_wait", 3, 4, {}),
        ("result", 5, 6, a),
        ("result", 6, 7, b),
    ]
    r = details(s, "old", "cold", 1, 5)
    assert (
        r["own_forward"],
        r["new_extend"],
        r["wait_for_result_processing"],
        r["wait"],
    ) == (0, 3, 4, 2)


def test_windows_do_not_count_peer_io_or_repeat_arms():
    from pipeline_windows import audit_windows

    arms = [
        dict(
            event="arm",
            rid="x",
            start=layer,
            begin=1,
            end=2,
            generation=3,
            step=1,
            gpu=0,
            cpu=50,
        )
        for layer in [0, 4]
    ]
    decode = dict(event="forward", mode="DECODE", begin=2, end=3, rids=["old"])
    extend = dict(decode, mode="EXTEND", begin=3, end=4, rids=["x"])
    read = dict(
        operation="read",
        done_monotonic_ns=2800000000,
        io_elapsed_ms=1000,
        transferred_bytes=100,
    )
    rows = [dict(rid="x")]
    with pytest.raises(ValueError, match="unauthorized"):
        audit_windows(arms + [decode, extend], rows, [read])
    decision = dict(
        event="decision",
        rid="x",
        generation=3,
        old="old",
        decision="hold",
        cost=0.5,
        remaining=1,
        at=2,
    )
    resume = dict(event="resume", rid="x", decision="resume", at=3)
    result = audit_windows(arms + [decision, decode, resume, extend], rows, [read])[0]
    assert result["read_decode_s"] == pytest.approx(0.8)
    assert (
        audit_windows(arms + [dict(extend, rids=["x", "y"])], rows, [read])[0][
            "physical_window_count"
        ]
        is None
    )
    with pytest.raises(ValueError):
        audit_windows(arms + arms + [extend], rows, [read])


def test_held_batch_visible_to_abort_and_idle():
    from pipeline_observe import install_hold_hooks
    from types import SimpleNamespace as NS

    class Scheduler:
        def is_fully_idle(self, for_health_check=False):
            return True

        def collect_inflight_reqs(self):
            return {"a"}

    install_hold_hooks(Scheduler)
    scheduler = Scheduler()
    assert scheduler.is_fully_idle()
    pipe = NS(held=(NS(reqs=["b"]), ()))
    scheduler.tree_cache = NS(granulekv_sparse=NS(restore_pipeline=pipe))
    assert not scheduler.is_fully_idle(for_health_check=True)
    assert scheduler.collect_inflight_reqs() == {"a", "b"}
    pipe.held = None
    assert scheduler.is_fully_idle() and scheduler.collect_inflight_reqs() == {"a"}


def test_consecutive_gaps():
    from pipeline_compare import burst

    assert burst([5, 1, 1, 4, 3]) == 8
    with pytest.raises(ValueError):
        burst([2])


def test_freeze_needs_both_scheduler_receipts(tmp_path, monkeypatch):
    import json
    import pipeline_gc as gc
    from types import SimpleNamespace

    calls = []
    engine = SimpleNamespace(freeze_gc=lambda: calls.append("freeze"))
    monkeypatch.setattr(gc, "sleep", lambda _: None)

    def report(action, label):
        calls.append(action)
        for rank in range(2):
            (tmp_path / f"{label}.json.rank-{rank}.json.gc").write_text(
                json.dumps(
                    dict(
                        pid=rank,
                        enabled=True,
                        frozen=123,
                        ack=1 if rank == 0 or len(calls) > 3 else None,
                    )
                )
            )

    gc.freeze_after_warmup(engine, report, tmp_path)
    assert calls == ["cold", "freeze", "status", "status"]


def test_gen2_probe_reports_only_new_intervals(tmp_path):
    import json
    from pipeline_gc import GCProbe

    p = GCProbe()
    for g in range(3):
        for phase in ("start", "stop"):
            p.observe(phase, {"generation": g})
    for n in [1, 0]:
        p.report(tmp_path / "r")
        data = json.loads((tmp_path / "r.gc").read_text())
        assert len(data["gen2"]) == n and data["rss"] > 0


def test_early_receipts_are_paired_by_client_id_not_time():
    from pipeline_windows import audit_reads

    arm = dict(event="arm", rid="r", generation=7, start=0, begin=1, gpu=30, cpu=50)
    read = dict(
        rid="r",
        generation=7,
        layer=0,
        enqueued=1.5,
        submitted=2,
        request_id=123,
        complete=3,
        gpu_ready_at=2.1,
        host_ready_at=2.9,
    )
    done = dict(
        operation="read",
        request_id=123,
        transferred_bytes=80,
        done_monotonic_ns=2800000000,
    )
    audit_reads(dict(reads=[read]), [arm], [done])
    with pytest.raises(ValueError):
        audit_reads(dict(reads=[read]), [arm], [dict(done, transferred_bytes=81)])
    with pytest.raises(ValueError):
        audit_reads(dict(reads=[]), [arm], [done])


def test_controlled_b_identity_and_boundaries():
    from types import SimpleNamespace as NS
    from pipeline_shapes import defer_pair, shape_factory

    for count, boundary in [(0, 31), (2, 30), (4, 28)]:
        prefix = f"check-shape-{count}"
        req = NS(rid=prefix + "-old", output_ids=[0] * (boundary - 1))
        running = NS(reqs=[req])
        scheduler = NS(waiting_queue=[NS(rid=prefix + "-new")])
        assert defer_pair(scheduler, running)
        req.output_ids.append(0)
        assert not defer_pair(scheduler, running)
        req.output_ids.clear()
        scheduler.waiting_queue[0].rid = "high-B-real"
        assert not defer_pair(scheduler, running)

    class Baseline:
        def decide(self, *args):
            return "normal"

    pipeline = shape_factory(Baseline)()
    assert (
        pipeline.decide(None, NS(reqs=scheduler.waiting_queue), running, {}) == "normal"
    )


def test_four_windows_need_a_fresh_second_authorization():
    from pipeline_windows import audit_windows

    arms = [
        dict(
            event="arm",
            rid="x",
            generation=2,
            step=1,
            start=i,
            begin=1,
            end=2,
            gpu=5,
            cpu=20,
        )
        for i in range(0, 16, 4)
    ]
    decision = dict(
        event="decision",
        rid="x",
        generation=2,
        old="o",
        decision="hold",
        cost=0.2,
        remaining=0.6,
        at=2,
    )
    check = dict(decision, event="recheck", at=2.3, remaining=0.3)
    decode = dict(event="forward", mode="DECODE", begin=2.01, end=2.28, rids=["o"])
    second = dict(decode, begin=2.31, end=2.58)
    resume = dict(event="resume", rid="x", decision="resume", at=2.59)
    extend = dict(decode, mode="EXTEND", begin=2.6, end=3, rids=["x"])
    batch = dict(
        operation="read",
        done_monotonic_ns=2580000000,
        io_elapsed_ms=610,
        transferred_bytes=100,
    )

    def run(middle):
        return audit_windows(
            arms + [decision, decode] + middle + [second, resume, extend],
            [dict(rid="x")],
            [batch],
            count=4,
        )[0]

    assert run([check])["decode_steps"] == 2
    for extra in (
        [],
        [dict(check, old="p")],
        [dict(check, remaining=0.1)],
        [check, check],
    ):
        with pytest.raises(ValueError):
            run(extra)


def test_peak_excludes_queued_fourth_and_reclaimed_slot():
    from pipeline_windows import peak_submissions

    reads = [dict(submitted=t, complete=t + 1) for t in (0, 0.1, 0.2, 1.0)]
    assert peak_submissions(reads) == 3
    reads[-1]["submitted"] = 0.9
    assert peak_submissions(reads) == 4
