from collections import Counter
from types import SimpleNamespace as NS

import numpy as np
import pytest
from semantic_warmup_online import Experiment
from sglang.srt.mem_cache.storage.granulekv.semantic_cost import DemandCost
from sglang.srt.mem_cache.storage.granulekv.semantic_residual import (
    ResidualPlan,
    ResidualWarmup,
    Revisit,
    residual_order,
)
from sglang.srt.mem_cache.storage.granulekv.semantic_reuse import placement
from sglang.srt.mem_cache.storage.granulekv.semantic_warmup import PrefixBudget
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import Transfer
from test_bounded_cache import read, setup

COST = DemandCost((5.0, 6.0, 7.0, 8.0, 9.0))


def test_skip_pending_and_partial():
    groups = [([35, 49], 3), ([40, 66], 2), ([51, 52, 53], 1)]
    states = {35: "pending", 40: "ready"}
    stats = Counter()
    assert residual_order(
        groups, lambda k: states.get(k, "missing"), COST, 2, stats
    ) == (66,)
    assert stats["late_groups"] == stats["proposed_groups"] == 1
    assert residual_order(
        [([45, 59], 1), ([59, 70], 1)], lambda k: "missing", COST, 3, stats
    ) == (45, 59, 70)


def make_plan():
    x = np.zeros((1, 76), np.float32)
    a = np.zeros((2, 1, 76), bool)
    a[1, 0, [42, 67]] = True
    p = placement(x, x, [a], 0.1, 4, COST, residual=True)
    assert p.groups[0][0][0].tolist() == [42, 67]
    assert np.array_equal(p.rankings, placement(x, x, [a], 0.1, 4, COST).rankings)
    return p


def test_geometry_and_freeze():
    p = make_plan()
    with pytest.raises(ValueError):
        ResidualPlan(0.1, p.rankings, p.quotas, (((np.array([33]), 1),),))
    with pytest.raises(ValueError):
        p.groups[0][0][0][0] = 39


@pytest.mark.parametrize("route", ["E1", "E2", "E3"])
def test_explicit_route(route):
    plan = make_plan()
    experiment = Experiment(dict(batch=128, period=4, cost=COST), None, Counter())
    experiment.reset(dict(route=route, name="D4"), 0)
    pool = NS(limit=20)
    prefetch = NS(manager=NS(history=pool), keys=list(range(76)))
    experiment.attach(prefetch, plan, "doc")
    warm = prefetch.partial
    assert isinstance(warm, ResidualWarmup) and warm.admit == (route != "E1")
    assert (pool.revisit is not None) == (route == "E3")
    warm.confirm(1)
    assert warm.propose(0, lambda p: "ready" if p == 42 else "missing", True, 1) == (
        67,
    )
    assert not warm.refresh
    warm.confirm(4)
    assert not warm.refresh
    warm.confirm(5)
    assert warm.refresh == {0}


def test_admission_and_deadline():
    warm = ResidualWarmup(
        make_plan(),
        PrefixBudget(4, 20),
        4,
        COST,
        admit=True,
        stats=Counter(),
        output=32,
    )
    assert len(warm.propose(0, lambda p: "missing", True, 16, expensive=True)) == 1
    warm.confirm(1)
    warm.layer_us = 0.001
    warm.pump(NS(manager=NS(pending_windows={})), NS(progress=lambda: True, limit=128))
    assert warm.stats["deadline_skips"] == 1


def test_eviction_is_legal():
    layer, pool, keys = setup()
    for k in keys[:2]:
        read(layer, k, Transfer.SSD_CPU)
    advisor = pool.revisit = Revisit()
    for doc, idx in (("A", 0), ("B", 1), ("A", 0)):
        advisor.visit(doc, [keys[idx]], 1, 2)
    assert advisor.gap["A"] == 1
    assert layer.history.victim() == keys[1]
    layer.pages[keys[1]].readers.add(1)
    assert layer.history.victim() == keys[0]
    layer.pages[keys[0]].dirty = True
    assert layer.history.victim() is None


def test_diagnostic_schedule():
    from residual_numeric import question

    assert question("all-ssd-longdep_qa:id-0") == "longdep_qa:id-0"


def test_experiment_pump_and_shared_budget():
    p = make_plan()
    warm = ResidualWarmup(
        p, PrefixBudget(4, 6), 4, COST, admit=False, stats=Counter(), output=32
    )
    warm.cpu_pages(0, range(34, 74))
    pages = {
        i: NS(
            pending=None,
            reservations=set(),
            readers=set(),
            host_ready=False,
            gpu_ready=False,
        )
        for i in range(76)
    }
    pages[42].host_ready = True
    pages[67].pending = object()
    h = NS(lru={}, pool=NS(limit=5))
    producer = NS(
        manager=NS(pending_windows={"forward": True}),
        keys=range(76),
        lease=NS(ledgers=[NS(pages=pages, history=h)]),
    )
    issued = []

    def submit(_, pairs):
        issued.extend(pairs)
        return len(pairs)

    channel = NS(progress=lambda: True, limit=128, submit=submit)
    warm.confirm(1)
    warm.pump(producer, channel)
    assert not issued
    producer.manager.pending_windows.clear()
    warm.pump(producer, channel)
    assert len(issued) == 2 and not set(issued) & {(0, 42), (0, 67)}
    assert warm.stats["late_groups"] == 1
    warm.pump(producer, channel)
    assert len(issued) == 2


def test_truncated_cohort(tmp_path, monkeypatch):
    import json
    import bounded_http

    rows = [dict(doc=i, id=f"q-{i}-{j}") for i in range(12) for j in range(8)]
    monkeypatch.setattr(bounded_http, "cohort", lambda _: rows)
    monkeypatch.setenv("GKV_LIMIT_HTTP", json.dumps([["ssd"], ["all"]]))
    monkeypatch.setenv("GKV_LIMIT_DIAG", "12")
    (tmp_path / "bundle.json").write_text("{}")
    bounded_http.matrix(lambda *a, **k: 0, tmp_path)
    trace = json.loads((tmp_path / "all-all.json").read_text())
    assert len(trace["requests"]) == 12
    assert (
        trace["documents"]
        == len({q["id"].split("-")[1] for q in trace["requests"]})
        == 7
    )


def test_residual_replay_budget():
    from residual_replay import replay

    rng = np.random.default_rng(5)
    h = rng.random((2, 124))
    a = rng.random((32, 2, 124)) < 0.02
    row = replay(h, h, [a], a, COST)
    assert {row[k]["issued"] for k in ("single", "static", "residual")} == {44}
    assert row["residual"]["eliminated"] <= row["oracle"]["eliminated"]


def test_replay_schedule_guard(tmp_path):
    import json
    from residual_numeric import schedule_of

    path = tmp_path / "numeric.jsonl"
    path.write_text((json.dumps(dict(batch=["all-ssd-doc-123"])) + "\n") * 32)
    assert len(schedule_of(path, {"doc-123"})) == 32
    with pytest.raises(ValueError):
        schedule_of(path, {"doc-456"})


def test_noncontiguous_set_can_use_more_than_one_stripe():
    pages = np.arange(34, 74, 2)
    p = ResidualPlan(0.1, np.arange(76)[None, :], (4,), (((pages, 1),),))
    warm = ResidualWarmup(
        p, PrefixBudget(4, 36), 4, COST, admit=False, stats=Counter(), output=32
    )
    warm.confirm(1)
    assert warm.propose(0, lambda _: "missing", False, 32) == tuple(pages)


def test_changed_submissions():
    from residual_pairs import transitions

    # One saved and one introduced at equal total submission count.
    result = transitions({"a": "0f"}, {"a": "87"})
    assert result["eliminated"] == result["introduced"] == 1
    assert result["remaining"] == 3 and result["eliminated_fraction"] == 0.25
    with pytest.raises(ValueError):
        transitions({"a": "03"}, {"b": "03"})
    with pytest.raises(ValueError):
        transitions({"a": "03"}, {"a": "0003"})


def test_pair_checks_actual_reference():
    from residual_pairs import pair

    rank = dict(
        demand={
            phase: dict(batches=1, wait_ns=2, pages=3, small_ns=1)
            for phase in ("extend", "decode")
        }
    )
    d = dict(
        ranks=[rank, rank], maps=[None, None], service={"p50": 5}, outputs={"x": [1]}
    )
    assert pair(d, d, True)["differing_outputs"] == 0
    assert not pair(d, dict(d, outputs={"x": [2]}), True)["eligible"]


def test_mixed_diagnostic_schedule(tmp_path, monkeypatch):
    import json
    import bounded_http

    rows = [dict(doc=i, id=f"q-{i}-{j}") for i in range(12) for j in range(8)]
    monkeypatch.setattr(bounded_http, "cohort", lambda _: rows)
    monkeypatch.setenv("GKV_LIMIT_HTTP", json.dumps([["ssd"], ["mixed"]]))
    monkeypatch.setenv("GKV_LIMIT_DIAG", "24")
    monkeypatch.setenv("GKV_LIMIT_RATE", "0.025")
    (tmp_path / "bundle.json").write_text("{}")
    calls = []
    bounded_http.matrix(lambda *a, **k: calls.append((a, k)), tmp_path)
    data = json.loads((tmp_path / "all-mixed.json").read_text())
    assert data["requests"] == bounded_http.trace(rows, "mixed")[0]["requests"]
    assert calls[0][0][2] == 0.025 and calls[0][1]["n"] == 24


def test_matching_excludes_batch_drift(tmp_path):
    import json
    from residual_numeric import compare

    def capture(name, paired):
        path = tmp_path / name
        records = []
        for step in range(1, 33):
            for batch in [["a", "b"]] if paired else [["a"], ["b"]]:
                records.append(dict(batch=[f"mixed-ssd-{rid}" for rid in batch]))
                for rid in batch:
                    for layer in range(48):
                        row = dict(rid=f"mixed-ssd-{rid}", step=step, layer=layer)
                        records.append(dict(row, mask="same"))
                        if layer in (0, 24, 47):
                            records.append(
                                dict(row, kv="identical", attention="identical")
                            )
                records.append(
                    dict(ids=[[42]] * len(batch), logits=[[0.5]] * len(batch))
                )
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
        return path

    a, b = capture("a", False), capture("b", True)
    assert compare(a, a)["matched_batches"]
    r = compare(a, b)
    assert not r["matched_batches"] and r["requests"]["b"]["batch"] == 1
    assert r["requests"]["b"]["token"] is None
