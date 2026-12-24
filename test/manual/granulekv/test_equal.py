from collections import Counter
from types import SimpleNamespace as NS
import numpy as np
import pytest
from bounded_http import trace
from equal_replay import isolated
from semantic_warmup_online import Experiment
from sglang.srt.mem_cache.storage.granulekv.semantic_equal import (
    allowance,
    propose_groups,
)
from sglang.srt.mem_cache.storage.granulekv.semantic_residual import (
    FastRevisit,
    Revisit,
)
from sglang.srt.mem_cache.storage.granulekv.semantic_reuse import placement
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import Transfer
from test_bounded_cache import read, setup
from test_residual import COST, make_plan


def test_allowance_and_same_stripes():
    assert allowance(10, 25, 50, 0, 0, 32) == 10
    assert allowance(10, 25, 50, 0, 29, 32) == 25
    assert allowance(10, 25, 50, 1, 29, 32) == 50
    assert allowance(10, 25, 50, 7, 29, 32) == 50
    for cap in (25, 50):
        a = isolated(
            [list(range(34, 74))], [[([72], 2)]], np.zeros((32, 1, 76), bool), cap, COST
        )
        assert {v["issued"] for v in a.values()} == {40 * cap // 100}
        assert a["F2"]["proposed_groups"] > 0


def test_short_trace(monkeypatch):
    import loogle_data

    rows = [
        dict(doc=i, document=str(i), id=f"q{i}-{j}")
        for i in range(12)
        for j in range(8)
    ]
    monkeypatch.setattr(
        loogle_data, "documents", lambda: {str(i): i + 1 for i in range(12)}
    )
    for kind, n in [("short8", 4), ("wide16", 12)]:
        schedule, count = trace(rows, kind)
        assert count == n
        assert [r["id"] for r in schedule["requests"]] == [
            f"q{11 - i}-0" for i in range(n)
        ] + [f"q{11 - i}-1" for i in range(4)]


def test_no_stale_or_partial_proposal():
    groups = [([34, 35, 36, 37], 2), ([45, 46], 2)]
    status = {34: "ready", 35: "ready", 36: "ready"}

    def lookup(p):
        return status.get(p, "missing")

    assert propose_groups("F0", groups, lookup, COST, 2, Counter())[0] == ()
    assert propose_groups("F1", groups, lookup, COST, 2, Counter())[0] == (45, 46)
    assert propose_groups("F2", groups, lookup, COST, 2, Counter())[0] == (37,)
    status[37] = "pending"
    assert propose_groups("F2", groups, lookup, COST, 2, Counter())[0] == (45, 46)
    assert not propose_groups("F2", groups, lookup, COST, 1, Counter())[0]


def test_common_seed_ignores_group_promotion():
    a = np.zeros((1, 76), np.float32)
    obs = np.zeros((2, 1, 76), bool)
    obs[0, 0, [35, 59]] = True
    p = placement(a, a, [obs], 0.1, 2, COST)
    g = placement(a, a, [obs], 0.1, 4, COST, residual=True, common_seed=True)
    assert np.array_equal(p.rankings, g.rankings) and g.groups[0]


@pytest.mark.parametrize("route", ["F0", "F1", "F2"])
def test_shared_credit_and_submission(route):
    p = make_plan()
    exp = Experiment(dict(batch=128, period=4, cost=COST), None, Counter())
    exp.reset(dict(route=route, name="D4"), 0)
    ledger = NS(
        pages={
            k: NS(
                pending=None,
                readers=0,
                reservations=0,
                host_ready=False,
                gpu_ready=False,
            )
            for k in range(76)
        }
    )
    mgr = NS(history=NS(), pending_windows={})
    channel = NS(progress=lambda: True, limit=128)

    def send(a, pairs):
        channel.current = (
            None,
            None,
            None,
            [(layer, ledger, NS(key=k)) for layer, k in pairs],
        )
        for _, k in pairs:
            ledger.pages[k].host_ready = True
        return len(pairs)

    channel.submit = send
    for i, prior in enumerate([0, 0, 1]):
        a = NS(
            manager=mgr,
            rid=str(i),
            request=NS(owner=NS(request=str(i))),
            keys=list(range(76)),
            lease=NS(ledgers=[ledger]),
        )
        exp.attach(a, p, "shared", prior)
        warm = a.partial
        for t in range(1, 32):
            warm.confirm(t)
            warm.pump(a, channel)
            warm.before_demand(a, 0, [42, 67])
        exp.retire(str(i))
        assert warm.budget.submitted == (6 if not prior else 16)
    assert exp.records["1"]["periods"][-1]["batches"] == []
    assert (
        exp.records["2"]["counts"]["timely_groups"]
        <= exp.records["2"]["counts"]["submitted_groups"]
    )


def test_scoring_and_stale_probe():
    layer, pool, k = setup(2)
    for key in k[:2]:
        read(layer, key, Transfer.SSD_CPU)
    ref, fast = Revisit(), FastRevisit()
    for doc, keys in [(1, k), (2, k[1:]), (1, k)]:
        for a in (ref, fast):
            a.visit(doc, keys, len(keys), pool.limit)
        for key in k:
            for uses in range(5):
                assert ref.value(key, uses) == fast.value(key, uses)
    pool.revisit = fast
    old = fast.probe(layer.history)
    layer.pages[old].readers = 1
    assert fast.take(layer.history) is None
    layer.pages[old].readers = 0
    key = fast.probe(layer.history)
    assert pool.stats["reused_probes"] == 0
    read(layer, k[2], Transfer.SSD_CPU)
    assert pool.stats["reused_probes"] == 1 and layer.pages[key].host_slot is None


def test_read_ledger():
    from equal_audit import ledger

    record = dict(
        prior=1,
        start=100,
        end=68,
        target=100,
        counts={},
        cpu_batches=[32],
        periods=[dict(step=1, ceiling=32, batches=[32])],
    )
    obs = dict(
        periods={"short8-F0-r": record},
        stats=dict(background_pages=32, background_batches=1),
        demand_map={"r": "00"},
    )
    schedule, _ = ledger(obs, dict(cpu_read_bytes=32 * 32768))
    assert schedule["r"][2] == [(1, 32, [32])]
    with pytest.raises(ValueError):
        ledger(obs, dict(cpu_read_bytes=31 * 32768))
    record["counts"]["timely_groups"] = 1
    with pytest.raises(ValueError):
        ledger(obs, dict(cpu_read_bytes=32 * 32768))


def test_eager_counterfactual_is_causal():
    from equal_eager import compare

    plan = make_plan()
    steps = np.zeros((32, 1, 76), bool)
    steps[1, 0, 42] = True
    result = compare(plan, steps, COST)
    assert result["E0"]["issued"] == result["E1"]["issued"] == 20
