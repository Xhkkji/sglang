"""CPU-only checks for the explicit semantic research path."""

import runpy
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
from semantic_http import Online, prior_plan
from semantic_replay import checked, evaluate, first_use
from sglang.srt.mem_cache.storage.granulekv.semantic_policy import (
    PagePlan,
    cluster,
    complete_groups,
    distinct,
    graph,
    percentile,
    propagate,
)


def test_semantic_pair_is_explicit():
    m = runpy.run_path(
        str(Path(__file__).resolve().parents[3] / "scripts/cache_deployment.py")
    )
    for flag in (True, False):
        m["check_pair"](m["SEMANTIC"], m["SEMANTIC"], confidence=flag)
        with pytest.raises(RuntimeError):
            m["check_pair"](m["SEMANTIC"], "main", confidence=flag)


def test_agent_pair_is_exact_and_does_not_enable_confidence():
    deployment = runpy.run_path(
        str(Path(__file__).resolve().parents[3] / "scripts/cache_deployment.py")
    )
    check = deployment["check_pair"]
    branch = "xhk/GranuleKV-sglang-agent-workloads"
    check(branch, branch)
    with pytest.raises(RuntimeError):
        check(branch, branch, confidence=True)
    for other in ("main", deployment["DEV"], deployment["SEMANTIC"], branch + "-test"):
        for pair in ((other, branch), (branch, other)):
            with pytest.raises(RuntimeError):
                check(*pair)
    for flag in (True, False):
        check(deployment["DEV"], deployment["DEV"], confidence=flag)
        check(deployment["COLLAB"], "main", confidence=flag)


def test_logical_clusters():
    x = np.random.default_rng(2).normal(size=(51, 64))
    a, c, rev, b = cluster(x, 16)
    assert len(c) == 4 and b[-1] == len(x)
    for i in range(len(c)):
        assert np.array_equal(rev[b[i] : b[i + 1]], np.flatnonzero(a == i))
    assert np.array_equal(a, cluster(x, 16)[0])
    assert np.all(percentile(np.ones(5)) == 0)


def test_graph_minimum_evidence_and_propagation():
    rows = np.array([[1, 1, 0, 1], [1, 1, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]], bool)
    e, w = graph(rows, 4, block=1)
    assert e[0, 0] == 1 and e[1, 0] == 0 and w[0, 0] == pytest.approx(2 / 3)
    assert not w[2:].any() and not w[:, 1:].any()
    assert propagate(np.array([1.0, 0, 0, 0]), e, w)[1] == pytest.approx(2 / 3)
    assert not graph(rows[:1])[1].any()
    assert np.array_equal(distinct(rows[:1]), rows[:1])
    assert np.array_equal(distinct(rows), rows[1:])


def test_plan():
    p = PagePlan(0.5, np.array([[4, 3, 2, 1, 0]]))
    assert p.cpu_pages(0, (0, 1, 3, 4)) == (3, 4)
    assert p.cpu_pages(0, ()) == ()
    with pytest.raises(ValueError):
        p.rankings[0, 0] = 1
    with pytest.raises(ValueError):
        PagePlan(0.1, np.array([[1, 1]]))
    with pytest.raises(ValueError):
        PagePlan(1.1, np.array([[0]]))


def test_group_cost():
    groups = np.array([[1, 1, 1, 0], [0, 0, 0, 1]], bool)
    r = complete_groups(
        np.array([1.0, 1.0, 1.0, 0.9]), groups, 1, np.ones(4, bool), 100, 1
    )
    assert r[0] == 3
    a = groups[:, None, :]
    out = evaluate(first_use(a), a, r[None, :], 1)
    assert out["batches"] == 1 and out["pages"] == 3


def test_release_only():
    obj = Online.__new__(Online)
    obj.active = {}
    obj.history = {1: []}
    for name, length, why in [
        ("cancel", 32, "abort"),
        ("short", 2, "length"),
        ("completed", 32, "length"),
    ]:
        obj.active[name] = (1, np.ones((32, 2, 70), bool))
        obj.complete(
            NS(
                rid=name,
                output_ids=[0] * length,
                finished_reason=NS(to_json=lambda why=why: {"type": why}),
            )
        )
    assert not obj.active and len(obj.history[1]) == 1
    assert not obj.history[1][0][:, :, :2].any()
    h = np.zeros((2, 70), np.float32)
    p = prior_plan(h, h, np.zeros(70), [], 0.25, "assoc")
    assert p.cpu_pages(0, range(34, 68)) == tuple(range(34, 42))


def test_tp_trace_rejects_wrong_union(tmp_path):
    actual = np.array([[1, 1, 0, 0]], np.uint8)

    def save(r, local):
        np.savez(
            tmp_path / f"sem-0-{r}.npz",
            actual=np.packbits(actual, axis=1),
            local=np.packbits(np.asarray([local], dtype=np.uint8), axis=1),
            counts=[[0, 64, 1, 0, 1, 1, 0, 1]],
            k=np.ones((1, 1, 4)),
        )

    save(0, [1, 0, 0, 0])
    save(1, [0, 1, 0, 0])
    a, k = checked(tmp_path, 0, 4, layers=1, steps=1)
    assert a.shape == (1, 1, 4) and k.shape == (1, 1, 4)
    save(1, [1, 0, 0, 0])
    with pytest.raises(AssertionError):
        checked(tmp_path, 0, 4, layers=1, steps=1)


def test_shared_plan_only_rank_zero_scores():
    obj = Online.__new__(Online)
    obj.trial = {"name": "assoc25", "ratio": 0.25}
    obj.decisions = {"request": 0}
    record = NS(lease="corpus:gen:0")
    packets = []

    def broadcast(value, src):
        assert src == 0
        if value is not None:
            packets.append(value)
        return packets[0]

    context = NS(rank=0, group=NS(broadcast_object=broadcast))
    obj.plan = lambda *_: PagePlan(0.25, np.array([[0, 2, 1]]))
    leader = obj.shared(context, "request", record, 48)
    context.rank = 1
    obj.plan = None
    peer = obj.shared(context, "request", record, 48)
    assert np.array_equal(leader.rankings, peer.rankings)
    with pytest.raises(RuntimeError):
        obj.shared(context, "other", record, 48)


def test_tp1_geometry():
    import torch
    from semantic_tp1 import build

    keys = torch.randn((1024, 4, 128), generator=torch.Generator().manual_seed(0))
    k = keys.view(64, 16, 4, 128)
    env = torch.stack([k.amin(1), k.amax(1)], dim=1)
    pool = NS(get_kv_buffer=lambda layer: (keys, None))
    plan = build({0: torch.ones(16, 28, 128)}, [env], pool, torch.arange(1024), 992)
    assert plan.rankings.shape == (1, 63)
    assert len(plan.cpu_pages(0, range(34, 61))) == 6
