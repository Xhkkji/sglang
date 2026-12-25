from concurrent.futures import Future
from types import SimpleNamespace as NS

import numpy as np
import pytest
from semantic_warmup_matrix import pressure
from sglang.srt.mem_cache.storage.granulekv.semantic_policy import PagePlan
from sglang.srt.mem_cache.storage.granulekv.semantic_warmup import PrefixBudget, Warmup
from sglang.srt.mem_cache.storage.granulekv.sparse_background import SparseBackground
from sglang.srt.mem_cache.storage.granulekv.sparse_mix_policy import VllmMixPrefetch
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import (
    LayerResidency,
    Owner,
    PageKey,
)


def fixture():
    owner = Owner("a", 1)
    peer = Owner("b", 1)
    ledger = LayerResidency([1, 2])
    f = Future()
    keys = {i: PageKey("n", str(i)) for i in range(76)}
    for i, key in keys.items():
        for o in (owner, peer):
            ledger.acquire(key, o, i, ssd_ready=True)

    def read(rid, reads, events, speculative):
        assert rid == "a" and speculative and all(r.gpu_page is None for r in reads)
        return f

    manager = NS(semantic_background=SparseBackground(32))
    req = NS(owner=owner, step=1, cancelled=False, layers=1, query_tokens=None)
    prefetch = VllmMixPrefetch(
        req,
        NS(closed=False, ledgers=[ledger]),
        NS(read_sparse_async=read),
        keys,
        "a",
        None,
        lambda: None,
        prediction=None,
        mixed_transport=None,
        manager=manager,
    )
    return prefetch, manager.semantic_background, ledger, f, peer


def test_cross_step_shared_join():
    p, ch, l, f, peer = fixture()
    p.begin()
    assert ch.submit(p, [(0, 1), (0, 1)]) == 1
    assert ch.submit(p, [(0, 2)]) == 0
    p.finish_step()
    assert l.source(p.keys[1]) == "wait" and not ch.progress()
    p.request.step += 1
    f.set_result(None)
    other = NS(lease=p.lease, request=NS(owner=peer), manager=p.manager, stats=p.stats)
    VllmMixPrefetch._wait_pending(other, 0, [p.keys[1]])
    assert l.source(p.keys[1]) == "cpu" and not l.tickets
    p.close()
    assert ch.stats["completed"] == 1


@pytest.mark.parametrize("failure", ["epoch", "owner", "slot", "error", "generation"])
def test_unsafe_completion(failure):
    p, ch, l, f, _peer = fixture()
    ch.submit(p, [(0, 1), (0, 2)])
    page = l.pages[p.keys[2]]
    if failure == "epoch":
        page.epoch += 1
    elif failure == "owner":
        page.owners.remove(p.request.owner)
    elif failure == "slot":
        page.host_slot += 1
    elif failure == "generation":
        p.request.owner = Owner("a", 2)
    if failure == "error":
        f.set_exception(RuntimeError("unconfirmed"))
    else:
        f.set_result(None)
    with pytest.raises(RuntimeError):
        ch.progress()
    assert ch.failed and len(l.tickets) == 2 and not l.pages[p.keys[1]].host_ready


def test_cancel_and_budget():
    p, ch, l, f, peer = fixture()
    budget = PrefixBudget(4, 10)
    a = Warmup(PagePlan(0.1, np.arange(76)[None, :]), "D3", budget)
    assert a.cpu_pages(0, range(34, 74)) == (34, 35, 36, 37)
    assert not a.cpu_pages(0, range(34, 74))
    a.pump(p, ch)
    assert ch.current is None
    a.observed(1, 0, [2, 36, 76])
    a.observed(2, 0, [38])
    a.confirm(1)
    assert set(a.feedback) == {2}
    a.pump(p, ch)
    assert budget.submitted == 6
    f.set_result(None)
    p.request.cancelled = True
    p.close()
    l.release_owner(p.request.owner)
    assert l.pages[p.keys[38]].owners == {peer} and not l.tickets
    assert ch.progress() and ch.stats["completed"] == 6


def test_matrix(monkeypatch):
    for k, v in {"POLICY": "P4", "BATCH": "128", "PERIOD": "4"}.items():
        monkeypatch.setenv("GKV_DEMAND_" + k, v)
    log = []

    def sample(name, b, n, *a, **kw):
        log.append((name, b, n))
        return 1 if name == "full" else 2

    result = {}
    pressure(sample, "all", result)
    assert "long_skipped" in result and not any(n == 512 for _, _, n in log)


def test_confirmed_feedback_only():
    plan = Warmup(
        PagePlan(0.1, np.tile(np.arange(76), (2, 1))), "D4", PrefixBudget(8, 40)
    )
    plan.observed(1, 1, [34, 36, 76])
    plan.observed(2, 0, [34, 35, 36])
    plan.confirm(1)
    assert plan.queue == [1, 0]
    plan.confirm(2)
    assert plan.queue == [1, 0]
    plan.confirm(5)
    assert plan.queue == [0, 1]
    with pytest.raises(RuntimeError):
        plan.confirm(4)


def test_quota_reuse_and_deadline():
    from semantic_warmup_replay import Channel

    mask = np.zeros((2, 64), bool)
    channel = Channel(mask, mask.copy(), 32, 1)
    channel.submit(None, [(0, 3), (1, 4)])
    assert not channel.progress()
    assert channel.demand(0, np.array([3]), 100) == 0
    assert channel.stats["joins"] == 1
    assert channel.demand(1, np.array([4]), 1200) == 0
    assert channel.stats["joins"] == 1


def test_unseen_cohort(tmp_path):
    import json

    from loogle_http import metrics
    from semantic_index import digest
    from semantic_warmup_http import prepare

    assert metrics([]) is None
    docs = list(range(12))
    requests = [
        {
            "id": f"shortdep_qa:{i}-{j}",
            "document": i,
            "group": "ABC"[i // 4],
            "token_sha256": str(j),
        }
        for i in docs
        for j in range(12)
    ]
    path = tmp_path / "bundle.json"
    path.write_text(json.dumps({"documents": docs, "requests": requests}))
    from semantic_trace import cohort

    used = {q["id"] for q in cohort(json.loads(path.read_text()))}
    unseen = [
        {"id": q["id"], "sha": q["token_sha256"]}
        for q in requests
        if q["id"] not in used
    ]
    for mode in ("low", "high", "history", "cached"):
        prepare(tmp_path, mode, {"bundle": digest(path), "unseen": unseen})

    def ids(name):
        return {q["id"] for q in json.loads((tmp_path / name).read_text())["requests"]}

    assert len(ids("C-4.json")) == 4 and len(ids("C-32.json")) == 32
    assert len(ids("C-16.json")) == 16 and not ids("C-16.json") & used
    assert ids("C-train.json") <= used


def test_alternate_pressure_pair(monkeypatch):
    import runpy
    from pathlib import Path

    gate = Path(__file__).with_name("run_multigpu_daemon_gate.py")
    for key, val in {
        "GKV_SEMANTIC_GPUS": "0,1",
        "GKV_SEMANTIC": "pressure",
        "GKV_DEMAND_POLICY": "P4",
        "GKV_ARM": "demand",
        "GRANULEKV_TP_MODEL_GATE": "1",
        "GRANULEKV_TP_PERFORMANCE": "1",
        "GRANULEKV_TP_GATE_TOKENS": "131072",
    }.items():
        monkeypatch.setenv(key, val)
    monkeypatch.delenv("GKV_LOOGLE_TASK", raising=False)
    ids = runpy.run_path(str(gate))["GPUS"]
    assert len(set(ids)) == 2
    monkeypatch.setenv("GKV_ARM", "assoc25")
    with pytest.raises(ValueError):
        runpy.run_path(str(gate))
    monkeypatch.setenv("GKV_SEMANTIC_GPUS", "2,3")
    assert set(ids).isdisjoint(runpy.run_path(str(gate))["GPUS"])
