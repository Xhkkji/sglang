"""CPU checks for the TP2-only replay, independent of model and deployment."""

from types import SimpleNamespace as NS
import pytest
import torch
from agent_growth import Versions, history, segments, PageKey, Placement
from agent_run import bound, budget, replay
from sglang.srt.mem_cache.storage.granulekv.sparse_store import SparseBlockStore


def test_budget_and_footprint():
    for name in ("6/4", "16/32", "20/64"):
        g, h = budget(dict(budget=name, route="mix"))
        a, b = map(int, name.split("/"))
        assert g == a * 2**30 // (16 * 98304) * 16
        assert int(h * 1e9 / (16 * 98304)) + 1 == b * 2**30 // (16 * 98304)
    with pytest.raises(ValueError):
        budget(dict(budget="40/64", route="mix"))
    calls = [list(range(32)), list(range(2048))]
    pages = bound([calls], 4, 2**30)
    with pytest.raises(ValueError, match="scratch"):
        bound([calls], 4, pages * 16 * 98304 - 1)
    with pytest.raises(ValueError, match="changing"):
        bound([calls[::-1]], 4, 2**30)
    assert not Placement("LRU").cpu_pages(4, [2])
    assert Placement("mix").cpu_pages(4, [2]) == (2,)


def test_long_tool_return_and_divergent_last_token():
    ids = list(range(2200))
    assert history(ids, ids[:32]) == 16
    assert history(ids[:32], ids[:31] + [-1] * 10) == 16
    assert history(ids, ids[:15] + [-1] * 100) == 0
    plan = list(segments(ids[:32], ids, 4))
    assert [(len(p), n, end) for p, n, end in plan] == [
        (1056, 1, False),
        (2080, 1, False),
        (2200, 4, True),
    ]
    with pytest.raises(ValueError):
        list(segments(ids, [1] * 50, 1))
    with pytest.raises(ValueError):
        list(segments(ids, [0] * 32768, 4))


def version_fixture():
    store = SparseBlockStore(6)
    v = Versions(store)
    keys = [PageKey("a", str(i)) for i in range(2)]
    seed = [k.storage_key for k in keys]
    store.commit(store.reserve(seed), True)
    store.lookup("seed", seed)
    req = NS(
        rid="ag-2-0-1",
        cache_salt="ag-2",
        extra_key=None,
        origin_input_ids=list(range(48)),
        output_ids=[301],
        granulekv_sparse_prefix_len=32,
        sampling_params=NS(max_new_tokens=1),
    )
    v.seed(req, NS(tokens=32, keys=keys, lease="seed", summaries=None))
    return v, req, seed


def test_abort_retry_isolation_and_pinning():
    v, r, seed = version_fixture()
    store = v.store
    key = PageKey("private", "1")
    private = key.storage_key
    name = "granulekv-tail:committed"
    for rid in ("aborted", "retry"):
        assert store.claim_shared(rid, seed, [private])
        store.commit(store.reserve([private]), True)
        store.promote_claim(rid, private, name)
        if rid == "aborted":
            store.retire_shared(rid)
            assert name not in store.entries and v.match(r)[1] == 32 and not v.events
    p = NS(
        host_ready=True,
        valid_tokens=16,
        pending=None,
        readers=0,
        owners=1,
        dirty=False,
        host_slot=0,
    )
    session = NS(
        _persist_new_full_pages=lambda n: None,
        persisted_pages=3,
        resources=NS(keys={2: key}, rid=rid, gpu=NS(ledgers=[NS(pages={key: p})])),
        tail_tokens=NS(tokens=list(range(48))),
        summaries=torch.zeros(1, 3),
        host=NS(k_buffer=[torch.zeros(16)], v_buffer=[torch.ones(16)]),
    )
    session.tail_tokens.tokens[-1] += 1
    with pytest.raises(RuntimeError, match="resolved"):
        v.stage(r, session)
    session.tail_tokens.tokens[-1] -= 1
    version = v.stage(r, session)
    assert version.keys[-1].storage_key == name
    store.retire_shared(rid)
    assert store.entries[name].pins == 1 and not v.events
    v.publish(r, version)
    assert not v.match(r)
    r.rid = "ag-2-1-2"
    r.origin_input_ids.extend([301, 302])
    assert v.match(r)[1] == 48
    r.origin_input_ids[47] += 1
    assert not v.match(r)
    r.cache_salt = "ag-3"
    with pytest.raises(ValueError):
        v.match(r)
    r.rid = "ag-3-1-2"
    assert not v.match(r)
    v.close()
    assert not store.entries[name].pins
    assert all(store.entries[k].pins == 1 for k in seed)


def test_interleaved_replay(monkeypatch):
    versions = []
    previous = {f"ag-{k}": list(range(32)) for k in range(2)}

    def request(url, ids, rid, salt, n, cancel=False):
        if not cancel:
            length = history(previous[salt], ids)
            previous[salt] = ids + [400] * (n - 1)
            versions.append(
                dict(
                    rid=rid,
                    history=length,
                    tokens=len(previous[salt]) // 16 * 16,
                    output=[400] * n,
                    version=int(rid.split("-")[2]) + 1,
                )
            )
        return dict(rid=rid)

    monkeypatch.setattr("agent_run.stream", request)

    def inspect(action, label):
        return dict(ranks=[dict(versions=versions)] * 2)

    trace = [[list(range(33)), list(range(1100))]] * 2
    timings = replay("", trace, dict(calls=2, cancel=True, output=4), inspect)
    assert [t["session"] for t in timings] == [0, 1, 0, 0, 1, 1]
    assert sum(t["final"] for t in timings) == 4


def test_worker_keeps_tp_super_dispatch(monkeypatch):
    from agent_growth import install
    from sglang.srt.mem_cache.storage.granulekv.multigpu import tp
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.storage.granulekv import sparse_execution

    monkeypatch.setattr(
        sparse_execution, "CompactAttention", sparse_execution.CompactAttention
    )

    cls = tp.TPCoordinator
    for name in (
        "__init__",
        "shared_resource_type",
        "enable_shared",
        "capture_populate",
        "match_request",
        "release",
    ):
        monkeypatch.setattr(cls, name, getattr(cls, name))
    monkeypatch.setattr(
        Scheduler, "granulekv_experiment", Scheduler.granulekv_experiment
    )
    calls = []
    monkeypatch.setattr(
        tp.SparseEngineCoordinator,
        "capture_populate",
        lambda self, req: calls.append("native"),
    )
    monkeypatch.setattr(
        tp.SparseEngineCoordinator, "release", lambda self, req: calls.append("release")
    )
    install("mix")
    assert tp.TPCoordinator is cls
    assert (
        sparse_execution.CompactAttention.keywords["workspace_bytes"] == 512 * 1024**2
    )
    s = cls.__new__(cls)
    s.tp_context = NS(stage=lambda name, fn: fn(), agree=lambda *args: None)
    s.sessions = {}
    s.experiment_phase = "populate"
    s.prefix_catalog = NS(
        logical=NS(
            publish=lambda *args: calls.append("publish"),
            match=lambda *args, **kwargs: (None, 32),
        )
    )
    s.versions = NS(seed=lambda *args: calls.append("seed"))
    r = NS(
        to_finish=None,
        rid="ag-0-0-0",
        extra_key=None,
        cache_salt="ag-0",
        origin_input_ids=list(range(32)),
    )
    s.capture_populate(r)
    s.release(r)
    assert calls == ["native", "publish", "seed", "release"]
