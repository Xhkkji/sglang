"""Two-window ownership and nonblocking readiness. No performance simulation."""

from concurrent.futures import Future
from types import SimpleNamespace as NS

import pytest

from sglang.srt.mem_cache.storage.granulekv.multigpu.pipeline import (
    arm_prefix,
    EarlyRestore,
)
from sglang.srt.mem_cache.storage.granulekv.sparse_mix_policy import VllmMixPrefetch
from sglang.srt.mem_cache.storage.granulekv.sparse_mixed import MixedSparseTransport
from sglang.srt.mem_cache.storage.granulekv.sparse_placement import FixedLayerPlacement
from sglang.srt.mem_cache.storage.granulekv.sparse_policy import SparseConfig
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import (
    LayerResidency,
    Owner,
    PageKey,
)


def session(layers=12):
    state = NS(
        owner=Owner("x", 2),
        step=1,
        layers=layers,
        query_tokens=3,
        history_tokens=48,
        cancelled=False,
    )
    keys = {i: PageKey("a", str(i)) for i in range(3)}
    lease = NS(closed=False, ledgers=[LayerResidency(range(6)) for _ in range(layers)])
    for ldg in lease.ledgers:
        for i, key in keys.items():
            ldg.acquire(key, state.owner, i, host_ready=False, ssd_ready=True)
    pending = []

    def read(rid, reads, events, *, speculative):
        assert speculative and len(reads) == 12
        pending.append(Future())
        return pending[-1]

    rt = NS(gpu=NS(layer_bytes=[32768] * layers), read_sparse_async=read)
    transport = MixedSparseTransport(
        state,
        lease,
        rt,
        FixedLayerPlacement(frozenset(range(layers))),
        None,
        lambda: None,
    )
    pf = VllmMixPrefetch(
        state,
        lease,
        rt,
        keys,
        "x",
        SparseConfig(),
        None,
        prediction=lambda *a: (0,),
        mixed_transport=transport,
        manager=NS(),
    )
    pf.begin()
    return NS(state=state, prefetch=pf), pending


def test_arm_deduplicate_and_readonly():
    s, pending = session()
    a, b = arm_prefix(s)
    pf = s.prefetch
    pf._arm(0)
    pf._arm(4)
    assert len(pending) == 2 and (a.gpu_bytes, b.cpu_bytes) == (4 * 32768, 8 * 32768)
    assert list(pf.windows) == [0, 4]
    pending[0].gpu_ready = True
    state = a.snapshot(pf)
    assert state.gpu_ready and not state.host_ready and not state.done
    pending[0].set_result(True)
    assert a.snapshot(pf).done and not pf.windows[0].completed
    assert len(pf.lease.ledgers[0].tickets) == 3
    pending[1].set_exception(RuntimeError("IO"))
    assert b.snapshot(pf).failed and not b.snapshot(pf).gpu_ready
    s.state.owner = Owner("x", 3)
    with pytest.raises(RuntimeError, match="stale"):
        a.snapshot(pf)


def test_early_restore_identity_and_cancel():
    s, pending = session()
    c = NS(
        tp_context=NS(stage=lambda label, action: action()),
        requests={},
        sessions={"x": s},
    )
    req = NS(rid="x", granulekv_sparse_owner=c)
    batch = NS(reqs=[req])
    pipe = EarlyRestore()
    with pytest.raises(RuntimeError, match="admission"):
        pipe.prepare(c, batch, None)
    c.requests["x"] = req
    assert pipe.prepare(c, batch, None) == (batch, None)
    assert len(pipe.events) == len(pending) == 2
    s.state.cancelled = True
    with pytest.raises(RuntimeError, match="invalid restore"):
        arm_prefix(s)


def test_four_windows_keep_leases_and_deduplicate_consumer():
    s, pending = session(16)
    windows = arm_prefix(s, 4)
    assert [x.window.plan.start for x in windows] == [0, 4, 8, 12]
    for start in range(0, 16, 4):
        s.prefetch._arm(start)
    assert len(pending) == 4 and len(s.prefetch.manager.pending_windows) == 4
    assert all(not w.snapshot(s.prefetch).done for w in windows)
    with pytest.raises(RuntimeError):
        arm_prefix(s, 5)
