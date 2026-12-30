from collections import Counter
from concurrent.futures import Future
from types import SimpleNamespace as NS

import numpy as np
import pytest

from agent_rolling import Rolling, deadline_room
from agent_run import budget
from test_bounded_cache import setup
from sglang.srt.mem_cache.storage.granulekv.sparse_mixed import MixedSparseTransport
from sglang.srt.mem_cache.storage.granulekv.sparse_placement import FixedLayerPlacement
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import Owner


def session(mode):
    ledgers = []
    for i in range(2):
        ledger, pool, keys = setup()
        ledgers.append(ledger)
    state = NS(owner=Owner("req", 1), step=2, cancelled=False)
    lease = NS(ledgers=ledgers, closed=False)
    admission = NS(
        config=NS(working_set_bound=lambda *a: 1), query_heads=40, max_query_tokens=1024
    )
    study = NS(rolling=mode, output=4, cost=dict(layer=100, io=60, h2d=10), past={})
    a = NS(
        study=study,
        stats=Counter(),
        lease=NS(keys=keys),
        rankings=[np.arange(6)] * 2,
        base=6,
        sid=0,
    )
    r = Rolling(a)
    r.candidates = lambda s, layer: [0]
    future = Future()
    mixed = MixedSparseTransport(
        state,
        lease,
        NS(read_sparse_async=lambda *a, **k: future),
        FixedLayerPlacement({0, 1}),
        None,
        lambda: None,
    )
    s = NS(
        resources=NS(gpu=lease, manager=NS(admission=admission), rid="r"),
        prefetch=NS(partial=a),
        state=state,
        mixed_transport=mixed,
    )
    return r, s, future


def test_pending_reuse_and_gpu_completion_before_cpu():
    r, s, f = session("deadline")
    r.issue(s, 0)
    r.issue(s, 0)
    assert r.stats["rolling_gpu"] == r.stats["rolling_cpu"] == 1
    assert r.stats["rolling_busy"] == 1 and r.stats["rolling_submissions"] == 1
    f.gpu_ready = True
    r.consume(s, 0, NS(history=[0]))
    assert not r.reserved and r.active
    assert not s.resources.gpu.ledgers[1].pages[r.a.lease.keys[0]].host_ready
    f.set_result(True)
    r.consume(s, 1, NS(history=[0]))
    r.finish()
    assert r.stats["rolling_hit"] == 2
    assert all(
        not ledger.tickets and not ledger.reservations
        for ledger in s.resources.gpu.ledgers
    )


@pytest.mark.parametrize("reason", ["failure", "generation", "cancel"])
def test_unknown_completion_pins_slots(reason):
    r, s, f = session("deadline")
    r.issue(s, 0)
    if reason == "failure":
        f.set_exception(TimeoutError())
    else:
        f.set_result(True)
        if reason == "generation":
            s.state.step += 1
        else:
            s.state.cancelled = True
    with pytest.raises((RuntimeError, TimeoutError)):
        r.progress(wait=True)
    assert r.reserved and r.active
    with pytest.raises(RuntimeError):
        r.finish()


def test_do_not_steal_working_set():
    assert not deadline_room(NS(free=[0]), 1, True)
    assert not deadline_room(NS(free=[0, 1]), 1, False)
    assert deadline_room(NS(free=[0, 1]), 1, True) == 1
    r, s, f = session("serial")
    r.issue(s, 0)
    assert r.stats["rolling_cpu"] == 1 and not r.reserved
    f.set_result(True)
    r.progress()
    r.finish()
    assert r.initial(0, 60, 50) == 45
    with pytest.raises(RuntimeError):
        r.initial(0, 60, 50)


def test_reject_invalid_modes():
    args = dict(
        budget="16/32",
        route="historical",
        cpu_ratio=0.25,
        residual="pair",
        output=4,
        calls=2,
        measure_access=True,
        ssd_pool="ssd49-489",
    )
    budget(args)
    for change in [
        dict(output=512),
        dict(route="previous"),
        dict(trace_access=True),
        dict(cpu_ratio=0.5),
    ]:
        with pytest.raises(RuntimeError):
            budget(args | change)
