from types import SimpleNamespace as NS

import pytest

from sglang.srt.mem_cache.storage.granulekv.multigpu.bubble import (
    BubbleRestore,
    Opportunity,
    choose,
    estimate,
)


def test_tp_local_fast_rank_cannot_decide():
    good = Opportunity(True, 0.4, 0.3, "estimate")
    assert choose([good, good])
    for other in (
        Opportunity(True, 0.25, 0.19, "estimate"),
        Opportunity(False, 0.4, 0.2, "cancel"),
    ):
        assert not choose([good, other])
    assert not choose([good])


def test_real_pending_windows_only():
    s = NS(
        gpu_bytes=4718592,
        cpu_bytes=250740736,
        done=False,
        host_ready=False,
        failed=False,
        queued_at=1,
    )

    def fits(samples=(0.31,) * 5, now=1.08, mode=32):
        return choose([estimate([s, s], samples, now, mode)] * 2)

    assert fits()
    assert not fits(mode=128) and not fits(mode=16) and not fits(now=1.35)
    assert not fits((0.1, 0.1))
    s.cpu_bytes //= 2
    assert not fits()
    s.host_ready = True
    assert not fits((0.001,) * 5)
    s.failed = True
    with pytest.raises(RuntimeError):
        fits()


def setup():
    pipe = BubbleRestore()
    ctx = NS(
        stage=lambda name, fn: fn(),
        agree=lambda name, v: v,
        gather=lambda name, v: [v, v],
    )
    owner = NS(generation=4)
    c = NS(
        tp_context=ctx,
        sessions={
            "new": NS(prefetch=object(), resources=NS(owner=owner, closed=False))
        },
    )
    req = NS(rid="new", granulekv_sparse_owner=c, to_finish=None)
    c.requests = {"new": req}
    batch = NS(reqs=[req])
    running = NS(reqs=[NS(rid="old")])
    refs = [NS(owner=owner, snapshot=lambda p: NS(failed=False))]
    pipe._offer = lambda *a: Opportunity(True, 0.5, 0.3, "estimate")
    assert pipe.decide(c, batch, running, {"new": refs}) == (None, running)
    return pipe, c, batch, running


def test_resume_exactly_once_no_readmission():
    pipe, c, batch, running = setup()
    with pytest.raises(RuntimeError):
        pipe.decide(c, batch, running, {})
    assert pipe.resume(c, None, running) == (batch, running)
    assert pipe.held is None
    assert [e["decision"] for e in pipe.events] == ["hold", "resume"]


def test_lost_lease_stays_quarantined():
    pipe, c, batch, running = setup()
    c.sessions["new"].resources.closed = True
    with pytest.raises(RuntimeError):
        pipe.resume(c, None, running)
    assert pipe.held[0] is batch


def test_peer_early_retire_requires_completion_before_release():
    pipe, c, batch, running = setup()
    order = []
    p = NS(lease=NS(ledgers=[NS(release_working_set=lambda n: order.append(n))]))
    c.sessions["new"].prefetch = p
    pipe.held[1][0].window = NS(reservations={0: 42})

    def fail(window):
        raise TimeoutError()

    p._complete = fail
    with pytest.raises(TimeoutError):
        pipe.before_release(c, running.reqs[0])
    assert not order and pipe.held is not None
    p._complete = lambda window: order.append("complete")
    pipe.before_release(c, running.reqs[0])
    assert order == ["complete", 42] and pipe.held[1][0].window.reservations == {}
    pipe.before_release(c, batch.reqs[0])
    assert pipe.held is None


def test_held_cancel_retires_before_reply(monkeypatch):
    from sglang.srt.managers import scheduler

    pipe, c, batch, running = setup()
    req = batch.reqs[0]
    req.to_finish = object()
    monkeypatch.setattr(scheduler, "_make_abort_req", lambda r: r.rid)
    order = []

    def retire(r):
        assert r is req
        pipe.before_release(c, r)
        order.append("retired")

    c.release = retire
    channels = NS(send_to_tokenizer=NS(send_output=lambda msg, r: order.append(msg)))
    assert pipe.resume(c, NS(ipc_channels=channels), running) == (None, running)
    assert pipe.held is None and order == ["retired", "new"]


def test_failed_resume_does_not_run_or_publish():
    pipe, c, batch, running = setup()
    pipe.held[1][0].snapshot = lambda p: NS(failed=True)
    with pytest.raises(RuntimeError, match="failed IO"):
        pipe.resume(c, None, running)
    assert pipe.held[0] is batch


def test_second_step_rechecks_and_third_is_impossible():
    pipe, c, batch, running = setup()
    pipe.max_steps = 2
    assert pipe.resume(c, None, running) == (None, running)
    assert pipe.held_steps == 2
    assert pipe.resume(c, None, running) == (batch, running)
    assert [x["event"] for x in pipe.events] == ["decision", "recheck", "resume"]
    assert pipe.held is None


@pytest.mark.parametrize("change", ["cost", "lost_peer", "io", "finished"])
def test_second_offer_never_reuses_first(change):
    pipe, c, batch, running = setup()
    pipe.max_steps = 2
    if change == "cost":
        pipe._offer = lambda *a: Opportunity(True, 0.01, 0.3, "short")
    elif change == "lost_peer":
        running.reqs = [NS(rid="old")]  # A reused RID must not inherit permission.
    elif change == "finished":
        running.reqs = []
    else:
        pipe.held[1][0].snapshot = lambda p: NS(failed=True)
        with pytest.raises(RuntimeError):
            pipe.resume(c, None, running)
        assert pipe.held is not None
        return
    assert pipe.resume(c, None, running) == (batch, running)
    assert pipe.held is None


@pytest.mark.parametrize("held_steps", [1, 2])
def test_cancel_while_held_releases_once(monkeypatch, held_steps):
    from sglang.srt.managers import scheduler

    pipe, c, batch, running = setup()
    pipe.max_steps = 2
    if held_steps == 2:
        assert pipe.resume(c, None, running) == (None, running)
    assert pipe.held_steps == held_steps
    req = batch.reqs[0]
    req.to_finish = object()
    pipe._offer = lambda *args: pytest.fail("offered Decode after cancellation")
    monkeypatch.setattr(scheduler, "_make_abort_req", lambda r: r.rid)
    released = []
    c.release = lambda r: released.append(r.rid)
    sender = NS(send_output=lambda msg, r: released.append("reply"))
    assert pipe.resume(c, NS(ipc_channels=NS(send_to_tokenizer=sender)), running) == (
        None,
        running,
    )
    assert released == ["new", "reply"] and pipe.held is None
    assert pipe.held_peer is None
    assert pipe.events[-1]["decision"] == "cancel"


def test_only_v6_speculation_yields_last_slot():
    from sglang.srt.mem_cache.storage.granulekv.runtime import GranuleKVRuntime

    runtime = NS()
    client = NS(available_request_slots=1)
    assert not GranuleKVRuntime._defer_speculation(runtime, client)
    runtime.reserve_demand_slot = True
    assert GranuleKVRuntime._defer_speculation(runtime, client)
    client.available_request_slots = 2
    assert not GranuleKVRuntime._defer_speculation(runtime, client)
