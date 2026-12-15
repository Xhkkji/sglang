from collections import deque
from types import SimpleNamespace as NS

import pytest

from sglang.srt.mem_cache.storage.granulekv.sparse_delivery import deliver_terminal


def setup_pair():
    c = NS(
        requests={},
        overlap_enabled=True,
        experiment_phase="cold",
        resources=NS(host_indices={}),
        match_request=lambda r: (NS(keys=["page"]), 16),
    )
    old = NS(
        rid="old",
        finished=lambda: False,
        output_ids=[1] * 31,
        sampling_params=NS(max_new_tokens=32),
        granulekv_sparse_owner=c,
        to_finish=None,
        is_retracted=False,
        grammar=None,
    )
    c.requests[old.rid] = old
    waiting = NS(rid="next", to_finish=None)
    batch = NS(
        reqs=[old],
        forward_mode=NS(is_decode=lambda: True),
        spec_algorithm=NS(is_none=lambda: True),
    )
    received = []
    schedule = NS(
        tree_cache=NS(granulekv_sparse=c),
        waiting_queue=[waiting],
        last_batch=batch,
        result_queue=deque([(batch, 1)]),
        process_batch_result=lambda b, item: received.append(item),
    )
    running = NS(
        reqs=[old], filter_batch=lambda: received.append("retired"), batch_is_full=True
    )
    return schedule, running, c, received


def test_terminal_retired_once():
    scheduler, running, c, received = setup_pair()
    events = []
    assert deliver_terminal(
        scheduler, running, scheduler.last_batch, single_events=events
    )
    assert not deliver_terminal(
        scheduler, running, scheduler.last_batch, single_events=events
    )
    assert received == [1, "retired"] and not scheduler.result_queue
    assert (
        not running.batch_is_full
        and events[0]["rids"] == ["old"]
        and events[0]["rid"] == "next"
    )


@pytest.mark.parametrize(
    "case",
    [
        "active",
        "hot",
        "cancel",
        "tp-context",
        "multiple",
        "held",
        "no-wait",
        "nonoverlap",
    ],
)
def test_exclusions(case):
    scheduler, running, c, received = setup_pair()
    if case == "active":
        running.reqs[0].output_ids.pop()
    if case == "hot":
        c.resources.host_indices["page"] = 0
    if case == "cancel":
        scheduler.waiting_queue[0].to_finish = "abort"
    if case == "tp-context":
        c.tp_context = object()
    if case == "multiple":
        scheduler.last_batch.reqs *= 2
    if case == "held":
        c.restore_pipeline = NS(held=True)
    if case == "no-wait":
        scheduler.waiting_queue.clear()
    if case == "nonoverlap":
        c.overlap_enabled = False
    assert not deliver_terminal(
        scheduler, running, scheduler.last_batch, single_events=[]
    )
    assert not received and len(scheduler.result_queue) == 1


def test_pending_ownership():
    scheduler, running, c, received = setup_pair()
    scheduler.result_queue.append((scheduler.last_batch, 2))
    with pytest.raises(RuntimeError, match="unexpected overlap"):
        deliver_terminal(scheduler, running, scheduler.last_batch, single_events=[])
    assert not received and len(scheduler.result_queue) == 2
