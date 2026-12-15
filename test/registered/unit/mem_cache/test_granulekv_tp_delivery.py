from collections import deque
from types import SimpleNamespace as NS

import pytest

from sglang.srt.mem_cache.storage.granulekv.multigpu.delivery import deliver_terminal


def fixture():
    tp = NS(stage=lambda name, fn: fn(), agree=lambda name, val: val)
    c = NS(
        requests={},
        restore_pipeline=NS(events=[], held=None),
        overlap_enabled=True,
        experiment_phase="cold",
        tp_context=tp,
        resources=NS(host_indices={}),
        match_request=lambda _: (NS(keys=["page"]), 16),
    )
    req = NS(
        rid="old",
        finished=lambda: False,
        output_ids=[7] * 31,
        sampling_params=NS(max_new_tokens=32),
        to_finish=None,
        is_retracted=False,
        grammar=None,
        granulekv_sparse_owner=c,
    )
    c.requests["old"] = req
    done = []
    prev = NS(
        reqs=[req],
        forward_mode=NS(is_decode=lambda: True),
        spec_algorithm=NS(is_none=lambda: True),
    )
    prev.filter_batch = lambda: done.append("filter")
    scheduler = NS(
        waiting_queue=[NS(rid="new", to_finish=None)],
        last_batch=prev,
        tree_cache=NS(granulekv_sparse=c),
        result_queue=deque([(prev, 5)]),
        process_batch_result=lambda batch, result: done.append(result),
    )
    return scheduler, prev, c, done


def test_terminal_decode_consumed_once_before_filter():
    scheduler, prev, c, done = fixture()
    assert deliver_terminal(scheduler, prev, prev)
    assert done == [5, "filter"]
    assert not scheduler.result_queue and scheduler.last_batch is None
    assert c.restore_pipeline.events[0]["rids"] == ["old"]
    assert not deliver_terminal(scheduler, prev, None)


@pytest.mark.parametrize(
    "condition",
    ["hot", "not_last", "cancel", "grammar", "held", "finished", "retracted", "empty"],
)
def test_ineligible_queue_unchanged(condition):
    scheduler, prev, c, done = fixture()
    req = prev.reqs[0]
    if condition == "hot":
        c.resources.host_indices["page"] = 0
    elif condition == "not_last":
        req.output_ids.pop()
    elif condition == "cancel":
        req.to_finish = True
    elif condition == "grammar":
        req.grammar = object()
    elif condition == "held":
        c.restore_pipeline.held = (prev, ())
    elif condition == "finished":
        req.finished = lambda: True
    elif condition == "retracted":
        req.is_retracted = True
    else:
        scheduler.waiting_queue.clear()
    assert not deliver_terminal(scheduler, prev, prev)
    assert len(scheduler.result_queue) == 1 and not done


def test_mismatched_queue_stops_before_consumption():
    scheduler, prev, c, done = fixture()
    scheduler.result_queue[0] = (NS(**{**vars(prev), "reqs": []}), 5)
    with pytest.raises(RuntimeError):
        deliver_terminal(scheduler, prev, prev)
    assert not done and len(scheduler.result_queue) == 1
