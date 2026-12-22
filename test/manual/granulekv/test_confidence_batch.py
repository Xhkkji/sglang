"""Check admission and multi-owner accounting without CUDA or real SSD."""

from types import SimpleNamespace
import pytest

from confidence_batch import capacity, parse_trial, preflight_batch, BatchTrace
from confidence_observer import Trace


def test_limits():
    args = SimpleNamespace(
        batches=[2],
        tokens=[131072],
        output=512,
        batch_layout="distinct",
        trials=["2048-confidence50"],
        validate=False,
    )
    parser = SimpleNamespace(error=lambda msg: pytest.fail(msg))
    with pytest.raises(ValueError, match="scratch"):
        capacity(args)
    args.tokens = [122880]
    preflight_batch(args, parser, False)
    args.batches = [4]
    args.tokens = [61440]
    with pytest.raises(pytest.fail.Exception, match="cannot fit"):
        preflight_batch(args, parser, False)
    args.trials = ["4096-solid", "4096-confidence50"]
    preflight_batch(args, parser, False)
    args.trials.append("4096-dense")
    with pytest.raises(pytest.fail.Exception, match="separately"):
        preflight_batch(args, parser, False)


def test_distinct_page_identity():
    t = BatchTrace.__new__(BatchTrace)
    t.case = parse_trial("2048-confidence50", 4)
    t.owners, t.backing = {}, {"a": 1, "b": 2}
    t.placed = {"a": {0: {4, 5}}, "b": {0: {4, 5}}}
    t.counts, t.batches = Trace(4).counts, Trace(4).batches
    for i, k in enumerate(["a", "a", "b"]):
        t.bind(i, k)
        t.observe(i, 1, 0, SimpleNamespace(history=(4,), attention=(4, 7)))
    t.observe(0, 5, 0, SimpleNamespace(history=(5,), attention=(5, 7)))
    z = t.summary()
    assert z["documents"] == 2 and z["shared_selected"] == 1
    assert z["unique_selected"] == 2 and z["logical_selected"] == 3
    assert z["unique_prefetched"] == 4
    with pytest.raises(AssertionError):
        t.bind(0, "b")
