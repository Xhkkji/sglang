"""Scheduling estimates/ownership only; fake events are not IO benchmarks."""

from collections import deque
from types import SimpleNamespace as NS

import pytest

from sglang.srt.managers.strata_bubble import PrefillHold
from sglang.srt.managers.strata_bubble_cost import (
    BubbleCosts,
    NativeLoadSnapshot,
    exposed_stall_ms,
    forward_shape,
)


class Event:
    def __init__(self, done=True, ms=30):
        self.done, self.ms = done, ms

    def query(self):
        return self.done

    def elapsed_time(self, end):
        assert self.done and end.done
        return end.ms

    def record(self):
        pass


def batch(tokens=1, seq=17000, decode=False):
    return NS(
        forward_mode=NS(is_decode=lambda: decode),
        seq_lens_cpu=NS(tolist=lambda: [seq]),
        extend_lens=[tokens],
        hicache_consumer_index=0,
        reqs=[NS(origin_input_ids=range(seq), output_ids=[])],
        strata_bubble_load=NativeLoadSnapshot(
            14000, tuple(Event(False) for _ in range(28))
        ),
    )


def observed(costs, prefill, decode, load=35, compute=32, step=30):
    costs.samples[forward_shape(prefill)] = deque([compute, compute], maxlen=4)
    costs.samples[forward_shape(decode, next_decode=True)] = deque(
        [step, step], maxlen=4
    )
    costs.load_ms_per_token.extend([load / 14000] * 2)


def test_pending_load_does_not_imply_a_useful_bubble():
    costs, p, d = BubbleCosts(), batch(), batch(seq=30, decode=True)
    assert not costs.can_fill(p, d, 87)  # unknown shape, no guessed per-token floor
    observed(costs, p, d)
    # Matches the diagnosed long-prefix/single-token shape: native pipeline
    # already overlaps most loading, so a 30ms Decode cannot fit the stall.
    assert not costs.can_fill(p, d, 87)
    assert exposed_stall_ms(35, 32, 28, 0) < 5


def test_real_slack_allows_decode_but_resumes_before_whole_load_finishes():
    costs, p, d = BubbleCosts(), batch(), batch(seq=30, decode=True)
    observed(costs, p, d, load=100, compute=30, step=25)
    assert costs.can_fill(p, d, 87)
    hold = PrefillHold()
    hold.retain(p)
    assert hold.choose(lambda _: False, lambda: costs.can_fill(p, d, 87)) is None
    for event in p.strata_bubble_load.layer_events[:20]:
        event.done = True
    assert p.strata_bubble_load.ready_layers() == 20
    assert not p.strata_bubble_load.layer_events[-1].query()
    assert hold.choose(lambda _: False, lambda: costs.can_fill(p, d, 87)) is p
    assert hold.batch is None


def test_paper_ratio_is_a_required_gate_even_with_observed_slack():
    costs, p, d = BubbleCosts(), batch(tokens=1024), batch(decode=True)
    observed(costs, p, d, load=1000, compute=10, step=10)
    assert not costs.can_fill(p, d, 87)


def test_shapes_do_not_extrapolate_chunk_throughput_to_one_token():
    costs, p, d = BubbleCosts(), batch(tokens=1024), batch(decode=True)
    observed(costs, p, d)
    p.extend_lens = [1]
    assert forward_shape(p) not in costs.samples
    assert not costs.can_fill(p, d, 87)
    assert forward_shape(batch(seq=16000)) != forward_shape(batch(seq=17000))
    assert forward_shape(batch()) != forward_shape(batch(decode=True))


def test_next_decode_shape_includes_unprocessed_forward_at_history_boundary():
    d = batch(seq=4096, decode=True)
    d.reqs[0].inflight_steps = 1
    # The next GPU step is at4097 even though CPU output_ids have not caught up.
    assert forward_shape(d, next_decode=True) == forward_shape(
        batch(seq=4097, decode=True)
    )
    # Processing the result preserves the prediction, not an extra token step.
    d.reqs[0].inflight_steps = 0
    d.reqs[0].output_ids = [42]
    assert forward_shape(d, next_decode=True) == forward_shape(
        batch(seq=4097, decode=True)
    )


@pytest.mark.parametrize("ready", [0, 1, 13, 27, 28])
def test_ordered_native_events_and_monotonic_remaining_stall(ready):
    snapshot = NativeLoadSnapshot(1, tuple(Event(i < ready) for i in range(28)))
    assert snapshot.ready_layers() == ready
    assert exposed_stall_ms(100, 30, 28, ready) <= exposed_stall_ms(100, 30, 28, 0)
    assert exposed_stall_ms(100, 30, 28, 28) == 0


def test_load_observations_borrow_events_without_ack_or_request_ownership():
    costs, p = BubbleCosts(), batch()
    start, end = Event(), Event(False, 35)
    ack = NS(timing_enabled=True, num_tokens=14000, start_event=start, finish_event=end)
    controller = NS(
        ack_load_queue=[ack],
        layer_done_counter=NS(
            events=[NS(load_events=list(p.strata_bubble_load.layer_events))]
        ),
    )
    snapshot = costs.observe_load(p, controller)
    assert snapshot.tokens == 14000
    assert controller.ack_load_queue == [ack]
    costs.poll()
    assert not costs.load_ms_per_token and len(costs.pending) == 1
    end.done = True
    costs.poll()
    assert list(costs.load_ms_per_token) == [35 / 14000]
    assert not costs.pending


def test_forward_samples_are_bounded_and_nonfinite_values_are_ignored():
    costs = BubbleCosts()
    for key in range(costs.MAX_SHAPES + 3):
        costs.pending.append(("forward", key, Event(), Event(ms=key + 1)))
        costs.poll()
    assert len(costs.samples) == costs.MAX_SHAPES and 0 not in costs.samples
    costs.pending.append(("forward", "invalid", Event(), Event(ms=float("nan"))))
    costs.poll()
    assert "invalid" not in costs.samples


def test_measure_excludes_loaded_prefill_wait_and_never_synchronizes():
    costs, p = BubbleCosts(), batch()
    device = NS(Event=lambda **kwargs: Event())  # No synchronize API provided.
    with costs.measure(p, device):
        pass
    assert not costs.pending  # IO-bound forward is not a compute calibration.
    p.strata_bubble_load = None
    with costs.measure(p, device):
        pass
    assert len(costs.pending) == 1
    costs.poll()
    assert list(costs.samples[forward_shape(p)]) == [30]
    with pytest.raises(RuntimeError):
        with costs.measure(p, device):
            raise RuntimeError("forward failed")
    assert not costs.pending


def test_filling_decode_always_updates_cost_even_between_periodic_samples():
    costs, d = BubbleCosts(), batch(decode=True)
    key = forward_shape(d)
    costs.samples[key] = deque([30] * 4, maxlen=4)
    device = NS(Event=lambda **kwargs: Event(ms=60))
    with costs.measure(d, device):
        pass
    assert not costs.pending
    with costs.measure(d, device, filling=True):
        pass
    costs.poll()
    assert max(costs.samples[key]) == 60
