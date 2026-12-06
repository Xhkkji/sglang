"""Conservative, service-local Bubble estimates; no KV ownership or IO control.

The paper specifies loading-bound batches, not a net-benefit formula. The
layer-slack estimate here is a local adaptation: let native Prefill run unless
one complete Decode is predicted to fit in its otherwise exposed load stall.
Unknown shapes fall back to native, without extrapolating chunk throughput to
single-token Prefill. Only Prefills with no pending load teach compute costs.
CUDA timings include host launch gaps; they are not isolated kernel costs.
"""

import math
from collections import OrderedDict, deque
from contextlib import contextmanager
from dataclasses import dataclass


def forward_shape(batch, *, next_decode=False):
    """CPU metadata only. Separate modes, exact chunk lengths, 4K history bins."""
    decode = next_decode or batch.forward_mode.is_decode()
    lengths = (
        [
            len(r.origin_input_ids)
            + len(r.output_ids)
            + getattr(r, "inflight_steps", 0)
            for r in batch.reqs
        ]
        if next_decode
        else batch.seq_lens_cpu.tolist()
    )
    chunks = [1] * len(lengths) if decode else batch.extend_lens
    return (
        "decode" if decode else "prefill",
        tuple(
            sorted(
                (chunk, (length - 1) // 4096) for chunk, length in zip(chunks, lengths)
            )
        ),
    )


def exposed_stall_ms(load_ms, prefill_ms, layers, ready_layers):
    """Uniform per-layer max-plus pipeline estimate, recomputed after each step.

    A layer can stall only until its load arrives minus compute preceding it.
    A full Decode fits without predicted Prefill finish delay iff its duration
    fits this slack. Completed layers are read from real native events; partial
    progress inside the next layer is unknown. This is a heuristic, not an SLO
    guarantee or the author's unpublished implementation.
    """
    if layers <= 0 or not 0 <= ready_layers <= layers:
        raise ValueError("invalid layer progress")
    if any(not math.isfinite(t) or t < 0 for t in (load_ms, prefill_ms)):
        raise ValueError("invalid measured duration")
    return max(
        (
            max(
                0.0, (i - ready_layers + 1) * load_ms / layers - i * prefill_ms / layers
            )
            for i in range(ready_layers, layers)
        ),
        default=0.0,
    )


@dataclass(frozen=True)
class NativeLoadSnapshot:
    tokens: int
    layer_events: tuple

    def ready_layers(self):
        # Events are ordered on the native load stream. Query, never synchronize.
        lo, hi = 0, len(self.layer_events)
        while lo < hi:
            mid = (lo + hi) // 2
            if self.layer_events[mid].query():
                lo = mid + 1
            else:
                hi = mid
        return lo


class BubbleCosts:
    MAX_SHAPES = 128
    MAX_PENDING = 32

    def __init__(self):
        self.samples = OrderedDict()
        self.load_ms_per_token = deque(maxlen=8)
        self.pending = deque()
        self.steps = 0

    def poll(self):
        remaining = deque()
        for kind, key, start, end in self.pending:
            if not end.query():
                remaining.append((kind, key, start, end))
                continue
            ms = start.elapsed_time(end)
            if not math.isfinite(ms) or ms <= 0:
                continue
            if kind == "load":
                self.load_ms_per_token.append(ms / key)
            else:
                values = self.samples.setdefault(key, deque(maxlen=4))
                values.append(ms)
                self.samples.move_to_end(key)
                while len(self.samples) > self.MAX_SHAPES:
                    self.samples.popitem(last=False)
        self.pending = remaining

    def observe_load(self, batch, controller):
        """Borrow immutable timing events, not a cache acknowledgement/lease.

        Called immediately after native start_loading. Count the actual merged
        native submission after shared-prefix admission, not request hit lengths
        that can double-count bundle hits. Per-layer events are valid while this prepared
        batch is held; native per-layer waits remain the only readiness fence.
        """
        if batch.hicache_consumer_index < 0:
            return None
        ack = controller.ack_load_queue[-1]
        events = controller.layer_done_counter.events[batch.hicache_consumer_index]
        if (
            ack.timing_enabled
            and ack.num_tokens > 0
            and len(self.pending) < self.MAX_PENDING
        ):
            self.pending.append(
                ("load", ack.num_tokens, ack.start_event, ack.finish_event)
            )
        return NativeLoadSnapshot(ack.num_tokens, tuple(events.load_events))

    @contextmanager
    def measure(self, batch, device, *, filling=False):
        """Sample on the caller's actual forward stream, including graph replay.

        In overlap mode the caller must enter forward_stream_ctx first. Recording
        on the schedule stream would measure CPU preparation rather than compute.
        """
        key = forward_shape(batch)
        self.steps += 1
        load = batch.strata_bubble_load
        if (
            key[0] == "prefill"
            and load is not None
            and not load.layer_events[-1].query()
        ):
            # Do not learn an IO stall as compute: that would suppress future
            # useful bubbles. Native GPU hits provide uncontaminated samples.
            yield
            return
        # Learn unseen shapes, then sparsely refresh. Never wait for a sample or
        # retain requests, tensors or KV pages in the observation queue.
        # A Decode sharing resources with H2D can cost more than solo Decode.
        # Always learn actual filling steps, not just the sparse refresh points.
        measure = filling or len(self.samples.get(key, ())) < 4 or self.steps % 32 == 0
        if not measure or len(self.pending) >= self.MAX_PENDING:
            yield
            return
        start, end = device.Event(enable_timing=True), device.Event(enable_timing=True)
        start.record()
        yield
        end.record()
        self.pending.append(("forward", key, start, end))

    def can_fill(self, prefill, decode, ratio):
        load = prefill.strata_bubble_load
        if load is None or load.tokens <= ratio * sum(prefill.extend_lens):
            return False
        # Two observations avoid making a scheduling choice from one first-use
        # sample. Use faster IO and slower forward observations conservatively.
        p = self.samples.get(forward_shape(prefill), ())
        d = self.samples.get(forward_shape(decode, next_decode=True), ())
        if min(len(p), len(d), len(self.load_ms_per_token)) < 2:
            return False
        slack = exposed_stall_ms(
            load.tokens * min(self.load_ms_per_token),
            max(p),
            len(load.layer_events),
            load.ready_layers(),
        )
        return slack > max(d)
