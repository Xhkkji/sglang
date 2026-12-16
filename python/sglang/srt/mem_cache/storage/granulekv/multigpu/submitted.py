"""Budget Bubble from actual client submissions. TP2 serve experiments only."""

from statistics import median
from time import monotonic

from .bubble import BubbleRestore, Opportunity
from .read_clock import ReadClock, pending_seconds


class SubmittedRestore(BubbleRestore):
    def prepare(self, coordinator, batch, running):
        coordinator.runtime.read_clock_factory = ReadClock
        return super().prepare(coordinator, batch, running)

    def budget(self, c, session, windows, states, samples):
        if len(samples) < 3:
            return Opportunity(False, 0, 0, "unknown_decode")
        if any(not s.cpu_bytes or not s.gpu_bytes for s in states):
            return Opportunity(False, 0, 0, "no_cold_pair")
        # At most one short handoff to the existing worker. Never wait for
        # SSD completion or use an unsubmitted window as service credit.
        deadline = monotonic() + 0.025
        for w in windows[:2]:
            clock = w.clock
            if clock and clock.sent is None:
                clock.submitted.wait(max(0, deadline - monotonic()))
        current = [w.snapshot(session.prefetch) for w in windows]
        now = monotonic()
        limit = c.runtime.connector.read_limit
        seconds, reason = pending_seconds(current, now, limit)
        cost = median(samples[-5:]) * 1.05
        self.observations.append(
            dict(
                at=now,
                limit=limit,
                rid=current[0].owner.request,
                submitted=[s.submitted_at for s in current],
                gpu=[s.gpu_ready for s in current],
                host=[s.host_ready for s in current],
                remaining=seconds,
                cost=cost,
                reason=reason,
            )
        )
        return Opportunity(seconds > 0, seconds, cost, reason)

    def __init__(self):
        super().__init__()
        self.observations = []

    def take_report(self):
        reads = []
        for rid, generation, layer, clock in self.clocks:
            if clock.complete is None:
                raise RuntimeError("unretired timed read at idle")
            reads.append(
                dict(rid=rid, generation=generation, layer=layer, **clock.record())
            )
        report = dict(reads=reads, estimates=self.observations)
        self.clocks.clear()
        self.observations = []
        return report


class FourWindowRestore(SubmittedRestore):
    """One prepared Extend, no more than two independently approved Decode steps."""

    window_count = 4
    max_steps = 2

    def prepare(self, coordinator, batch, running):
        runtime = coordinator.runtime

        def enable():
            if len(runtime.connector.client.request_slots) != 4:
                raise RuntimeError("four-window calibration requires four daemon slots")
            runtime.reserve_demand_slot = True

        coordinator.tp_context.stage("reserve-demand-slot", enable)
        return super().prepare(coordinator, batch, running)
