"""Experimental TP2 restore overlap. Never own or publish physical pages."""

from dataclasses import dataclass
from time import perf_counter

from ..sparse_residency import Transfer


@dataclass(frozen=True)
class WindowStatus:
    owner: object
    step: int
    layer: int
    queued_at: float
    gpu_bytes: int
    cpu_bytes: int
    gpu_ready: bool
    host_ready: bool
    done: bool
    failed: bool
    submitted_at: float | None = None
    host_observed_at: float | None = None


@dataclass(frozen=True)
class ReadWindow:
    """Observe the original IO Future only. Readiness is not a page lease."""

    owner: object
    step: int
    window: object
    queued_at: float
    gpu_bytes: int
    cpu_bytes: int

    @property
    def clock(self):
        future = getattr(self.window.mixed, "future", None)
        return getattr(future, "read_clock", None)

    def snapshot(self, prefetch):
        window = self.window
        start = window.plan.start
        if (
            prefetch.request.owner != self.owner
            or prefetch.step != self.step
            or self.step != prefetch.request.step
            or prefetch.request.cancelled
            or prefetch.windows.get(start) is not window
        ):
            raise RuntimeError("stale restore observation")
        group = window.mixed
        if group is not None:
            prefetch.mixed_transport._check(group)
            if group.dependency is not window.dependency:
                raise RuntimeError("foreign window")
        f = group.future if group is not None else None
        done = f is None or f.done()
        failed = f is not None and done and (f.cancelled() or f.exception() is not None)
        return WindowStatus(
            self.owner,
            self.step,
            start,
            self.queued_at,
            self.gpu_bytes,
            self.cpu_bytes,
            not failed and (done or getattr(f, "gpu_ready", False)),
            not failed and (done or getattr(f, "host_ready", False)),
            done,
            failed,
            getattr(self.clock, "sent", None),
            getattr(self.clock, "host", None),
        )


def arm_prefix(session, count=2):
    """Arm the original four-layer groups once, preserving all producer tickets."""
    p = session.prefetch
    state = session.state
    if (
        count not in (2, 4)
        or p.request is not state
        or p.step != state.step
        or state.cancelled
        or state.query_tokens is None
        or p.config.window_layers != 4
        or p.config.lead_windows != 1
    ):
        raise RuntimeError("invalid restore step or window geometry")
    windows = []
    for start in range(0, min(state.layers, count * 4), 4):
        stamp = perf_counter()
        p._arm(start)
        w = p.windows[start]
        gpu = cpu = 0
        if w.mixed is not None:
            for layer, t in w.mixed.io_tickets:
                n = p.runtime.gpu.layer_bytes[layer]
                if t.operation is Transfer.SSD_GPU:
                    gpu += n
                elif t.operation is Transfer.SSD_CPU:
                    cpu += n
                else:
                    raise RuntimeError("invalid SSD ticket")
        windows.append(ReadWindow(state.owner, state.step, w, stamp, gpu, cpu))
    return tuple(windows)


class EarlyRestore:
    """Installed only by the explicit TP2 LooGLE experiment entry point."""

    window_count = 2

    def __init__(self):
        self.events = []
        self.clocks = []

    def prepare(self, coordinator, batch, running):
        def issue():
            reads = {}
            for req in batch.reqs:
                if (
                    req.granulekv_sparse_owner is not coordinator
                    or coordinator.requests.get(req.rid) is not req
                ):
                    raise RuntimeError("restore lost admission")
                session = coordinator.sessions[req.rid]
                if session.state.owner.request != req.rid:
                    raise RuntimeError("restore owner mismatch")
                windows = arm_prefix(session, self.window_count)
                reads[req.rid] = windows
                for w in windows:
                    s = w.snapshot(session.prefetch)
                    if s.failed:
                        raise RuntimeError("early SSD read failed")
                    if w.clock is not None:
                        self.clocks.append(
                            (req.rid, s.owner.generation, s.layer, w.clock)
                        )
                    self.events.append(
                        dict(
                            event="arm",
                            rid=req.rid,
                            generation=s.owner.generation,
                            step=s.step,
                            start=s.layer,
                            begin=s.queued_at,
                            end=perf_counter(),
                            gpu=s.gpu_bytes,
                            cpu=s.cpu_bytes,
                            host_ready=s.host_ready,
                            gpu_ready=s.gpu_ready,
                            done=s.done,
                        )
                    )
            return reads

        reads = coordinator.tp_context.stage("early-restore", issue)
        return self.decide(coordinator, batch, running, reads)

    def decide(self, coordinator, batch, running, reads):
        return batch, running
