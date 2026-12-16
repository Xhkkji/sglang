"""Idle-only freeze and low-overhead Gen2 observations for TP2 experiments."""

import gc
import json
import os
from pathlib import Path
from time import monotonic, sleep


class GCProbe:
    def __init__(self):
        self.intervals = []
        self.started = None
        self.ack = None

    def observe(self, phase, info):
        if info["generation"] != 2:
            return
        if phase == "start":
            self.started = monotonic()
        elif self.started is not None:
            self.intervals.append((self.started, monotonic()))
            self.started = None

    def report(self, path):
        # Only called at an idle boundary, outside HTTP measurements.
        rss = int(Path("/proc/self/statm").read_text().split()[1])
        Path(str(path) + ".gc").write_text(
            json.dumps(
                dict(
                    pid=os.getpid(),
                    rss=rss * os.sysconf("SC_PAGE_SIZE"),
                    frozen=gc.get_freeze_count(),
                    enabled=gc.isenabled(),
                    ack=self.ack,
                    gen2=self.intervals,
                )
            )
        )
        self.intervals.clear()


def install(scheduler):
    original = scheduler.handle_freeze_gc
    probe = GCProbe()

    def freeze(self, request):
        result = original(self, request)
        probe.ack = monotonic()
        return result

    scheduler.handle_freeze_gc = freeze
    gc.callbacks.append(probe.observe)
    return probe


def freeze_after_warmup(engine, control, run, *, ranks=2):
    # The Engine call only *sends* FreezeGCReq. The RPC channel is separate.
    # Require acknowledgements from both scheduler processes before timing.
    control("cold", "gc-idle")
    engine.freeze_gc()
    deadline = monotonic() + 15
    while True:
        control("status", "gc-confirm")
        reports = [
            json.loads((run / f"gc-confirm.json.rank-{rank}.json.gc").read_text())
            for rank in range(ranks)
        ]
        if len({r["pid"] for r in reports}) == ranks and all(
            r["ack"] is not None and r["frozen"] > 0 and r["enabled"] for r in reports
        ):
            return
        if monotonic() >= deadline:
            raise RuntimeError("scheduler freeze not confirmed on all ranks")
        sleep(0.05)
