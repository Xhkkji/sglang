"""Opt in from the TP2 serve child only. Flush lightweight timing records at idle."""

import json
import os
from pathlib import Path
from time import perf_counter


# Cumulative levels of the single experiment switch. V0 installs no hooks.
PIPELINES = ("v0", "v1", "v2", "v3", "v4", "v5", "v6")


def install(version):
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.storage.granulekv.multigpu.pipeline import EarlyRestore
    from sglang.srt.mem_cache.storage.granulekv.multigpu.tp import TPCoordinator

    level = PIPELINES.index(version)
    gc_probe = None
    if level >= 3:
        import pipeline_gc

        gc_probe = pipeline_gc.install(Scheduler)
    if level >= 2:
        from sglang.srt.mem_cache.storage.granulekv.multigpu.bubble import BubbleRestore

        factory = BubbleRestore
        if level >= 4:
            from sglang.srt.mem_cache.storage.granulekv.multigpu.submitted import (
                SubmittedRestore,
                FourWindowRestore,
            )

            from pipeline_shapes import shape_factory

            factory = shape_factory(
                FourWindowRestore if level == 6 else SubmittedRestore
            )
        install_hold_hooks(Scheduler)
    elif level == 1:
        factory = EarlyRestore
    else:
        raise ValueError("unknown experiment")
    if level >= 5:
        install_delivery(Scheduler)
    admit = TPCoordinator.prepare_restore_batch
    run = Scheduler.run_batch
    control = Scheduler.granulekv_experiment

    def prepare(self, scheduler, running_batch):
        if not hasattr(self, "restore_pipeline"):
            if not self.overlap_enabled or self.runtime.connector.corpus_build:
                raise ValueError("TP2 serve with overlap required")
            self.restore_pipeline = factory()
        if level >= 4:
            from pipeline_shapes import defer_pair

            if defer_pair(scheduler, running_batch):
                return None, running_batch
        return admit(self, scheduler, running_batch)

    def forward(self, batch, *a, **kw):
        engine = self.tree_cache.granulekv_sparse
        pipe = getattr(engine, "restore_pipeline", None)
        if pipe is None:
            return run(self, batch, *a, **kw)
        if getattr(pipe, "held", None) and engine.tp_context.rank == 0:
            rid = pipe.held[0].reqs[0].rid
            if (
                rid.startswith("held-cancel-")
                and rid.endswith("-restore")
                and (
                    ("-step2-" in rid and pipe.held_steps == 2)
                    or ("-step2-" not in rid and pipe.held_steps == 1)
                )
            ):
                (Path(os.environ["GRANULEKV_TP_GATE_RUN"]) / rid).touch()
        start = perf_counter()
        result = run(self, batch, *a, **kw)
        pipe.events.append(
            dict(
                event="forward",
                begin=start,
                end=perf_counter(),
                mode=batch.forward_mode.name,
                rids=[r.rid for r in batch.reqs],
                lengths=[
                    len(r.origin_input_ids) + len(r.output_ids) for r in batch.reqs
                ],
            )
        )
        return result

    def report(self, action, report_path=None):
        result = control(self, action, report_path)
        if (
            gc_probe is not None
            and action == "status"
            and report_path
            and self.tree_cache.granulekv_sparse.tp_context.in_control
        ):
            gc_probe.report(report_path)
        engine = self.tree_cache.granulekv_sparse
        pipe = getattr(engine, "restore_pipeline", None)
        if (
            pipe
            and action == "status"
            and engine.tp_context.in_control
            and report_path
            and pipe.events
        ):
            Path(str(report_path) + ".pipeline").write_text(json.dumps(pipe.events))
            pipe.events.clear()
            if hasattr(pipe, "take_report"):
                Path(str(report_path) + ".reads").write_text(
                    json.dumps(pipe.take_report())
                )
        return result

    TPCoordinator.prepare_restore_batch = prepare
    Scheduler.run_batch = forward
    Scheduler.granulekv_experiment = report


def install_hold_hooks(scheduler):
    """Expose the prepared batch to the existing HTTP abort and idle boundaries."""
    collect = scheduler.collect_inflight_reqs
    idle = scheduler.is_fully_idle

    def retained(self):
        engine = getattr(getattr(self, "tree_cache", None), "granulekv_sparse", None)
        return getattr(getattr(engine, "restore_pipeline", None), "held", None)

    def inflight(self):
        reqs = collect(self)
        held = retained(self)
        if held is not None:
            reqs.update(held[0].reqs)
        return reqs

    def quiescent(self, *args, **kwargs):
        return retained(self) is None and idle(self, *args, **kwargs)

    scheduler.collect_inflight_reqs = inflight
    scheduler.is_fully_idle = quiescent


def install_delivery(scheduler, *, single_events=None):
    """Only this TP2 serve process opts in, before the normal plan is selected."""
    from sglang.srt.mem_cache.storage.granulekv.sparse_delivery import (
        deliver_terminal,
    )

    original = scheduler.get_next_batch_to_run

    def select(self, running_batch, last_batch):
        if deliver_terminal(
            self, running_batch, last_batch, single_events=single_events
        ):
            last_batch = None
        return original(self, running_batch=running_batch, last_batch=last_batch)

    scheduler.get_next_batch_to_run = select
