"""Opt in from the TP2 serve child only. Flush lightweight timing records at idle."""

import json
from pathlib import Path
from time import perf_counter


def install(version):
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.storage.granulekv.multigpu.pipeline import EarlyRestore
    from sglang.srt.mem_cache.storage.granulekv.multigpu.tp import TPCoordinator

    if version != "v1":
        raise ValueError("unknown experiment")
    admit = TPCoordinator.prepare_restore_batch
    run = Scheduler.run_batch
    control = Scheduler.granulekv_experiment

    def prepare(self, scheduler, running_batch):
        if not hasattr(self, "restore_pipeline"):
            if not self.overlap_enabled or self.runtime.connector.corpus_build:
                raise ValueError("TP2 serve with overlap required")
            self.restore_pipeline = EarlyRestore()
        return admit(self, scheduler, running_batch)

    def forward(self, batch, *a, **kw):
        engine = self.tree_cache.granulekv_sparse
        pipe = getattr(engine, "restore_pipeline", None)
        if pipe is None:
            return run(self, batch, *a, **kw)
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
        return result

    TPCoordinator.prepare_restore_batch = prepare
    Scheduler.run_batch = forward
    Scheduler.granulekv_experiment = report
