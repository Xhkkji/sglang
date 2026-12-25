"""Experiment-only scheduler observations; no replacement admission or selection."""

import hashlib
import json
import logging
import os
from pathlib import Path
import time


def record(path, row):
    try:
        line = json.dumps(row) + "\n"
        with path.open("a") as stream:
            stream.write(line)
    except (OSError, TypeError, ValueError):
        logging.exception("Failed to record TP event for %s", row["rid"])


def install(coordinator=None, root=None):
    if coordinator is None:
        from sglang.srt.mem_cache.storage.granulekv.multigpu.tp import TPCoordinator

        coordinator = TPCoordinator
    from sglang.srt.mem_cache.storage.granulekv.sparse_session import SparseSession

    root = root or Path(os.environ["GRANULEKV_TP_GATE_RUN"])
    admit = coordinator.prepare_restore_batch
    release = coordinator.release
    prepare = SparseSession.prepare_layer
    pending = {}
    checks = {}

    def observe(self, scheduler, running_batch):
        before = set(self.sessions)
        result = admit(self, scheduler, running_batch)
        for rid in self.sessions.keys() - before:
            req = self.requests[rid]
            pending[rid] = dict(
                rid=rid,
                arrival=req.time_stats.wait_queue_entry_time,
                admitted=req.time_stats.forward_entry_time,
                queue_s=req.time_stats.get_queueing_time(),
                prefix=req.granulekv_sparse_prefix_len,
                tokens=len(req.origin_input_ids),
            )
            if rid.startswith("check-"):
                checks[rid] = hashlib.sha256()
        return result

    def layer(self, request, layer, selection, keys, query, new_k, new_v, *, rid):
        if rid in checks:
            checks[rid].update(repr((layer, selection.attention)).encode())
        return prepare(
            self, request, layer, selection, keys, query, new_k, new_v, rid=rid
        )

    def finish(self, req):
        row = pending.pop(req.rid, None)
        result = release(self, req)
        if row:
            row.update(retired=time.perf_counter(), output=len(req.output_ids))
            if os.environ.get("GKV_SEMANTIC") == "http":
                row["ids"] = list(req.output_ids)
            if req.rid in checks:
                row["selection"] = checks.pop(req.rid).hexdigest()
                row["ids"] = list(req.output_ids)
            rank = self.tp_context.rank if hasattr(self, "tp_context") else 0
            record(root / f"events-{rank}.jsonl", row)
        return result

    coordinator.prepare_restore_batch = observe
    SparseSession.prepare_layer = layer
    coordinator.release = finish
