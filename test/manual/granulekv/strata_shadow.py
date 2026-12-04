"""Experimental queue observation; never reorder or replace execution/IO.

Explicitly installed by bench_granulekv_mix.py --strata-shadow. Candidate cost
is recorded without a calibrated load threshold, so the shadow proposal tests
capacity/bundle ordering only, not a claim of Strata scheduling performance.
"""
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

from sglang.srt.mem_cache.storage.granulekv.sparse_admission import RequestExceedsSparseCapacity
from sglang.srt.mem_cache.storage.granulekv.strata_adapter import (
    RestoreSpec, propose_batch, snapshot_restore_batch,
)
from sglang.srt.mem_cache.storage.granulekv.strata_policy import batch_cost


def observe(coordinator, scheduler, running_batch):
    """Bound queue scanning; reuse exact catalog/native-tail rules, read only."""
    started = time.monotonic()
    available = min(scheduler.max_running_requests-len(running_batch.reqs),
                    scheduler.req_to_token_pool.available_size())
    specs, skipped = [], []
    scanned = list(scheduler.waiting_queue)[:64]
    for req in scanned:
        if (req.to_finish is not None or req.return_logprob or req.input_embeds is not None
                or req.positional_embed_overrides is not None or req.multimodal_inputs is not None
                or req.beam_group is not None):
            skipped.append(req.rid)
            continue
        catalog = coordinator.prefix_catalog
        keys = catalog.keys(req.origin_input_ids, extra_key=req.extra_key, cache_salt=req.cache_salt)
        limit = req._compute_max_prefix_len(len(req.origin_input_ids))//16*16
        match = catalog.match_restore(keys, limit)
        if match is None:
            skipped.append(req.rid)
            continue
        record, history = match
        tail = len(req.origin_input_ids)-history
        if not 0 < tail <= coordinator.resources.admission.max_query_tokens:
            skipped.append(req.rid)
            continue
        try:
            coordinator.resources.admission.requirements(prompt_tokens=len(req.origin_input_ids),
                max_output_tokens=req.sampling_params.max_new_tokens)
        except RequestExceedsSparseCapacity:
            skipped.append(req.rid)
            continue
        specs.append(RestoreSpec(req.rid, record, history, len(req.origin_input_ids),
                                 req.sampling_params.max_new_tokens))
    snapshot = snapshot_restore_batch(coordinator.resources, specs, request_slots=max(0, available))
    selected, remaining = propose_batch(snapshot, loading_bound=lambda batch, candidate: False)
    return dict(mode='shadow_only', calibrated=False, scanned=len(scanned),
        queue_size=len(scheduler.waiting_queue), skipped=skipped,
        candidates=[c.view.identity for c in snapshot.candidates],
        selected=[c.view.identity for c in selected], remaining=[c.view.identity for c in remaining],
        cost=asdict(batch_cost(tuple(c.view for c in selected))),
        candidate_costs={c.view.identity: asdict(batch_cost((c.view,))) for c in snapshot.candidates},
        capacity=dict(request_slots=snapshot.request_slots,gpu_working_pages=snapshot.gpu_working_pages,
            host_free_pages=snapshot.host_free_pages,ssd_free_pages=snapshot.ssd_free_pages,
            pool_available=snapshot.pool_available),
        observation_seconds=time.monotonic()-started)


def install():
    from sglang.srt.mem_cache.storage.granulekv.sparse_engine import SparseEngineCoordinator

    path = Path(os.environ['GRANULEKV_STRATA_SHADOW'])
    original = SparseEngineCoordinator.prepare_restore_batch

    def checked(self, scheduler, running_batch):
        self.enable_shared()  # Original method does the same before admission.
        report = observe(self, scheduler, running_batch)
        result = original(self, scheduler, running_batch)
        batch, _ = result
        report['actual'] = [] if batch is None else [req.rid for req in batch.reqs]
        report['same_order'] = report['actual'] == report['selected']
        # A proposal can differ; this observer must never enforce its own order.
        with path.open('a') as stream:
            stream.write(json.dumps(report)+'\n')
        return result

    SparseEngineCoordinator.prepare_restore_batch = checked
