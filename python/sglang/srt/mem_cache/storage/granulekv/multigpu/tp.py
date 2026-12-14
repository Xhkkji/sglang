"""Native TP groups, global head-selection union, rank-coordinated boundaries."""
import hashlib
import json
import torch
from ..sparse_policy import SparseSelector
from ..sparse_engine import SparseEngineCoordinator
from ..sparse_shared import SharedSparseResourceManager
from ..sparse_admission import RequestExceedsSparseCapacity


class TPContext:
    def __init__(self, group):
        if group.world_size != 2:
            raise ValueError('reviewed deployment requires TP2')
        self.group = group
        self.rank = group.rank_in_group
        self.failed = False
        self.in_control = False

    def gather(self, label, value):
        rows = self.group.all_gather_object((label, value))
        if any(row[0] != label for row in rows):
            self.failed = True
            raise RuntimeError(f'TP lifecycle ordering differs: {rows}')
        return [row[1] for row in rows]

    def agree(self, label, value):
        values = self.gather(label, value)
        if any(v != values[0] for v in values[1:]):
            self.failed = True
            raise RuntimeError(f'TP lifecycle mismatch at {label}: {values}')
        return values[0]

    def stage(self, label, action):
        if self.failed:
            raise RuntimeError('TP lifecycle is quarantined')
        value = error = None
        try:
            value = action()
        except Exception as exc:
            error = f'{type(exc).__name__}: {exc}'
        errors = self.gather(label, error)
        if any(errors):
            self.failed = True
            raise RuntimeError(f'TP stage failed, do not publish ready: {label}: {errors}')
        return value


class TPSelector(SparseSelector):
    def __init__(self, config, context):
        super().__init__(config)
        self.context = context

    def _selected_pages(self, selected):
        # Each head retains its original per-head top-k. Combine the masks of
        # all head shards before Attention/feedback; no rank-local policy change.
        mask = selected.to(torch.uint8)
        if mask.numel():
            torch.distributed.all_reduce(mask, op=torch.distributed.ReduceOp.MAX,
                                         group=self.context.group.device_group)
        return super()._selected_pages(mask.bool())


class TPSharedResources(SharedSparseResourceManager):
    def try_acquire(self, owner, **kwargs):
        resource = error = None
        try:
            resource = super().try_acquire(owner, **kwargs)
        except Exception as exc:
            error = (isinstance(exc, RequestExceedsSparseCapacity), str(exc))
        states = self.tp_context.gather('reserve:'+owner.request,
                                       (resource is not None, error))
        if all(ok and failure is None for ok, failure in states):
            return resource
        # No IO has been submitted by this reservation. Return the successful
        # peer's local lease if either rank must wait/reject; no partial admit.
        if resource is not None:
            resource.close()
        failures = [failure for _,failure in states if failure is not None]
        if failures:
            if all(permanent for permanent,_ in failures):
                raise RequestExceedsSparseCapacity(str(failures))
            self.tp_context.failed = True
            raise RuntimeError(f'TP resource reservation failed: {failures}')
        return None


class TPCoordinator(SparseEngineCoordinator):
    shared_resource_type = TPSharedResources

    def enable_shared(self):
        super().enable_shared()
        self.resources.tp_context = self.tp_context

    def _admit(self, req):
        n = len(req.origin_input_ids)
        if self.experiment_phase == 'populate' and n > self.prefix_catalog.logical.threshold and n % 1024:
            raise RequestExceedsSparseCapacity('sparse DCA populate requires complete 1024-token chunks')
        return super()._admit(req)

    def match_request(self, req):
        return self.prefix_catalog.logical.match(req, strict=True)

    def capture_populate(self, req):
        if self.experiment_phase != 'populate' or req.to_finish is not None:
            return
        self.tp_context.agree('populate-input', (req.rid, req.extra_key, req.cache_salt,
            hashlib.sha256(json.dumps(list(req.origin_input_ids)).encode()).hexdigest()))
        record = self.tp_context.stage('populate-commit',
            lambda: super(TPCoordinator,self).capture_populate(req))
        self.tp_context.stage('publish-native-prefix',
                              lambda: self.prefix_catalog.logical.publish(req, record))

    def _candidate_digest(self, req):
        return hashlib.sha256(json.dumps(list(req.origin_input_ids)).encode()).hexdigest()

    def prepare_restore_batch(self, scheduler, running_batch):
        pipeline = getattr(self, "restore_pipeline", None)
        if getattr(pipeline, "held", None) is not None:
            # Keep the same request row, admission, step and window tickets.
            return pipeline.resume(self, scheduler, running_batch)
        snapshot = []
        for req in scheduler.waiting_queue:
            match = self.match_request(req)
            snapshot.append((req.rid, req.extra_key, req.cache_salt, len(req.origin_input_ids),
                self._candidate_digest(req),
                None if match is None else match[1]))
        self.tp_context.agree('restore-candidates', snapshot)
        result = super().prepare_restore_batch(scheduler,running_batch)
        self.tp_context.agree('restore-admitted', sorted(self.sessions))
        if self.overlap_enabled and result[0] is not None:
            for req in result[0].reqs:
                self.sessions[req.rid].defer_tail_commit = True
        if pipeline is not None and result[0] is not None:
            return pipeline.prepare(self, *result)
        return result

    def prepare_decode(self, batch):
        if self.overlap_enabled and self.experiment_phase in ('cold', 'hot'):
            # The previous forward's input is now confirmed. The next input
            # may still be a FutureMap placeholder. Never hash that value.
            for req in batch.reqs:
                session = self.sessions[req.rid]
                confirmed = len(req.origin_input_ids) + len(req.output_ids)
                session._persist_new_full_pages(confirmed)
        return super().prepare_decode(batch)

    def release(self, req):
        self.tp_context.agree('release', req.rid)
        pipeline = getattr(self, "restore_pipeline", None)
        if getattr(pipeline, "held", None) is not None:
            pipeline.before_release(self, req)
        def finish():
            session = self.sessions.get(req.rid)
            if session is not None and session.defer_tail_commit and req.output_ids:
                # The last emitted token was never an input in synchronous
                # execution. Drop the one extra overlap forward on retirement.
                confirmed = len(req.origin_input_ids) + len(req.output_ids) - 1
                session._persist_new_full_pages(confirmed)
            return super(TPCoordinator, self).release(req)
        return self.tp_context.stage('release-done', finish)

    def reset(self):
        if self.tp_context.in_control:
            return super().reset()
        return self.tp_context.stage('reset',lambda: super(TPCoordinator,self).reset())
