"""Diagnostic process only. Buffer monotonic spans and harvest CUDA events at idle."""

from functools import wraps
import json
from pathlib import Path
from time import perf_counter as now


def install():
    import torch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.managers.scheduler_components.output_streamer import (
        SchedulerOutputStreamer,
    )
    from sglang.srt.mem_cache.storage.granulekv import sparse_mix_policy as policy
    from sglang.srt.mem_cache.storage.granulekv.sparse_policy import SparseSelector
    from sglang.srt.mem_cache.storage.granulekv.multigpu.tp import (
        TPCoordinator,
        TPContext,
        TPSelector,
        TPSharedResources,
    )
    from sglang.srt.mem_cache.storage.granulekv.multigpu.connector import (
        MultiGPUConnector,
    )
    from sglang.srt.mem_cache.storage.granulekv.runtime import GranuleKVRuntime
    from sglang.srt.mem_cache.storage.granulekv.sparse_session import SparseSession
    from sglang.srt.mem_cache.storage.granulekv.sparse_attention import CompactAttention
    from sglang.srt.mem_cache.storage.granulekv.sparse_execution import (
        SynchronousSparseExecutor,
    )
    from sglang.srt.mem_cache.storage.granulekv.sparse_residency import LayerResidency
    from sglang.srt.mem_cache.storage.granulekv.sparse_mixed import MixedSparseTransport
    from sglang.srt.mem_cache.storage.granulekv.sparse_tail import TailWriteback

    spans, gpu, context, ready = [], [], {}, {}
    origin = None
    active = False

    def event(stream=None):
        e = torch.cuda.Event(enable_timing=True)
        e.record(stream)
        return e

    def wrap(cls, name, tag, fields=None, stream=False, minimum=0):
        old = getattr(cls, name)

        @wraps(old)
        def measured(self, *args, **kw):
            if not active:
                return old(self, *args, **kw)
            previous = context.copy()
            if fields:
                context.update(fields(self, *args, **kw))
            attrs = context.copy()
            if stream:
                target = stream(self) if callable(stream) else None
                start = event(target)
            begin = now()
            try:
                return old(self, *args, **kw)
            finally:
                end = now()
                if end - begin >= minimum:
                    spans.append((tag, begin, end, attrs))
                if stream:
                    gpu.append((tag, start, event(target), attrs))
                context.clear()
                context.update(previous)

        setattr(cls, name, measured)

    def batch_fields(self, batch, *a, **kw):
        return dict(
            rids=[r.rid for r in batch.reqs],
            mode=batch.forward_mode.name,
            step=[len(r.output_ids) for r in batch.reqs],
        )

    def layer_fields(self, *a, **kw):
        return dict(
            rid=self.state.owner.request,
            layer=a[0] if len(a) == 2 else a[1],
            seq=self.state.step,
        )

    def queue(self, scheduler, running_batch):
        return dict(queue=len(scheduler.waiting_queue), running=len(running_batch.reqs))

    def begin(self, scheduler, running_batch):
        nonlocal active, origin
        if scheduler.waiting_queue and not active:
            # A single reference per rank. No stream wait is introduced in the hot path.
            origin = (now(), event())
            active = True
        return admit(self, scheduler, running_batch)

    wrap(TPCoordinator, "prepare_restore_batch", "admit", queue, minimum=0.00005)
    admit = TPCoordinator.prepare_restore_batch
    TPCoordinator.prepare_restore_batch = begin
    wrap(
        TPCoordinator, "_candidate_digest", "input_digest", lambda s, r: dict(rid=r.rid)
    )
    wrap(TPCoordinator, "match_request", "radix", lambda s, r: dict(rid=r.rid))
    wrap(TPContext, "gather", "tp_control", lambda s, label, value: dict(action=label))
    wrap(
        TPSharedResources,
        "try_acquire",
        "reserve",
        lambda s, owner, **kw: dict(rid=owner.request),
    )
    wrap(TPCoordinator, "release", "release", lambda s, r: dict(rid=r.rid))
    wrap(Scheduler, "run_batch", "forward", batch_fields)
    wrap(ModelRunner, "forward", "model", stream=True)
    wrap(Scheduler, "process_batch_result", "result", batch_fields)
    wrap(
        SchedulerOutputStreamer,
        "_stream_output_generation",
        "stream",
        lambda s, reqs, *a, **kw: dict(
            rids=[r.rid for r in reqs], tokens=[len(r.output_ids) for r in reqs]
        ),
    )
    wrap(
        SparseSession,
        "restore_prefix",
        "summary",
        lambda s, *a: dict(rid=s.state.owner.request),
    )
    wrap(SparseSession, "plan_layer", "select", layer_fields)
    wrap(SparseSession, "prepare_layer", "prepare", layer_fields)
    wrap(TPSelector, "_selected_pages", "tp_selection_and_copy")
    collective = torch.distributed.all_reduce

    def timed_collective(*args, **kw):
        if not active or "layer" not in context:
            return collective(*args, **kw)
        a = event()
        t = now()
        result = collective(*args, **kw)
        spans.append(("tp_reduce", t, now(), context.copy()))
        gpu.append(("tp_reduce", a, event(), context.copy()))
        return result

    torch.distributed.all_reduce = timed_collective
    wrap(SparseSelector, "_selected_pages", "mask_to_host")
    wrap(
        CompactAttention,
        "run",
        "attention",
        lambda s, q, pool, layer_id, *a, **kw: dict(layer=layer_id),
        True,
    )
    wrap(LayerResidency, "reserve_working_set", "working_set")
    wrap(MixedSparseTransport, "wait_gpu", "gpu_wait")
    wrap(MixedSparseTransport, "progress", "transfer_wait", minimum=0.00001)

    def rolling(obj, plan, layer, room):
        if not active:
            return
        predicted = plan.predicted[layer - plan.start]
        counts = dict(
            hit=0,
            pending=0,
            host_unready=0,
            full=0,
            eligible=0,
            empty=int(not predicted),
        )
        for index in predicted:
            p = obj.lease.ledgers[layer].pages[obj.keys[index]]
            if p.gpu_ready:
                counts["hit"] += 1
            elif p.pending:
                counts["pending"] += 1
            elif not p.host_ready:
                counts["host_unready"] += 1
            elif p.gpu_slot is None and not room:
                counts["full"] += 1
            else:
                room -= int(p.gpu_slot is None)
                counts["eligible"] += 1
        t = now()
        spans.append(
            ("rolling", t, t, dict(counts, layer=layer, rid=obj.request.owner.request))
        )

    policy.VllmMixPrefetch.rolling_probe = staticmethod(rolling)
    wrap(policy.VllmMixPrefetch, "_wait_pending", "join", minimum=0.00005)
    wrap(
        policy.VllmMixPrefetch,
        "_arm",
        "window",
        lambda s, start: dict(window=start, rid=s.request.owner.request),
        minimum=0.00003,
    )
    wrap(
        SynchronousSparseExecutor,
        "submit_h2d",
        "h2d",
        lambda s, tickets: dict(pages=len(tickets)),
        lambda s: s.transport.host_to_device_stream,
    )
    wrap(
        SynchronousSparseExecutor,
        "enqueue_backup",
        "d2h",
        lambda s, item, *a: dict(layer=item.layer, rid=item.request.owner.request),
        lambda s: s.transport.device_to_host_stream,
    )
    wrap(
        TailWriteback,
        "persist",
        "tail",
        lambda s, session, page: dict(page=page, rid=session.state.owner.request),
    )
    wrap(GranuleKVRuntime, "drain", "drain")
    wrap(
        GranuleKVRuntime,
        "read_sparse_async",
        "read_plan",
        lambda s, rid, reads, *a, **k: dict(pages=len(reads), window=reads[0].layer),
    )
    old_try = TPSharedResources.try_acquire

    def capacity(self, owner, **kw):
        t = now()
        keys = kw["record"].keys[: kw["history_tokens"] // 16]
        free = self.admission.auxiliary_capacity - self.admission.auxiliary_reserved
        n = len(self.active)
        result = old_try(self, owner, **kw)
        if active:
            fields = dict(
                rid=owner.request,
                accepted=result is not None,
                active=n,
                auxiliary_free=free,
                history_pages=len(keys),
                gpu_pages=self.gpu_pages,
            )
            if result is None:
                pages, work = self.admission.requirements(
                    prompt_tokens=kw["prompt_tokens"],
                    max_output_tokens=kw["max_output_tokens"],
                )
                fields["reason"] = (
                    "gpu"
                    if work * (n + 1) > self.gpu_pages
                    else "auxiliary"
                    if self.admission.auxiliary_bytes(pages) > free
                    else "backing_or_peer"
                )
            spans.append(("capacity", t, now(), fields))
        return result

    TPSharedResources.try_acquire = capacity
    original_submit = MultiGPUConnector.submit
    original_status = MultiGPUConnector.status
    original_poll = GranuleKVRuntime._poll_reads
    original_read = GranuleKVRuntime.read_sparse_async

    def read(self, *args, **kw):
        t = now()
        fut = original_read(self, *args, **kw)
        fut.trace_info = (t, context.copy())
        return fut

    def poll(self):
        if active:
            for handle, fut, _ in self.active_reads:
                if hasattr(fut, "trace_info"):
                    t, attrs = fut.trace_info
                    del fut.trace_info
                    spans.append(
                        (
                            "enqueue_to_submit",
                            t,
                            max(t, handle.submitted_at),
                            dict(
                                attrs,
                                handle=str(handle.request_id),
                                depth=len(self.active_reads),
                            ),
                        )
                    )
        return original_poll(self)

    def submit(self, d):
        t = now()
        h = original_submit(self, d)
        if active:
            spans.append(
                ("submit", t, now(), dict(handle=str(h.request_id), op=h.operation))
            )
        return h

    def status(self, h):
        st = original_status(self, h)
        if active and not h.operation:
            targets = ready.setdefault(h.request_id, set())
            for attr in ("gpu_ready", "host_ready", "ready"):
                if getattr(st, attr) and attr not in targets:
                    targets.add(attr)
                    spans.append(
                        (attr, h.submitted_at, now(), dict(handle=str(h.request_id)))
                    )
        return st

    GranuleKVRuntime.read_sparse_async = read
    GranuleKVRuntime._poll_reads = poll
    MultiGPUConnector.submit = submit
    MultiGPUConnector.status = status
    original = Scheduler.granulekv_experiment

    def report(self, action, report_path=None):
        nonlocal active, origin
        result = original(self, action, report_path)
        sparse = self.tree_cache.granulekv_sparse
        if (
            active
            and action == "status"
            and sparse.tp_context.in_control
            and report_path
        ):
            active = False
            base, anchor = origin
            torch.cuda.synchronize()  # The idle RPC already drained every request.
            for tag, a, b, attrs in gpu:
                spans.append(
                    (
                        "cuda_" + tag,
                        base + anchor.elapsed_time(a) / 1000,
                        base + anchor.elapsed_time(b) / 1000,
                        attrs,
                    )
                )
            Path(str(report_path) + ".spans").write_text(
                json.dumps(spans, separators=(",", ":"))
            )
            gpu.clear()
            spans.clear()
            ready.clear()
            origin = None
        return result

    Scheduler.granulekv_experiment = report
