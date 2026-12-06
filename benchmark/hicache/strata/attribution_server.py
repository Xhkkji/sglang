"""Opt-in single-rank native HiCache attribution; not a performance server.

Set STRATA_ATTRIBUTION_OUTPUT to a new JSONL path. Pass normal launch_server
arguments (TP1). Forward hooks run on the engine's actual forward stream,
including overlap and graph execution. Hooks preserve native IO,
waits and policy decisions. CUDA events are queried on later scheduler passes:
no synchronize(), KV/logit readback, forced delay or eviction is introduced.
Event recording, queries and JSON logging still perturb timing. Compare HTTP
latency with a separate uninstrumented server, never call this zero-overhead.
"""

import atexit
import json
import os
import runpy
import time

import torch

from sglang.srt.managers import strata_delay_hit, strata_hicache
from sglang.srt.managers.cache_controller import LayerLoadingEvent
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.strata_bubble import PrefillHold
from sglang.srt.managers.strata_bubble_cost import (
    BubbleCosts,
    exposed_stall_ms,
    forward_shape,
)
from sglang.srt.mem_cache.l2_transfer import L2TransferEngine
from sglang.srt.model_executor.model_runner import ModelRunner

ORIGIN = None
PENDING = []
ROWS = []
RUN = {}
LOAD_IDS = {}
NEXT_LOAD = 0
HANDLE = None


def event():
    value = torch.cuda.Event(enable_timing=True)
    value.record()
    return value


def origin():
    global ORIGIN
    if ORIGIN is None:
        ORIGIN = event()
    return ORIGIN


def emit(kind, **values):
    ROWS.append(dict(kind=kind, host_ns=time.monotonic_ns(), **values))


def interval(kind, begin, end, **values):
    PENDING.append((kind, begin, end, values))


def flush():
    global PENDING, HANDLE
    if ORIGIN is not None and ORIGIN.query():
        remaining = []
        for kind, begin, end, values in PENDING:
            if end.query():
                emit(
                    kind,
                    start_ms=ORIGIN.elapsed_time(begin),
                    end_ms=ORIGIN.elapsed_time(end),
                    duration_ms=begin.elapsed_time(end),
                    **values,
                )
            else:
                remaining.append((kind, begin, end, values))
        PENDING = remaining
    if ROWS:
        if HANDLE is None:
            HANDLE = open(os.environ["STRATA_ATTRIBUTION_OUTPUT"], "x", buffering=1)
        HANDLE.write("".join(json.dumps(row) + "\n" for row in ROWS))
        ROWS.clear()


def batch_view(batch):
    if batch is None:
        return {}
    return dict(
        requests=[r.rid for r in batch.reqs],
        mode=str(batch.forward_mode),
        consumer=getattr(batch, "hicache_consumer_index", -1),
    )


old_load = L2TransferEngine.submit_host_to_device
old_backup = L2TransferEngine.submit_device_to_host
old_wait = LayerLoadingEvent.wait
old_forward = ModelRunner.forward
old_run = Scheduler.run_batch
old_schedule = Scheduler.get_next_batch_to_run
old_retain = PrefillHold.retain
old_choose = PrefillHold.choose
old_can_fill = BubbleCosts.can_fill
old_abort = Scheduler.abort_request


def abort(self, request):
    hold = self.strata_prefill_hold
    held = hold.batch if hold is not None else None
    emit(
        "abort",
        retained_matches=[r.rid for r in held.reqs if request.matches(r.rid)]
        if held is not None
        else [],
    )
    return old_abort(self, request)


def load(self, transfers, **kwargs):
    global NEXT_LOAD
    origin()
    load_id = NEXT_LOAD
    NEXT_LOAD += 1
    owner = getattr(kwargs.get("on_layer_done"), "__self__", None)
    if owner is not None:
        LOAD_IDS[id(owner)] = load_id
    wall, cpu = time.perf_counter(), time.thread_time()
    result = old_load(self, transfers, **kwargs)
    emit(
        "h2d_submit",
        load_id=load_id,
        tokens=sum(len(t.host_indices) for t in transfers),
        wall_ms=(time.perf_counter() - wall) * 1000,
        cpu_ms=(time.thread_time() - cpu) * 1000,
    )
    interval(
        "h2d",
        result.start_event,
        result.finish_event,
        load_id=load_id,
        tokens=sum(len(t.host_indices) for t in transfers),
    )
    return result


def backup(self, transfers):
    origin()
    result = old_backup(self, transfers)
    interval(
        "d2h",
        result.start_event,
        result.finish_event,
        tokens=sum(len(t.host_indices) for t in transfers),
    )
    return result


def wait(self, layer):
    origin()
    pending_at_host = not self.load_events[layer].query()
    begin = event()
    result = old_wait(self, layer)
    end = event()
    # This stream interval bounds the native wait plus event/launch overhead.
    # Host-pending does not imply the GPU eventually stalls for the whole gap.
    interval(
        "layer_wait",
        begin,
        end,
        load_id=LOAD_IDS.get(id(self)),
        layer=layer,
        pending_at_host=pending_at_host,
        **RUN,
    )
    return result


def forward(self, batch, *args, **kwargs):
    origin()
    begin = event()
    result = old_forward(self, batch, *args, **kwargs)
    interval(
        "forward",
        begin,
        event(),
        decode=batch.forward_mode.is_decode(),
        cuda_graph=bool(result.can_run_graph),
        batch_size=batch.batch_size,
        extend_tokens=getattr(batch, "extend_num_tokens", None),
        **RUN,
    )
    return result


def run(self, batch, *args, **kwargs):
    global RUN
    RUN = batch_view(batch)
    return old_run(self, batch, *args, **kwargs)


def schedule(self, *args, **kwargs):
    flush()  # Logging/query time excluded from scheduler wall/thread CPU measurements.
    queued = len(self.waiting_queue)
    wall, cpu = time.perf_counter(), time.thread_time()
    result = old_schedule(self, *args, **kwargs)
    wall_ms, cpu_ms = (
        (time.perf_counter() - wall) * 1000,
        (time.thread_time() - cpu) * 1000,
    )
    batch = result.batch_to_run
    if queued or batch is not None:
        emit(
            "schedule",
            queued=queued,
            wall_ms=wall_ms,
            cpu_ms=cpu_ms,
            **batch_view(batch),
        )
    return result


def retain(self, batch):
    result = old_retain(self, batch)
    emit("bubble_retain", **batch_view(batch))
    return result


def choose(self, load_done, can_decode):
    held = batch_view(self.batch)
    result = old_choose(self, load_done, can_decode)
    emit("bubble_resume" if result is not None else "bubble_continue", **held)
    return result


def can_fill(self, prefill, decode, ratio):
    result = old_can_fill(self, prefill, decode, ratio)
    load = prefill.strata_bubble_load
    p = self.samples.get(forward_shape(prefill), ())
    d = self.samples.get(forward_shape(decode, next_decode=True), ())
    ready = load.ready_layers() if load is not None else None
    emit(
        "bubble_decision",
        allowed=result,
        ratio=ratio,
        host_tokens=load.tokens if load is not None else 0,
        compute_tokens=sum(prefill.extend_lens),
        ready_layers=ready,
        prefill_samples=list(p),
        decode_samples=list(d),
        load_ms_per_token=list(self.load_ms_per_token),
        # A later diagnostic query can observe more completed layers than the
        # decision itself. This field explains scale, not an atomic replay.
        estimated_slack_ms=(
            exposed_stall_ms(
                load.tokens * min(self.load_ms_per_token),
                max(p),
                len(load.layer_events),
                ready,
            )
            if load is not None and p and self.load_ms_per_token
            else None
        ),
        **batch_view(prefill),
    )
    return result


def timed_policy(module, name):
    original = getattr(module, name)

    def wrapped(*args, **kwargs):
        wall, cpu = time.perf_counter(), time.thread_time()
        result = original(*args, **kwargs)
        values = {}
        if name == "partition_delay_hits":
            values = dict(runnable=len(result[0]), deferred=len(result[1]))
        emit(
            name,
            wall_ms=(time.perf_counter() - wall) * 1000,
            cpu_ms=(time.thread_time() - cpu) * 1000,
            **values,
        )
        return result

    setattr(module, name, wrapped)


L2TransferEngine.submit_host_to_device = load
L2TransferEngine.submit_device_to_host = backup
LayerLoadingEvent.wait = wait
ModelRunner.forward = forward
Scheduler.run_batch = run
Scheduler.get_next_batch_to_run = schedule
Scheduler.abort_request = abort
PrefillHold.retain = retain
PrefillHold.choose = choose
BubbleCosts.can_fill = can_fill
timed_policy(strata_delay_hit, "partition_delay_hits")
timed_policy(strata_hicache, "snapshot_candidates")
atexit.register(flush)

if __name__ == "__main__":
    runpy.run_module("sglang.launch_server", run_name="__main__")
