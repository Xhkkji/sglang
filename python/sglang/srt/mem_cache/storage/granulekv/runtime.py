"""Engine-owned CPU writeback and policy-directed restoration.

Only this worker submits and queries the independent GranuleKV client. Callers own allocation/lease lifetimes;
Future completion is the boundary after which those owners may be released.
"""

import itertools
import json
import os
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from pathlib import Path
from queue import PriorityQueue, Empty
from threading import Thread

import torch

from .config import load_config, verify_bound_device
from .layout import HostLayout, Layout, mixed_descriptors
from .policy import GranuleKVPolicy
from .store import BlockStore

_ACTIVE = []
_QUARANTINE = []


def close_active_linkers():
    for runtime in list(_ACTIVE):
        runtime.close()


@dataclass
class RestoreState:
    generation: int
    layers: int
    gpu_valid: set = field(default_factory=set)
    host_valid: set = field(default_factory=set)
    complete: bool = False

    def publish(self):
        expected = set(range(self.layers))
        if self.gpu_valid != expected or self.host_valid != expected:
            raise RuntimeError("Cannot publish partially restored KV")
        self.complete = True


def outside_writable_slots(config, page_bytes, capacity, writable):
    """Reserve whole slots only. Never reuse a page straddling a protected bank."""
    base, length = config["ssd_offset"], config["ssd_bytes"]
    start, count = writable
    if not base <= start < start + count <= base + length:
        raise ValueError("invalid write lease")
    first = (start - base + page_bytes - 1) // page_bytes
    end = (start + count - base) // page_bytes
    if not 0 <= first < end <= capacity:
        raise ValueError("empty write lease")
    return set(range(first)).union(range(end, capacity))


class GranuleKVRuntime:
    def __init__(self, pool, host_pool, page_size, *, store_factory=BlockStore):
        self.store_factory = store_factory
        self.policy = GranuleKVPolicy.from_env()
        self.config = load_config()
        verify_bound_device(self.config)
        self.pool, self.host_pool, self.page_size = pool, host_pool, page_size
        self.tasks = PriorityQueue()
        self.sequence = itertools.count()
        self.generation = 0
        self.fatal = None
        self.closed = self.dma_closed = False
        self.initialized = Future()
        self.stats = dict(
            cpu_write_bytes=0,
            cpu_read_bytes=0,
            gpu_read_bytes=0,
            mixed_restores=0,
            dense_restores=0,
            history_h2d_bytes=0,
            host_restores=0,
        )
        self.connector = pool.granulekv_daemon
        self.config = dict(self.connector.config)
        self.active_reads = []
        self.thread = Thread(target=self._worker, name="granulekv-io", daemon=True)
        _ACTIVE.append(self)
        self.thread.start()
        try:
            self.initialized.result(timeout=120)
        except BaseException:
            self.tasks.put((2, next(self.sequence), "close", None, None))
            self.thread.join(timeout=90)
            if self.thread.is_alive() or not self.dma_closed:
                _QUARANTINE.append(self)
            else:
                _ACTIVE.remove(self)
            raise

    def check(self):
        if self.fatal is not None:
            raise RuntimeError(
                "GranuleKV I/O failed; refusing stale KV"
            ) from self.fatal
        if self.closed:
            raise RuntimeError("GranuleKV runtime is closed")

    def _worker(self):
        io = None
        try:
            torch.cuda.set_device(self.pool.k_buffer[0].device)
            io = self.connector
            self.io = io
            self.gpu = Layout(self.pool, self.page_size, io)
            self.host = HostLayout(self.host_pool, self.gpu, io)
            self.store = self.store_factory(self.config["ssd_bytes"] // self.gpu.page_bytes)
            from .persistent_prefix import excluded_slots, registry
            excluded = excluded_slots(self.config, self.gpu.page_bytes, self.store.capacity, registry())
            if hasattr(io, "corpus_build"):
                from granulekv.multigpu.g202 import PAGE_BYTES, POOL_END
                expected = POOL_END
                if getattr(io, "mapped_scratch", False):
                    from granulekv.multigpu.g202_extents import RANK_SIZE
                    expected = RANK_SIZE // PAGE_BYTES
                if self.gpu.page_bytes != PAGE_BYTES or self.store.capacity != expected:
                    raise ValueError("unexpected TP2 corpus geometry")
            if hasattr(io, "write_range"):
                excluded.update(outside_writable_slots(self.config, self.gpu.page_bytes,
                                                       self.store.capacity, io.write_range))
            self.store.exclude(excluded)
            self.stream = torch.cuda.Stream()
            io.start()
            self.initialized.set_result(None)
            while True:
                self._poll_reads()
                try:
                    task = self.tasks.get(timeout=.001)
                    priority, _, kind, args, future = task
                except Empty:
                    continue
                try:
                    if kind == "close":
                        self._barrier()
                        break
                    try:
                        self.check()
                        if kind == "sparse_read":
                            # Only the TP2 four-window experiment reserves a slot.
                            # Requeue the same sequence before waiting on CUDA:
                            # demand traffic can pass, but a later drain cannot.
                            if priority and self._defer_speculation(io.client):
                                self.tasks.put(task)
                                time.sleep(.0005)
                                continue
                            descriptors, events = args
                            for event in events:
                                event.synchronize()
                            while not io.client.available_request_slots:
                                self._poll_reads()
                                time.sleep(.0005)
                            handle = io.submit(descriptors)
                            self.active_reads.append((handle, future, descriptors))
                            if clock := getattr(future, "read_clock", None):
                                clock.submit(handle)
                        else:
                            result = getattr(self, "_" + kind)(*args)
                            future.set_result(result)
                    except BaseException as exc:
                        self.fatal = exc
                        future.set_exception(exc)
                finally:
                    self.tasks.task_done()
        except BaseException as exc:
            self.fatal = exc
            for _, pending, _ in self.active_reads:
                if not pending.done():
                    pending.set_exception(exc)
            if not self.initialized.done():
                self.initialized.set_exception(exc)
        finally:
            if io is not None:
                try:
                    io.close()
                    self.dma_closed = True
                    receipt = os.environ.get("SGLANG_GRANULEKV_CLOSED_RECEIPT")
                    if receipt and hasattr(io, "identity"):
                        receipt += f".rank-{io.identity['rank']}"
                    if receipt:
                        Path(receipt).write_text(
                            json.dumps(dict(pid=os.getpid(), dma_closed=True)) + "\n"
                        )
                except BaseException as exc:
                    self.fatal = exc
                    _QUARANTINE.append(self)

    def _defer_speculation(self, client):
        return (getattr(self, "reserve_demand_slot", False)
                and client.available_request_slots <= 1)

    def _submit(self, kind, *args, priority=0):
        self.check()
        future = Future()
        future.gpu_ready = future.host_ready = False
        # No Future.cancel(): a canceled caller cannot revoke already submitted DMA.
        future.set_running_or_notify_cancel()
        if kind == "sparse_read" and (factory := getattr(self, "read_clock_factory", None)):
            future.read_clock = factory()
        self.tasks.put((priority, next(self.sequence), kind, args, future))
        return future

    def _execute(self, descriptors):
        host_region = self.host.regions[0][0][0].region_id
        for op, region in zip(descriptors["operations"], descriptors["region_ids"]):
            if op not in (0, 1) or (op == 1 and region != host_region):
                raise ValueError("SSD writes must originate in CPU memory")
        while not self.connector.client.available_request_slots:
            self._poll_reads()
            time.sleep(.0005)
        handle = self.connector.submit(descriptors)
        while not self.connector.status(handle).ready:
            self._poll_reads()
            time.sleep(.0005)
        self.connector.client.complete(handle)
        self._record_io(descriptors)

    def _record_io(self, descriptors):
        if hasattr(descriptors, "record"):
            descriptors.record(self.stats)
            return
        host_region = self.host.regions[0][0][0].region_id
        for op, region, size in zip(descriptors["operations"], descriptors["region_ids"], descriptors["lengths"]):
            self.stats["cpu_write_bytes" if op else "cpu_read_bytes" if region == host_region else "gpu_read_bytes"] += size

    def _poll_reads(self):
        remaining = []
        for handle, future, descriptors in self.active_reads:
            status = self.connector.status(handle)
            clock = getattr(future, "read_clock", None)
            if clock is not None:
                clock.observe(status)
            future.gpu_ready = status.gpu_ready
            future.host_ready = status.host_ready
            if status.ready:
                self.connector.client.complete(handle)
                self._record_io(descriptors)
                if clock is not None:
                    clock.complete = time.monotonic()
                future.set_result(True)
            else:
                remaining.append((handle, future, descriptors))
        self.active_reads = remaining

    def write_async(self, keys, host_indices):
        self.check()
        reservation = self.store.reserve(keys)
        if reservation is None:
            result = Future()
            result.set_result(False)
            return result
        return self._submit(
            "write", list(keys), host_indices.clone(), reservation,
            priority=0 if getattr(self, "reserve_demand_slot", False) else 1
        )

    def _write(self, keys, host_indices, reservation):
        selected = [i for i, key in enumerate(keys) if key in reservation]
        if selected:
            indices = host_indices.reshape(-1, self.page_size)[selected].flatten()
            slots = [reservation[keys[i]] for i in selected]
            try:
                for layer in range(self.gpu.layers):
                    self._execute(
                        self.host.descriptors(
                            indices, slots, layer, self.config["ssd_offset"], 1
                        )
                    )
            except BaseException:
                # Keep reservations/owners on I/O failure until close establishes quiescence.
                raise
            self.store.commit(reservation, True)
        return True

    def restore(self, rid, keys, gpu_indices, host_indices, ready, fence=None):
        slots = self.store.locations(rid, keys)
        return self._submit(
            "restore", slots, gpu_indices, host_indices, ready, fence
        ).result(timeout=120)

    def read_sparse_async(self, rid, reads, ready, *, speculative=False):
        """Read a layer window into leased sparse CPU/GPU destinations.

        The engine owns SSD leases and destination tickets through completion.
        Completion only establishes the supplied destinations, never a complete
        radix prefix. This API is not used by the existing fixed-layer restore.
        """
        self.check()
        reads = tuple(reads)
        slots = self.store.locations(rid, [read.key for read in reads])
        from .sparse_io import read_descriptors

        limit = getattr(getattr(self, "connector", None), "read_limit", 16)
        if limit == 16:
            descriptors = read_descriptors(
                self.gpu, self.host, reads, slots, self.config["ssd_offset"]
            )
        else:
            from .readv import plan
            descriptors = plan(self.gpu, self.host, reads, slots,
                               self.config["ssd_offset"], self.config["ssd_bytes"], limit)
        # Demand reads keep priority 0; bounded speculation yields to correction.
        return self._submit("sparse_read", descriptors, tuple(ready),
                            priority=1 if speculative else 0)

    def _sparse_read(self, descriptors, ready):
        for event in ready:
            event.synchronize()
        self._execute(descriptors)
        return True

    def _restore(self, slots, gpu_indices, host_indices, ready, fence):
        ready.synchronize()
        if fence is not None:
            fence.synchronize()
        state = RestoreState(self.generation, self.gpu.layers)
        direct = self.policy.direct_layers(self.gpu.layers)
        self._execute(
            mixed_descriptors(
                self.gpu,
                self.host,
                gpu_indices,
                host_indices,
                slots,
                self.config["ssd_offset"],
                direct,
            )
        )
        state.gpu_valid.update(range(direct))
        state.host_valid.update(range(direct, self.gpu.layers))
        with torch.cuda.stream(self.stream):
            host_gpu_indices = host_indices.to(gpu_indices.device)
            for layer in range(direct, self.gpu.layers):
                self.host_pool.load_to_device_per_layer(
                    self.pool, host_gpu_indices, gpu_indices, layer, "kernel"
                )
            # Complete the CPU copy before exposing it as a normal HiCache page.
            # Prefix KV is immutable; only the directly restored layers need D2H.
            for layer in range(direct):
                self.host_pool.k_buffer[layer].index_copy_(
                    0, host_indices, self.pool.k_buffer[layer][gpu_indices].to("cpu")
                )
                self.host_pool.v_buffer[layer].index_copy_(
                    0, host_indices, self.pool.v_buffer[layer][gpu_indices].to("cpu")
                )
        self.stream.synchronize()
        self.stats["history_h2d_bytes"] += len(slots) * sum(
            self.gpu.layer_bytes[direct:]
        )
        state.gpu_valid.update(range(direct, self.gpu.layers))
        state.host_valid.update(range(direct))
        state.publish()
        self.stats[
            "dense_restores" if self.policy.name == "dense" else "mixed_restores"
        ] += 1
        return state

    def read_host(self, keys, host_indices):
        rid = ("host-read", next(self.sequence))
        lengths = self.store.lookup(rid, keys)
        count = lengths[-1] if lengths else 0
        if not count:
            self.store.release(rid)
            return [False] * len(keys)
        slots = self.store.locations(rid, keys[:count])
        try:
            self._submit(
                "read_host", slots, host_indices[: count * self.page_size]
            ).result(timeout=120)
        except BaseException:
            # In-flight/error leases are retained until DMA-safe close.
            raise
        self.store.release(rid)
        return [True] * count + [False] * (len(keys) - count)

    def _read_host(self, slots, indices):
        for layer in range(self.gpu.layers):
            self._execute(
                self.host.descriptors(
                    indices, slots, layer, self.config["ssd_offset"], 0
                )
            )
        self.stats["host_restores"] += 1

    def _barrier(self):
        while self.active_reads:
            self._poll_reads()
            time.sleep(.0005)
        return None

    def drain(self):
        self._submit("barrier", priority=1).result(timeout=120)
        self.check()

    def reset(self):
        self.drain()
        for rid in list(self.store.leases):
            self.store.release(rid)
        self.store.reset()
        self.generation += 1

    def close(self):
        if self.closed:
            return
        self.tasks.put((2, next(self.sequence), "close", None, None))
        self.thread.join(timeout=90)
        if self.thread.is_alive() or not self.dma_closed:
            _QUARANTINE.append(self)
            raise RuntimeError(
                "GranuleKV cannot establish DMA quiescence; retain owners"
            ) from self.fatal
        self.closed = True
        if self in _ACTIVE:
            _ACTIVE.remove(self)
