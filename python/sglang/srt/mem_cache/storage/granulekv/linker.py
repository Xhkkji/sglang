"""Direct SSD linker. One thread owns the native runtime and its CUDA context."""

import itertools
import json
import logging
import os
import time
from concurrent.futures import Future
from pathlib import Path
from queue import Empty, PriorityQueue, Queue
from threading import RLock, Thread

import torch

from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.unified_cache.unified_cache_linker import UnifiedCacheLinker

from .config import load_config, verify_bound_device
from .layout import Layout
from .ownership import claim_device
from .store import BlockStore

logger = logging.getLogger(__name__)
# Failed teardown must not release the Python owners of DMA-addressed allocations.
_QUARANTINE = []
_ACTIVE_LINKERS = []


def close_active_linkers():
    """Also covers Scheduler.__init__ failing after the linker was attached."""
    for linker in list(_ACTIVE_LINKERS):
        linker.close()


class LayerCounter:
    def __init__(self, layers):
        self.layers = layers
        self.consumer_index = -1
        self.next_index = 0
        self.batches = {}
        self.completed_through = -1
        self.completed = set()
        self.lock = RLock()

    def update_producer(self):
        with self.lock:
            index = self.next_index
            self.next_index += 1
            self.batches[index] = [Future() for _ in range(self.layers)]
            return index

    def set_consumer(self, index):
        self.consumer_index = index

    def complete(self, index, layer):
        with self.lock:
            self.batches[index][layer].set_result(None)
            if all(f.done() and f.exception() is None for f in self.batches[index]):
                del self.batches[index]
                self.completed.add(index)
                while self.completed_through + 1 in self.completed:
                    self.completed_through += 1
                    self.completed.remove(self.completed_through)

    def fail(self, index, error):
        with self.lock:
            for future in self.batches.get(index, []):
                if not future.done():
                    future.set_exception(error)

    def wait_until(self, layer):
        if self.consumer_index < 0:
            return
        with self.lock:
            if (
                self.consumer_index <= self.completed_through
                or self.consumer_index in self.completed
            ):
                return
            futures = self.batches.get(self.consumer_index)
        if futures is None:
            raise RuntimeError("Missing GranuleKV layer dependency")
        futures[layer].result(timeout=60)
        # Completed batches are represented by a watermark, also safe for replay.

    def wait_for_graph(self):
        # Captured graphs bypass Python KV getters; wait before graph replay.
        self.wait_until(self.layers - 1)

    def reset(self):
        with self.lock:
            self.batches.clear()
            self.completed.clear()
            self.completed_through = self.next_index - 1
            self.consumer_index = -1


class GranuleKVLinker(UnifiedCacheLinker):
    def __init__(self, server_args, params):
        self.config = load_config()
        verify_bound_device(self.config)
        self.pool = params.token_to_kv_pool_allocator.get_kvcache()
        self.page_size = params.page_size
        self.layer_done_counter = LayerCounter(self.pool.layer_num)
        self.pending = {}
        self.loading = set()
        self.lock = RLock()
        self.tasks = PriorityQueue()
        self.sequence = itertools.count()
        self.completed_loads = Queue()
        self.completed_offloads = Queue()
        self.fatal = None
        self.closed = False
        self.dma_closed = False
        self.initialized = Future()
        self.stats = dict(read_bytes=0, write_bytes=0, reads=0, writes=0)
        self.device_claim = claim_device()
        self.thread = Thread(target=self._worker, name="granulekv-io", daemon=True)
        _ACTIVE_LINKERS.append(self)
        self.thread.start()
        try:
            self.initialized.result(timeout=120)
        except BaseException:
            self._put(2, "close", None)
            self.thread.join(timeout=90)
            if self.thread.is_alive():
                _QUARANTINE.append(self)
            raise
        self.pool.register_layer_transfer_counter(self.layer_done_counter)

    def _check(self):
        if self.fatal is not None:
            raise RuntimeError(
                "GranuleKV I/O failed; refusing stale KV"
            ) from self.fatal
        if self.closed:
            raise RuntimeError("GranuleKV linker is closed")

    @staticmethod
    def _transfer(transfers):
        if len(transfers) != 1 or transfers[0].name != PoolName.KV:
            raise ValueError("GranuleKV v1 supports only the full KV pool")
        return transfers[0]

    def _put(self, priority, kind, payload):
        self.tasks.put((priority, next(self.sequence), kind, payload))

    def _worker(self):
        io = None
        try:
            torch.cuda.set_device(self.pool.k_buffer[0].device)
            from granulekv.io import GranuleKVIO

            io = GranuleKVIO(
                ssd_list=(0,),
                request_capacity=1024,
                region_capacity=2 * self.pool.layer_num,
                queue_depth=64,
                num_queues=2,
            )
            io.set_allowed_range(self.config["ssd_offset"], self.config["ssd_bytes"])
            self.io = io
            self.layout = Layout(self.pool, self.page_size, io)
            self.store = BlockStore(self.config["ssd_bytes"] // self.layout.page_bytes)
            self.stream = torch.cuda.Stream()
            self.initialized.set_result(None)
            while True:
                _, _, kind, payload = self.tasks.get()
                try:
                    if kind == "close":
                        break
                    if self.fatal is not None:
                        self._fail_task(kind, payload, self.fatal)
                        continue
                    try:
                        if kind == "read":
                            self._read(*payload)
                        elif kind == "write":
                            self._write(*payload)
                    except BaseException as exc:
                        self.fatal = exc
                        self._fail_task(kind, payload, exc)
                finally:
                    self.tasks.task_done()
        except BaseException as exc:
            self.fatal = exc
            if not self.initialized.done():
                self.initialized.set_exception(exc)
        finally:
            if io is not None:
                try:
                    io.close()
                    self.dma_closed = True
                    receipt = os.environ.get("SGLANG_GRANULEKV_CLOSED_RECEIPT")
                    if receipt:
                        Path(receipt).write_text(
                            json.dumps(dict(pid=os.getpid(), dma_closed=True)) + "\n"
                        )
                except BaseException as exc:
                    self.fatal = exc
                    _QUARANTINE.append((self.pool, io))
                    logger.exception(
                        "GranuleKV teardown could not establish DMA quiescence"
                    )

    def _fail_task(self, kind, payload, error):
        if kind == "read":
            index, pending, _ = payload
            self.layer_done_counter.fail(index, error)
            # Keep GPU pins and SSD leases on failure until explicit drain/reset.
        elif kind == "write":
            # No successful result is published; fatal propagates to scheduler.
            self.completed_offloads.put(False)

    def _execute(self, descriptors):
        count = len(descriptors["operations"])
        for begin in range(0, count, self.io.request_capacity):
            batch = {
                key: value[begin : begin + self.io.request_capacity]
                for key, value in descriptors.items()
            }
            handle = self.io.submit(**batch, stream=self.stream)
            deadline = time.monotonic() + 30
            while handle not in self.io.progress():
                if time.monotonic() > deadline:
                    raise TimeoutError("GranuleKV request exceeded 30 seconds")
                time.sleep(0.0005)
            self.io.finish(handle)
            direction = "read" if batch["operations"][0] == 0 else "write"
            self.stats[direction + "_bytes"] += sum(batch["lengths"])
            self.stats[direction + "s"] += 1

    def _read(self, index, pending, ready):
        ready.synchronize()
        for layer in range(self.layout.layers):
            for rid, transfer in pending.items():
                slots = self.store.locations(rid, transfer.keys)
                self._execute(
                    self.layout.descriptors(
                        transfer.device_indices,
                        slots,
                        layer,
                        self.config["ssd_offset"],
                        0,
                    )
                )
            self.layer_done_counter.complete(index, layer)
        with self.lock:
            for rid in pending:
                self.store.release(rid)
                self.loading.discard(rid)
        self.completed_loads.put(list(pending))
        logger.info(
            "GranuleKV load complete: requests=%s stats=%s", list(pending), self.stats
        )

    def _write(self, transfer, reservation, ready):
        ready.synchronize()
        if reservation:
            selected = [i for i, key in enumerate(transfer.keys) if key in reservation]
            pages = transfer.device_indices.reshape(-1, self.page_size)
            indices = pages[selected].flatten()
            slots = [reservation[transfer.keys[i]] for i in selected]
            for layer in range(self.layout.layers):
                self._execute(
                    self.layout.descriptors(
                        indices, slots, layer, self.config["ssd_offset"], 1
                    )
                )
            self.store.commit(reservation, True)
        self.completed_offloads.put(True)
        logger.info(
            "GranuleKV offload complete: pages=%d stats=%s",
            len(reservation),
            self.stats,
        )

    # A bounded SSD directory may evict pages while the corresponding tree node
    # remains resident. Recheck admission on later touches rather than trusting
    # external_cache_stored as a permanent directory entry.
    revalidate_offloads = True

    def release_lookup(self, rid):
        with self.lock:
            if rid not in self.pending and rid not in self.loading:
                self.store.release(rid)

    def lookup(self, rid, transfers):
        self._check()
        transfer = self._transfer(transfers)
        with self.lock:
            if rid in self.loading or rid in self.pending:
                raise RuntimeError("Cannot replace a lookup lease while loading")
            return self.store.lookup(rid, transfer.keys)

    def load(self, rid, transfers):
        self._check()
        transfer = self._transfer(transfers)
        self.store.locations(rid, transfer.keys)
        with self.lock:
            if rid in self.pending or rid in self.loading:
                raise RuntimeError("Duplicate GranuleKV load")
            self.pending[rid] = transfer
        return True

    def start_layer_wise_loading(self):
        self._check()
        with self.lock:
            if not self.pending:
                return -1
            pending, self.pending = self.pending, {}
            self.loading.update(pending)
        index = self.layer_done_counter.update_producer()
        event = torch.cuda.Event()
        event.record()
        self._put(0, "read", (index, pending, event))
        return index

    def cancel_queued_load(self, rid):
        # Wrapper currently cannot atomically roll back inserted tree pages.
        # Drain canceled loads, retaining its pins until normal completion.
        with self.lock:
            queued = rid in self.pending
            active = rid in self.loading
        if queued:
            self.start_layer_wise_loading()
        elif not active:
            self.store.release(rid)
        return False

    def offload(self, transfers):
        self._check()
        transfer = self._transfer(transfers)
        reservation = self.store.reserve(transfer.keys)
        if reservation is None:
            return False
        event = torch.cuda.Event()
        event.record()
        self._put(1, "write", (transfer, reservation, event))
        return True

    def num_completed_loads(self):
        self._check()
        return self.completed_loads.qsize()

    def pop_completed_load(self):
        self._check()
        return self.completed_loads.get_nowait()

    def num_completed_offloads(self):
        self._check()
        return self.completed_offloads.qsize()

    def pop_completed_offload(self):
        self._check()
        return self.completed_offloads.get_nowait()

    def reset(self):
        self._check()
        self.start_layer_wise_loading()
        self.tasks.join()
        self._check()
        for rid in list(self.store.leases):
            self.store.release(rid)
        self.store.reset()
        self.layer_done_counter.reset()
        for queue in (self.completed_loads, self.completed_offloads):
            while True:
                try:
                    queue.get_nowait()
                except Empty:
                    break

    def close(self):
        if self.closed:
            return
        if self.fatal is None:
            try:
                self.reset()
            except BaseException as exc:
                self.fatal = exc
        self._put(2, "close", None)
        self.thread.join(timeout=90)
        if self.thread.is_alive():
            _QUARANTINE.append(self)
            raise RuntimeError(
                "GranuleKV worker did not drain; keep GPU allocations alive"
            )
        if not self.dma_closed:
            raise RuntimeError(
                "GranuleKV could not establish DMA quiescence"
            ) from self.fatal
        self.closed = True
        self.device_claim.close()
        if self in _ACTIVE_LINKERS:
            _ACTIVE_LINKERS.remove(self)
