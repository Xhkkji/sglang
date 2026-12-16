"""Scheduler-owned HiCache/SSD lifecycle for ordinary single-GPU MHA.

Normal HiCache still owns D2H/H2D and the tree. Only completed host backups
are written to SSD. Restores are deliberately synchronous: neither tree
nor inference sees a page until both copies are complete.
"""

import time
from dataclasses import dataclass

import torch

from sglang.srt.mem_cache.base_prefix_cache import InsertParams
from sglang.srt.mem_cache.unified_cache.cache_action import BackupKV
from sglang.srt.mem_cache.unified_cache.components import LinkerTransferPhase
from sglang.srt.mem_cache.utils import get_hash_str

from .runtime import GranuleKVRuntime
from .storage import GranuleKVStorage


@dataclass
class Hit:
    key: object
    keys: list
    device_length: int
    host: torch.Tensor


class GranuleKVCoordinator:
    def __init__(self, cache):
        self.cache = cache
        self.runtime = GranuleKVRuntime(
            cache.token_to_kv_pool_allocator.get_kvcache(),
            cache.host_pool_group.anchor_entry.host_pool,
            cache.page_size,
        )
        self.storage = GranuleKVStorage(self.runtime)
        self.policy = self.runtime.policy
        self.hits = {}
        self.writes = []
        self.failed_loads = []
        self.last_restore = None
        self.finish_owners = []
        self.last_finished = None

    @staticmethod
    def supported(key):
        # Do not alias salted/LoRA/multimodal prefixes into token-only hashes.
        return key.extra_key is None and key.cache_salt is None and not key.is_bigram

    def backup(self, node_ids):
        for node_id in node_ids:
            node = self.cache.resolve_node_handle(node_id)
            if not self.supported(node.key):
                continue
            spec = self.cache.tree_core.build_storage_backup_spec(node_id, False)
            if spec is None:
                continue
            # HiCache without its stock L3 backend does not populate node hashes.
            # Hash the whole path so splits and GPU-only ancestors cannot change
            # the namespace of a tail page.
            path, current = [], node
            while current.parent is not None:
                path.append(list(current.key))
                current = current.parent
            tokens = [token for part in reversed(path) for token in part]
            keys = get_hash_str(tokens, None, page_size=self.cache.page_size)
            keys = keys[-(len(node.key) // self.cache.page_size) :]
            if not keys or all(self.storage.exists(key) for key in keys):
                continue
            lock = self.cache.inc_host_lock_ref(node_id).to_dec_params()
            try:
                future = self.storage.write_async(keys, spec.host_value)
            except BaseException:
                self.cache.dec_host_lock_ref(node_id, lock)
                raise
            self.writes.append((future, node_id, lock))

    def poll(self):
        self.runtime.check()
        remaining, completed = [], []
        for future, node_id, lock in self.writes:
            if not future.done():
                remaining.append((future, node_id, lock))
                continue
            # On failure retain every owner until close has quiesced DMA.
            future.result()
            completed.append((future, node_id, lock))
        # All completed results are known safe before releasing any locks.
        for future, node_id, lock in completed:
            self.cache.dec_host_lock_ref(node_id, lock)
        self.writes = remaining

    def release_request(self, rid):
        hit = self.hits.pop(rid, None)
        if hit is not None:
            self.cache.host_pool_group.free(hit.host)
        self.runtime.store.release(rid)

    def drain(self):
        """Include D2H acknowledgements that have not submitted their SSD writes yet."""
        self.runtime.check()
        self.cache.cache_controller.start_writing()
        self.cache.writing_check(write_back=True)
        self.runtime.drain()
        self.poll()

    def finish_request(self, req, node_id):
        """Persist computed full pages before request resources can be recycled.

        The caller supplies the page-aligned insertion result, derived from
        effective_kv_committed_len, never the sampled output length.
        """
        from sglang.srt.managers.schedule_batch import FINISH_ABORT

        if req.finished_reason is None or isinstance(req.finished_reason, FINISH_ABORT):
            return
        node = self.cache.resolve_node_handle(node_id)
        if node.parent is None or not self.supported(node.key):
            return
        started = time.perf_counter()
        path = []
        while node.parent is not None:
            path.append(node)
            node = node.parent
        path.reverse()
        # Extra ownership protects the newly inserted suffix as well as the
        # request's already locked prefix. On failure keep it through DMA close.
        owner = (node_id, self.cache.inc_lock_ref(node_id).to_dec_params(), [])
        self.finish_owners.append(owner)
        for node in path:
            if node.backuped:
                owner[2].append(
                    (node.id, self.cache.inc_host_lock_ref(node.id).to_dec_params())
                )
        self.drain()
        for node in path:
            if not node.backuped:
                self.cache._execute_and_commit_kv_backup(BackupKV([node.id]))
                if not node.backuped:
                    raise RuntimeError("GranuleKV finish lacks CPU backup capacity")
                owner[2].append(
                    (node.id, self.cache.inc_host_lock_ref(node.id).to_dec_params())
                )
        self.drain()
        # Previously backed CPU pages may have lost their independent SSD copy.
        self.backup([node.id for node in path])
        self.drain()
        tokens = [token for node in path for token in node.key]
        keys = get_hash_str(tokens, None, page_size=self.cache.page_size)
        if not all(self.storage.exists(key) for key in keys):
            raise RuntimeError("GranuleKV finish did not persist every complete page")
        self.last_finished = dict(
            request_id=req.rid,
            computed_full_tokens=len(tokens),
            keys=keys,
            drain_complete=True,
            elapsed_seconds=time.perf_counter() - started,
        )
        self._release_finish_owner(owner)
        self.finish_owners.remove(owner)

    def _release_finish_owner(self, owner):
        node_id, lock, host_locks = owner
        for host_node, host_lock in reversed(host_locks):
            self.cache.dec_host_lock_ref(host_node, host_lock)
        self.cache.dec_lock_ref(node_id, lock)

    def match(self, key, req, result):
        self.release_request(req.rid)
        self.poll()
        if self.supported(key):
            # SSD LRU eviction is independent of the radix tree. Revisit valid
            # CPU copies on use, rather than keeping a permanent 'stored' bit.
            node = self.cache.resolve_node_handle(result.best_match_node)
            nodes = []
            while node.parent is not None:
                if node.backuped and node.write_through_pending_id is None:
                    nodes.append(node.id)
                node = node.parent
            self.backup(reversed(nodes))
        result = self.policy.match_result(result)
        if result.host_hit_length or not self.supported(key):
            return result
        start = result.device_indices.numel()
        page = self.cache.page_size
        end = len(key) // page * page
        if start >= end:
            return result
        # Host paths must stay contiguous. Let ordinary HiCache finish backing
        # up a GPU ancestor before admitting an SSD tail below it.
        if start:
            ancestor = self.cache.resolve_node_handle(result.last_device_node)
            while ancestor.parent is not None:
                if (
                    not ancestor.backuped
                    or ancestor.write_through_pending_id is not None
                ):
                    return result
                ancestor = ancestor.parent
        keys = get_hash_str(key[:end], None, page_size=page)[start // page :]
        lengths = self.runtime.store.lookup(req.rid, keys)
        count = lengths[-1] if lengths else 0
        if not count:
            self.runtime.store.release(req.rid)
            return result
        # No reclaim here: prefix matching must not invalidate its own result.
        host = self.cache.host_pool_group.alloc(count * page)
        if host is None:
            self.runtime.store.release(req.rid)
            return result
        self.hits[req.rid] = Hit(key[: start + count * page], keys[:count], start, host)
        return result._replace(
            last_host_node=result.best_match_node, host_hit_length=count * page
        )

    def has_hit(self, rid):
        return rid in self.hits

    def load_back(self, req):
        cache = self.cache
        hit = self.hits[req.rid]
        component = cache._components_tuple[0]
        transfer = component.build_external_linker_transfer(
            LinkerTransferPhase.LOAD, None, hit.keys
        )
        if transfer is None:
            self.release_request(req.rid)
            return cache.tree_core.empty_match_result.device_indices, req.last_node
        device = transfer.device_indices
        ready = torch.cuda.Event()
        ready.record()
        fence = None
        if cache.cache_controller.load_fence_stream is not None:
            fence = torch.cuda.Event()
            fence.record(cache.cache_controller.load_fence_stream)
        try:
            self.last_restore = self.runtime.restore(
                req.rid, hit.keys, device, hit.host, ready, fence
            )
        except BaseException:
            # Fatal to serving. Do not recycle a possible DMA destination.
            self.hits.pop(req.rid)
            self.failed_loads.append((req.rid, device, hit.host))
            raise
        # I/O is complete. insert handles duplicate GPU slots and may split
        # nodes created by a preceding request in the same scheduler batch.
        result = cache.insert(
            InsertParams(
                key=hit.key,
                value=torch.cat(
                    [req.prefix_indices[: hit.device_length].to(torch.int64), device]
                ),
                prev_prefix_len=hit.device_length,
                chunked=True,
                track_adopted_ranges=True,
            )
        )
        node = cache.resolve_node_handle(result.last_device_node)
        end = len(hit.key)
        path = []
        while end > hit.device_length:
            start = end - len(node.key)
            assert start >= hit.device_length
            path.append(
                (node, hit.host[start - hit.device_length : end - hit.device_length])
            )
            end, node = start, node.parent
        for node, host in reversed(path):
            if node.backuped:
                cache.host_pool_group.free(host)
            else:
                cache.tree_core.commit_backup(node.id, host, {})
                cache.tree_core.mark_write_through_pending(node.id)
                cache.tree_core.finish_write_through([node.id], node.id)
        self.hits.pop(req.rid)
        self.runtime.store.release(req.rid)
        canonical = cache.tree_core.collect_full_device_indices(
            result.last_device_node, req.last_node
        )
        return canonical, result.last_device_node

    def reset(self):
        # Complete native D2H acknowledgements while their host owners exist.
        self.runtime.drain()
        torch.cuda.synchronize()
        self.cache.writing_check(write_back=True)
        self.cache.loading_check()
        self.runtime.drain()
        self.poll()
        for rid in list(self.hits):
            self.release_request(rid)
        self.runtime.reset()

    def close(self):
        if self.runtime.closed:
            return
        drain_error = None
        if self.runtime.fatal is None:
            try:
                self.drain()
            except BaseException as exc:
                drain_error = exc
        self.runtime.close()
        # Stop the persistent CQ kernel before device-wide synchronization,
        # particularly on error, when an I/O may never report completion.
        torch.cuda.synchronize()
        for _, node_id, lock in self.writes:
            self.cache.dec_host_lock_ref(node_id, lock)
        self.writes.clear()
        for rid in list(self.hits):
            self.release_request(rid)
        for rid, device, host in self.failed_loads:
            self.cache.token_to_kv_pool_allocator.free(device)
            self.cache.host_pool_group.free(host)
            self.runtime.store.release(rid)
        self.failed_loads.clear()
        for owner in self.finish_owners:
            self._release_finish_owner(owner)
        self.finish_owners.clear()
        if drain_error is not None:
            raise drain_error
