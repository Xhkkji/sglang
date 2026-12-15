"""Explicitly composed eager Sparse lifecycle; not installed by production factory.

Native Prefill owns its radix locks until the one-shot handoff completes. Only
then may the request row stop representing full KV. Ordering stays in Scheduler;
this coordinator provides admission, allocation and release delegates.
"""
from collections import Counter
from types import SimpleNamespace

import torch

from .sparse_admission import RequestExceedsSparseCapacity
from .sparse_backend import GranuleKVSparseBackend
from .sparse_residency import Owner
from .sparse_session import Phase, SparseSession


class SparseEngineCoordinator:
    def __init__(self, tree_cache, resources, pool, host, runtime, config, *, selector=None, prefetch_factory=None, placement=None):
        self.tree = tree_cache
        self.resources = resources
        self.pool, self.host, self.runtime = pool, host, runtime
        self.config, self.selector = config, selector
        self.prefetch_factory = prefetch_factory
        self.placement = placement
        self.sessions = {}
        self.backends = {}
        self.requests = {}
        self.generation = 0
        self.stats = Counter()
        self.prefix_catalog = None
        self.experiment_phase = 'legacy'
        self.preserve_prefix_on_reset = False
        self.shared_request_capacity = 2
        self.overlap_enabled = False

    def reserved_gpu_tokens(self):
        if hasattr(self.resources, 'gpu'):
            return 0 if self.resources.gpu is None else len(self.resources.gpu.indices)
        return sum(len(resource.gpu.indices) for resource in self.resources.active.values())

    def check_page_invariants(self):
        allocator = self.resources.allocator
        free = torch.cat((allocator.free_pages, allocator.release_pages))
        assert free.unique().numel() == free.numel(), 'Sparse allocator double free'
        if hasattr(self.resources, 'gpu'):
            pages = [] if self.resources.gpu is None else [self.resources.gpu.indices[::16]//16]
        else:
            pages = [resource.gpu.indices[::16]//16 for resource in self.resources.active.values()]
        if pages:
            owned = torch.cat(pages)
            assert owned.unique().numel() == owned.numel(), 'Sparse request leases alias'
            assert not bool(torch.isin(owned, free).any()), 'Sparse lease was freed while live'

    def admit(self, req):
        if req.to_finish is not None:
            return True  # Existing native error path runs one token then retires.
        try:
            return self._admit(req)
        except RequestExceedsSparseCapacity as error:
            req.set_finish_with_abort(str(error))
            self.stats['rejected'] += 1
            return True

    def _admit(self, req):
        self.validate_length(req)
        if self.overlap_enabled and self.experiment_phase == 'legacy':
            raise RequestExceedsSparseCapacity(
                'overlap Mix requires populate/restore; legacy live Prefill handoff remains synchronous')
        if self.experiment_phase == 'populate':
            if req.sampling_params.max_new_tokens != 1:
                raise RequestExceedsSparseCapacity('populate requires max_new_tokens=1; output is not a formal sample')
            return True
        if self.experiment_phase == 'cold':
            raise RequestExceedsSparseCapacity('SSD prefix is prepared; Sparse restore admission is not attached yet')
        if req.rid in self.sessions:
            return True
        prompt = len(req.origin_input_ids)
        _, gpu_pages = self.resources.admission.requirements(
            prompt_tokens=prompt, max_output_tokens=req.sampling_params.max_new_tokens)
        # Conservative full native Prefill + Sparse lease overlap. Prefix hits
        # may lower the true peak, but never justify overcommitting this gate.
        peak = ((prompt + 15)//16 + gpu_pages)*16
        if peak > self.pool.size:
            raise RequestExceedsSparseCapacity("native Prefill plus Sparse handoff exceeds GPU pool")
        allocator = self.resources.allocator
        if peak > allocator.available_size() + self.tree.evictable_size():
            self.stats['waits'] += 1
            return False
        # Evict only the shortfall needed for the lease; native allocation owns
        # its own eviction, and shared locked prefixes are never freed here.
        from sglang.srt.mem_cache.common import evict_from_tree_cache
        evict_from_tree_cache(self.tree, gpu_pages*16)
        self.generation += 1
        resource = self.resources.try_acquire(
            Owner(req.rid, self.generation), prompt_tokens=len(req.origin_input_ids),
            max_output_tokens=req.sampling_params.max_new_tokens)
        if resource is None:
            self.stats['waits'] += 1
            return False
        session = SparseSession(resource, self.pool, self.host, self.runtime,
                                self.config, selector=self.selector, prefetch_factory=self.prefetch_factory,
                                placement=self.placement)
        self.sessions[req.rid] = session
        self.requests[req.rid] = req
        self.backends[req.rid] = GranuleKVSparseBackend(session, session.state, session.plan_layer)
        self.stats['admitted'] += 1
        return True

    def validate_length(self, req):
        limit = getattr(self, 'dca_first_chunk_limit', None)
        if limit is not None and len(req.origin_input_ids) + req.sampling_params.max_new_tokens > limit:
            raise RequestExceedsSparseCapacity('input plus output exceeds the first DCA chunk')

    def handoff(self, req):
        if self.experiment_phase == 'populate' or getattr(req, 'granulekv_sparse_owner', None) is self:
            return
        session = self.sessions[req.rid]
        if session.phase is not Phase.RESERVED or req.inflight_middle_chunks > 0:
            raise RuntimeError('Sparse handoff requires completed native Prefill')
        length = req.kv.kv_committed_len
        if req.kv.kv_allocated_len != length:
            raise RuntimeError('Sparse handoff cannot consume speculative overallocations')
        row = self.tree.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
        session.handoff(self.pool, row[:length].clone())
        # No Sparse publication to radix. Native prefix remains valid and can
        # be shared/evicted normally after its original lock is released.
        try:
            self.tree.cache_finished_req(req, is_insert=False, kv_len_to_handle=length)
        except BaseException:
            session.phase = Phase.FAILED  # Native release state is uncertain.
            raise
        row.fill_(-1)
        req.prefix_indices = row[:0].to(torch.int64)
        req.kv.cache_protected_len = 0
        req.skip_radix_cache_insert = True
        req.granulekv_sparse_owner = self
        self.stats['handoffs'] += 1

    def capture_populate(self, req):
        if self.experiment_phase != 'populate' or req.to_finish is not None:
            return
        if req.kv.kv_committed_len < len(req.origin_input_ids):
            raise RuntimeError('populate Prefill is not complete')
        row = self.tree.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
        # Native overlap may already have queued its one-token lookahead when
        # the Prefill result is processed. Only the original prompt is stored.
        record = self.prefix_catalog.populate(req, self.pool, row[:len(req.origin_input_ids)])
        self.stats['populate_requests'] += 1
        return record

    def match_request(self, req):
        keys = self.prefix_catalog.keys(req.origin_input_ids, extra_key=req.extra_key,
                                        cache_salt=req.cache_salt)
        limit = req._compute_max_prefix_len(len(req.origin_input_ids)) // 16 * 16
        return self.prefix_catalog.match_restore(keys, limit)

    def enable_shared(self):
        if hasattr(self.resources, 'gpu'):
            return
        from .sparse_shared import SharedSparseResourceManager
        admission = self.resources.admission
        admission.max_query_tokens = 1024
        admission.workspace_bytes_per_request = (128*1024**2 + self.pool.layer_num*1024*
            admission.query_heads*self.pool.head_dim*self.pool.k_buffer[0].element_size())
        working = admission.config.working_set_bound(admission.query_heads, admission.max_query_tokens)
        gpu_pages = getattr(self, 'shared_gpu_pages', None)
        if gpu_pages is None:
            gpu_pages = min(self.pool.size//16, max(2135, working*self.shared_request_capacity))
        elif not working*self.shared_request_capacity <= gpu_pages <= self.pool.size//16:
            raise ValueError('explicit shared GPU budget cannot fit capacity/working set')
        resource_type = getattr(self, "shared_resource_type", SharedSparseResourceManager)
        self.resources = resource_type(self.resources, self.prefix_catalog, gpu_pages=gpu_pages)

    def prepare_restore_batch(self, scheduler, running_batch):
        """Sparse-only admission before native Prefill, without fabricated KV rows."""
        from sglang.srt.managers.schedule_batch import ScheduleBatch
        from sglang.srt.observability.req_time_stats import set_time_batch
        from sglang.srt.managers.scheduler import _make_abort_req

        def reject(req, message):
            scheduler.waiting_queue.remove(req)
            scheduler.ipc_channels.send_to_tokenizer.send_output(_make_abort_req(req,
                finished_reason=dict(type='abort',status_code=400,message=message)),req)
            self.stats['rejected'] += 1

        self.enable_shared()
        available = min(scheduler.max_running_requests-len(running_batch.reqs),
                        scheduler.req_to_token_pool.available_size())
        chosen = []
        for req in list(scheduler.waiting_queue)[:available]:
            if req.to_finish is not None:
                reject(req,str(req.to_finish))
                continue
            try:
                self.validate_length(req)
            except RequestExceedsSparseCapacity as error:
                reject(req, str(error))
                continue
            if (req.return_logprob or req.input_embeds is not None or req.positional_embed_overrides is not None
                    or req.multimodal_inputs is not None or req.beam_group is not None):
                reject(req,'Sparse restore supports plain text generation without input logprobs/beam')
                continue
            req.init_next_round_input()
            match = self.match_request(req)
            if match is None:
                reject(req,'formal Sparse restore requires a populated matching SSD prefix')
                continue
            record, history = match
            tail = len(req.origin_input_ids)-history
            if tail > self.resources.admission.max_query_tokens:
                reject(req,'Sparse restore suffix exceeds the supported 1024-token Extend')
                continue
            self.generation += 1
            from .sparse_residency import Owner
            try:
                resource = self.resources.try_acquire(Owner(req.rid,self.generation),
                    prompt_tokens=len(req.origin_input_ids),max_output_tokens=req.sampling_params.max_new_tokens,
                    record=record,history_tokens=history)
            except RequestExceedsSparseCapacity as error:
                reject(req,str(error))
                continue
            if resource is None:
                self.stats['waits'] += 1
                break
            from functools import partial
            from .sparse_mix_policy import VllmMixPrefetch
            from .sparse_placement import FixedLayerPlacement
            session = SparseSession(resource,self.pool,self.host,self.runtime,self.config,
                selector=self.selector,placement=FixedLayerPlacement(frozenset(range(self.pool.layer_num))),
                prefetch_factory=partial(VllmMixPrefetch,manager=self.resources))
            session.restore_prefix(record,history)
            session.defer_tail_commit = self.overlap_enabled
            from .sparse_tail import TailTokens
            import json
            # Manager-local candidates already share weights/pools. Include
            # model/config namespace, cache isolation and Sparse policy too.
            session.tail_tokens = TailTokens(req.origin_input_ids, history,
                json.dumps([self.prefix_catalog.namespace, req.extra_key, req.cache_salt, repr(self.config)], sort_keys=True))
            self.sessions[req.rid],self.requests[req.rid] = session,req
            self.backends[req.rid] = GranuleKVSparseBackend(session,session.state,session.plan_layer)
            req.granulekv_sparse_owner = self
            req.granulekv_sparse_prefix_len = history
            req.skip_radix_cache_insert = True
            req.storage_hit_length = history
            req.set_extend_range(history,len(req.origin_input_ids))
            session.begin(tail)
            chosen.append(req)
            self.stats.update(admitted=1,restores=1,restore_extend_tokens=tail)
        if not chosen:
            return None,running_batch
        for req in chosen:
            scheduler.waiting_queue.remove(req)
        set_time_batch(chosen,'set_forward_entry_time')
        batch = ScheduleBatch.init_new(chosen,scheduler.req_to_token_pool,scheduler.token_to_kv_pool_allocator,
            self.tree,scheduler.model_config,scheduler.enable_overlap,scheduler.spec_algorithm)
        batch.contains_last_prefill_chunk = True
        batch.prepare_for_extend()
        batch.decoding_reqs = None
        return batch,running_batch

    def prepare_decode(self, batch):
        if self.experiment_phase == 'populate':
            # Keep native lookahead native; populate never creates Sparse KV.
            from sglang.srt.mem_cache.allocation import alloc_for_decode
            return alloc_for_decode(batch, token_per_req=1)
        for req, length in zip(batch.reqs, batch.seq_lens_cpu.tolist()):
            session = self.sessions[req.rid]
            if getattr(req, 'granulekv_sparse_owner', None) is not self:
                raise RuntimeError('Sparse decode before native handoff')
            if session.state.history_tokens != length or req.kv.kv_committed_len != length:
                raise RuntimeError('Sparse and scheduler logical progress disagree')
            if getattr(session, "defer_tail_commit", False):
                # Host output lags one step under native overlap. Persist only
                # input tokens known to have contributed to a real result.
                session._persist_new_full_pages(len(req.origin_input_ids) + len(req.output_ids))
            session.begin(1)
            # Logical counts, not native physical allocation. Release is always
            # intercepted by this coordinator before native row traversal.
            req.kv.kv_committed_len += 1
            req.kv.kv_allocated_len += 1
        return None

    def release(self, req):
        session = self.sessions.get(req.rid)
        if session is None:
            return False
        owned = getattr(req, 'granulekv_sparse_owner', None) is self
        if getattr(session, "defer_tail_commit", False) and req.output_ids:
            # The final emitted token is not an input to a confirmed step.
            session._persist_new_full_pages(len(req.origin_input_ids) + len(req.output_ids) - 1)
        session.close(cancelled=True)
        if getattr(getattr(session, 'resources', None), 'shared', False):
            # Native overlap executes one forward ahead of result processing.
            # Keep this visible rather than counting discarded work as output.
            self.stats['discarded_lookahead_request_steps'] += max(0, session.state.step-len(req.output_ids))
        self.stats.update(session.counters)
        if session.mixed_transport is not None:
            for key, value in session.mixed_transport.stats.items():
                self.stats['mixed_' + key] += value
        if session.prefetch is not None:
            for key, value in session.prefetch.stats.items():
                name = "prefetch_" + key
                if key.startswith('max_'):
                    self.stats[name] = max(self.stats[name], value)
                else:
                    self.stats[name] += value
        self.stats['released'] += 1
        del self.sessions[req.rid], self.backends[req.rid]
        self.requests.pop(req.rid, None)
        if owned:
            self.tree.req_to_token_pool.free(req)
            req.kv.mark_kv_released()
            req.granulekv_sparse_owner = None
        return owned

    def release_waiting(self, req):
        session = self.sessions.get(req.rid)
        if session is not None and session.phase is Phase.RESERVED:
            self.release(req)

    def reset(self):
        """Guard native flush before it can clear a shared host allocator."""
        if (self.sessions or self.requests or self.resources.active
                or self.resources.quarantine):
            raise RuntimeError('cannot reset active or quarantined Sparse resources')
        if self.preserve_prefix_on_reset:
            if self.prefix_catalog is None or self.prefix_catalog.failed_staging:
                raise RuntimeError('cannot preserve an incomplete SSD prefix')
            self.runtime.drain()
        else:
            if hasattr(self.resources, 'clear'):
                self.resources.clear(host=True)
            if self.prefix_catalog is not None:
                self.prefix_catalog.reset()
            self.runtime.reset()

    def close(self):
        """Drain requests before runtime close; the caller owns host destruction."""
        if set(self.requests) != set(self.sessions):
            raise RuntimeError('Sparse request/session registry mismatch at shutdown')
        for req in tuple(self.requests.values()):
            self.release(req)
        if self.resources.active or self.resources.quarantine:
            raise RuntimeError('cannot close quarantined Sparse resources')
        self.runtime.close()
        if hasattr(self.resources, 'clear'):
            self.resources.clear(host=True)


class SparseDispatchBackend:
    """Native Prefill and one paged Attention call per Sparse batch/layer.

    Composition forwards the complete native backend interface. No native
    decode metadata is prepared, and no native KV index is read by Sparse.
    """
    def __init__(self, native, coordinator):
        self.native, self.coordinator = native, coordinator
        self.prepared = None

    def __getattr__(self, name):
        return getattr(self.native, name)

    def init_forward_metadata(self, fb):
        self.prepared = None
        sparse = all(rid in self.coordinator.backends for rid in fb.rids)
        if not sparse:
            return self.native.init_forward_metadata(fb)
        if fb.batch_size != len(fb.rids) or fb.out_cache_loc is not None:
            raise RuntimeError('Sparse decode has native write locations or invalid request IDs')
        prepared = []
        offset = 0
        for rid in fb.rids:
            backend = self.coordinator.backends[rid]
            session = self.coordinator.sessions[rid]
            count = session.state.query_tokens
            if session.tail_tokens is not None:
                session.tail_tokens.capture(fb.input_ids[offset:offset+count],
                                            session.state.history_tokens, count)
            offset += count
            local = SimpleNamespace(batch_size=1, forward_mode=fb.forward_mode)
            backend.init_forward_metadata(local)
            prepared.append((backend, local))
        self.prepared = fb, prepared

    def forward(self, q, k, v, layer, fb, save_kv_cache=True, **kwargs):
        if self.prepared is None:
            return self.native.forward(q, k, v, layer, fb, save_kv_cache=save_kv_cache, **kwargs)
        if self.prepared[0] is not fb:
            raise RuntimeError('Sparse decode metadata mismatch')
        from .sparse_batch import run_sparse_batch
        return run_sparse_batch(self.prepared[1], q, k, v, layer,
                                save_kv_cache=save_kv_cache, **kwargs)
