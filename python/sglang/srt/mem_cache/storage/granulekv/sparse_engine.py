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

    def reserved_gpu_tokens(self):
        return sum(len(resource.gpu.indices) for resource in self.resources.active.values())

    def check_page_invariants(self):
        allocator = self.resources.allocator
        free = torch.cat((allocator.free_pages, allocator.release_pages))
        assert free.unique().numel() == free.numel(), 'Sparse allocator double free'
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

    def handoff(self, req):
        if self.experiment_phase == 'populate':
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
        row = self.tree.req_to_token_pool.req_to_token[req.kv.req_pool_idx]
        self.prefix_catalog.populate(req, self.pool, row[:req.kv.kv_committed_len])
        self.stats['populate_requests'] += 1

    def prepare_decode(self, batch):
        for req, length in zip(batch.reqs, batch.seq_lens_cpu.tolist()):
            session = self.sessions[req.rid]
            if getattr(req, 'granulekv_sparse_owner', None) is not self:
                raise RuntimeError('Sparse decode before native handoff')
            if session.state.history_tokens != length or req.kv.kv_committed_len != length:
                raise RuntimeError('Sparse and scheduler logical progress disagree')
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
        session.close(cancelled=True)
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


class SparseDispatchBackend:
    """Native Prefill, request-private synchronous Sparse Decode (B1/B2).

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
        if not fb.forward_mode.is_decode():
            return self.native.init_forward_metadata(fb)
        if fb.batch_size != len(fb.rids) or fb.out_cache_loc is not None:
            raise RuntimeError('Sparse decode has native write locations or invalid request IDs')
        prepared = []
        for rid in fb.rids:
            backend = self.coordinator.backends[rid]
            local = SimpleNamespace(batch_size=1, forward_mode=fb.forward_mode)
            backend.init_forward_metadata(local)
            prepared.append((backend, local))
        self.prepared = fb, prepared

    def forward(self, q, k, v, layer, fb, save_kv_cache=True, **kwargs):
        if not fb.forward_mode.is_decode():
            return self.native.forward(q, k, v, layer, fb, save_kv_cache=save_kv_cache, **kwargs)
        if self.prepared is None or self.prepared[0] is not fb or len(q) != fb.batch_size:
            raise RuntimeError('Sparse decode metadata mismatch')
        return torch.cat([
            backend.forward(q[i:i+1], k[i:i+1], v[i:i+1], layer, local,
                            save_kv_cache=save_kv_cache, **kwargs)
            for i, (backend, local) in enumerate(self.prepared[1])
        ], dim=0)
