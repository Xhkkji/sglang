"""Test-only composition of real scheduler/model hooks and simulated SSD."""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch


def install():
    if os.environ.get('GRANULEKV_TEST_REAL') != '1':
        from mock_io import install_mock
        install_mock()
    from sglang.srt.managers.scheduler import Scheduler
    original = Scheduler.__init__

    def initialize(self, *args, **kwargs):
        original(self, *args, **kwargs)
        from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
        from sglang.srt.mem_cache.storage.granulekv.runtime import GranuleKVRuntime
        from sglang.srt.mem_cache.storage.granulekv.sparse_admission import SparseAdmissionController
        from sglang.srt.mem_cache.storage.granulekv.sparse_engine import SparseEngineCoordinator, SparseDispatchBackend
        from sglang.srt.mem_cache.storage.granulekv.sparse_policy import SparseConfig, Selection
        from sglang.srt.mem_cache.storage.granulekv.sparse_resources import SparseResourceManager
        from sglang.srt.mem_cache.storage.granulekv.sparse_store import SparseBlockStore
        assert not self.enable_overlap and not self.is_mixed_chunk
        assert self.spec_algorithm.is_none() and not self.enable_priority_preemption
        assert self.ps.pp_size == 1 and self.ps.tp_size == 1
        mr = self.tp_worker.model_runner
        pool = mr.token_to_kv_pool
        assert pool.layer_num == 28 and pool.head_num == 4 and pool.head_dim == 128
        production = os.environ.get('GRANULEKV_TEST_PRODUCTION') == '1'
        shared_host = production or os.environ.get('GRANULEKV_TEST_SHARED_HOST') == '1'
        host = (self.tree_cache.host_pool_group.anchor_entry.host_pool if shared_host
                else MHATokenToKVPoolHost(pool, 2, 0, 16, 'layer_first'))
        config = SparseConfig(budget=32 if os.environ['GRANULEKV_TEST_MODE']=='all_blocks' else 1)
        if not shared_host:
            runtime = GranuleKVRuntime(pool, host, 16, store_factory=SparseBlockStore)
            admission = SparseAdmissionController(
                host_page_capacity=host.size//16, gpu_page_capacity=pool.size//16,
                config=config, query_heads=28, max_query_tokens=1,
                auxiliary_capacity_bytes=1024**3,
                summary_bytes_per_page=28*2*4*128*2,
                workspace_bytes_per_request=128*1024**2 + 28*28*128*2)
            resources = SparseResourceManager(admission, self.token_to_kv_pool_allocator,
                self.tree_cache if shared_host else SimpleNamespace(page_size=16, host_pool_group=host),
                runtime.store, 28, 'qwen-serving-test')
        class AllBlocks:
            def select(self, query, summaries, history):
                end = history + len(query)
                return Selection(tuple(range((history+15)//16)),
                                 tuple(range((end+15)//16)), history, len(query))
        selector = AllBlocks() if os.environ['GRANULEKV_TEST_MODE']=='all_blocks' else None
        from sglang.srt.mem_cache.storage.granulekv.sparse_prefetch import LayerWindowPrefetcher
        prefetch_factory = LayerWindowPrefetcher if os.environ.get('GRANULEKV_TEST_PREFETCH') == '1' else None
        from sglang.srt.mem_cache.storage.granulekv.sparse_placement import FixedLayerPlacement
        mixed = os.environ.get('GRANULEKV_TEST_MIXED') == '1'
        # Fixed alternating layers exercise both destinations in each window.
        placement = FixedLayerPlacement(frozenset(range(0,28,2))) if mixed else None
        if shared_host:
            assert mixed and prefetch_factory is not None
            from sglang.srt.mem_cache.storage.granulekv.sparse_factory import attach_to_hicache
            if production:
                coordinator = self.tree_cache.granulekv_sparse
                assert coordinator is not None and self.tree_cache.granulekv is None
                assert coordinator.config.budget == 32
                assert coordinator.config == SparseConfig()
            else:
                coordinator = attach_to_hicache(self.tree_cache, mr, self.server_args,
                                                config=config, selector=selector)
            resources, runtime = coordinator.resources, coordinator.runtime
        else:
            coordinator = SparseEngineCoordinator(self.tree_cache, resources, pool, host, runtime, config,
                                                   selector=selector, prefetch_factory=prefetch_factory, placement=placement)
        # Test-only memory pressure: evict clean completed immutable replicas
        # between steps, before any next-step ticket exists. This exercises actual
        # prefetch transport without altering production replacement policy.
        if os.environ.get('GRANULEKV_TEST_EVICT_PREDICTIONS') == '1':
            from sglang.srt.mem_cache.storage.granulekv.sparse_session import SparseSession
            original_begin = SparseSession.begin
            def cold_begin(session, count):
                if session.state.step:
                    for ledger in session.resources.gpu.ledgers:
                        assert not ledger.tickets and not ledger.reservations
                        for page in ledger.pages.values():
                            if page.valid_tokens == 16 and page.gpu_slot is not None:
                                assert page.ssd_ready and not page.dirty
                                assert not page.pending and not page.readers and not page.reservations
                                ledger.free.append(page.gpu_slot)
                                page.gpu_slot, page.gpu_ready = None, False
                    if os.environ.get('GRANULEKV_TEST_COLD_CPU') == '1':
                        assert mixed
                        n = session.state.history_tokens//16*16
                        idx = session.resources.indices[:n]
                        # Independent byte oracle before poisoning cold CPU destinations.
                        # Reuse the previous oracle for still-invalid complete pages.
                        oracle = []
                        for l, ledger in enumerate(session.resources.gpu.ledgers):
                            copies = [buffer[l][idx].clone() for buffer in (host.k_buffer,host.v_buffer)]
                            old = getattr(session, 'test_oracle', None)
                            if old is not None:
                                old_n, old_layers = old
                                for copy, previous in zip(copies,old_layers[l]):
                                    copy[:old_n].copy_(previous)
                            oracle.append(copies)
                            for page in ledger.pages.values():
                                if page.valid_tokens == 16:
                                    assert page.ssd_ready and not page.pending and not page.readers
                                    page.host_ready = False
                                    # Poison both destination classes. GPU-only reads must
                                    # not rely on this invalid host replica either.
                                    sl = slice(page.host_slot*16,(page.host_slot+1)*16)
                                    host.k_buffer[l][sl].fill_(float('nan'))
                                    host.v_buffer[l][sl].fill_(float('nan'))
                        session.test_oracle = n, oracle
                original_begin(session, count)
            SparseSession.begin = cold_begin
        self.tree_cache.granulekv_sparse = coordinator
        if not shared_host:
            mr.attn_backend = SparseDispatchBackend(mr.attn_backend, coordinator)
        self.sparse_gate_errors = []
        self.sparse_gate_batches = set()
        self.sparse_gate_native = 0
        self.sparse_gate_readback = 0
        import hashlib
        self.sparse_gate_selection_digest = hashlib.sha256()
        def expected_host(session, layer, which, count, start=0):
            buffer = (host.k_buffer, host.v_buffer)[which]
            value = buffer[layer][session.resources.indices[start:count]].clone()
            oracle = getattr(session, 'test_oracle', None)
            if oracle is not None:
                n, layers = oracle
                n = min(n,count)
                if n > start:
                    value[:n-start].copy_(layers[layer][which][start:n])
            return value
        original_release = coordinator.release
        def release_checked(req):
            session = coordinator.sessions.get(req.rid)
            if session is not None and session.persisted_pages:
                count = session.persisted_pages
                dest = host.alloc(count*16)
                assert dest is not None
                keys = [session.resources.keys[p].storage_key for p in range(count)]
                assert all(runtime.read_host(keys, dest))
                src = session.resources.indices[:count*16]
                for l in range(28):
                    assert torch.equal(host.k_buffer[l][dest],expected_host(session,l,0,count*16))
                    assert torch.equal(host.v_buffer[l][dest],expected_host(session,l,1,count*16))
                host.free(dest)
                self.sparse_gate_readback += count
            return original_release(req)
        coordinator.release = release_checked
        original_process = self.process_batch_result
        def process(batch, result):
            original_process(batch, result)
            from sglang.srt.managers.io_struct import AbortReq
            for req in batch.reqs:
                if req.rid.startswith('gate-abort-') and len(req.output_ids) >= 4 and not req.finished():
                    self.abort_request(AbortReq(rid=req.rid))
        self.process_batch_result = process
        # Verify actual outputs before they flow into o_proj and later layers.
        original_forward = mr.attn_backend.forward
        def checked(q, k, v, layer, fb, save_kv_cache=True, **kw):
            if not fb.forward_mode.is_decode():
                self.sparse_gate_native += 1
                return original_forward(q, k, v, layer, fb, save_kv_cache=save_kv_cache, **kw)
            self.sparse_gate_batches.add(fb.batch_size)
            references = []
            for i, rid in enumerate(fb.rids):
                session = coordinator.sessions[rid]
                history = session.state.history_tokens
                query = q[i:i+1].reshape(1, 28, 128)
                plan = session.plan_layer(layer.layer_id, query)
                self.sparse_gate_selection_digest.update(
                    repr((layer.layer_id, history, plan.selection.attention)).encode())
                positions = torch.tensor([t for p in plan.selection.attention
                    for t in range(p*16, min(history+1, p*16+16))], device=q.device)
                indices = session.resources.indices[:history]
                old_k = expected_host(session,layer.layer_id,0,history).to(q.device)
                old_v = expected_host(session,layer.layer_id,1,history).to(q.device)
                all_k = torch.cat((old_k, k[i:i+1].reshape(1,4,128)))
                all_v = torch.cat((old_v, v[i:i+1].reshape(1,4,128)))
                keys = all_k[positions].float().repeat_interleave(7,1)
                values = all_v[positions].float().repeat_interleave(7,1)
                scores = torch.einsum('qhd,khd->hqk', query.float(), keys)*layer.scaling
                references.append(torch.einsum('hqk,khd->qhd', scores.softmax(-1),values).reshape(1,-1))
                row = self.req_to_token_pool.req_to_token[fb.req_pool_indices[i]]
                assert bool((row == -1).all()), 'Sparse touched native history row'
            out = original_forward(q, k, v, layer, fb, save_kv_cache=save_kv_cache, **kw)
            reference = torch.cat(references)
            torch.testing.assert_close(out.float(), reference, atol=.002, rtol=.002)
            for i, rid in enumerate(fb.rids):
                backend = coordinator.backends[rid]
                session = coordinator.sessions[rid]
                view = backend.last_execution.view
                for logical, physical in zip(view.logical_pages, view.physical_pages):
                    n = min(16, view.history_tokens + view.query_tokens - logical*16)
                    host_indices = session.resources.indices[logical*16:logical*16+n]
                    for which, device_buffer in enumerate((pool.k_buffer,pool.v_buffer)):
                        assert torch.equal(device_buffer[layer.layer_id][physical*16:physical*16+n].cpu(),
                                           expected_host(session,layer.layer_id,which,logical*16+n,start=logical*16))
            self.sparse_gate_errors.append(float((out.float()-reference).abs().max()))
            return out
        mr.attn_backend.forward = checked

    def report(self, close=False):
        c = self.tree_cache.granulekv_sparse
        c.runtime.drain()
        assert not c.sessions and not c.resources.active and not c.runtime.store.claims
        native_host_tokens = 0
        if os.environ.get('GRANULEKV_TEST_SHARED_HOST') == '1' or os.environ.get('GRANULEKV_TEST_PRODUCTION') == '1':
            from sglang.srt.mem_cache.unified_cache.components import ComponentType
            self.tree_cache.cache_controller.start_writing()
            self.tree_cache.writing_check(write_back=True)
            # Native write-through retains CPU copies of still-resident GPU
            # nodes. They are valid cache ownership, not a Sparse leak, and
            # evict_host intentionally only reclaims host-only leaves.
            nodes = [self.tree_cache.tree_core.root_node]
            values = []
            while nodes:
                node = nodes.pop()
                nodes.extend(node.children.values())
                value = node.component_data[ComponentType.FULL].host_value
                if value is not None:
                    values.append(value)
            if values:
                owned = torch.cat(values)
                assert owned.unique().numel() == owned.numel(), 'native host aliases'
                native_host_tokens = owned.numel()
        assert c.host.available_size() + native_host_tokens == c.host.size, (
            'host pages not reclaimed', c.host.available_size(), c.host.size,
            native_host_tokens, len(self.tree_cache.ongoing_write_through))
        assert len(c.runtime.store.free) == c.runtime.store.capacity
        assert c.resources.admission.auxiliary_reserved == 0
        assert self.req_to_token_pool.available_size() == self.req_to_token_pool.size
        assert (self.token_to_kv_pool_allocator.available_size() + self.tree_cache.evictable_size()
                == c.pool.size), 'GPU native + Sparse pages were not reclaimed' 
        data = dict(stats=dict(c.stats), io=dict(c.runtime.stats),
                    layer_checks=len(self.sparse_gate_errors),
                    max_abs_error=max(self.sparse_gate_errors,default=0),
                    batches=sorted(self.sparse_gate_batches), native_prefill_layers=self.sparse_gate_native,
                    reclaimed=True, persisted_pages_readback=self.sparse_gate_readback,
                    selection_sha256=self.sparse_gate_selection_digest.hexdigest())
        data['native_host_tokens'] = native_host_tokens
        (Path(os.environ['GRANULEKV_TEST_RUN'])/'worker.json').write_text(json.dumps(data,indent=2)+'\n')
        if close:
            c.close()
            if os.environ.get('GRANULEKV_TEST_SHARED_HOST') != '1' and os.environ.get('GRANULEKV_TEST_PRODUCTION') != '1':
                c.host.destroy()
        return data

    def configure(self, host_page_capacity=None):
        c = self.tree_cache.granulekv_sparse
        assert not c.sessions and not c.resources.active
        c.resources.admission.host_capacity = host_page_capacity or c.host.size//16
        return True

    Scheduler.granulekv_sparse_serving_configure = configure
    Scheduler.__init__ = initialize
    Scheduler.granulekv_sparse_serving_report = report
