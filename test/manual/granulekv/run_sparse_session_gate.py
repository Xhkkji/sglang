"""Persistent all-layer handoff/append/cancel gate; simulated SSD only."""
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace


def main():
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu.startswith('GPU-') and ',' not in gpu
    clients = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    assert not any(line.split(',')[0].strip() == gpu for line in clients.splitlines())
    run = Path(os.environ['GRANULEKV_TEST_RUN'])
    run.mkdir(parents=True, exist_ok=False)
    os.environ['STRATA_CASE_DIR'] = str(run)
    from mock_io import install_mock
    install_mock()
    import torch
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
    from sglang.srt.mem_cache.storage.granulekv.runtime import GranuleKVRuntime
    from sglang.srt.mem_cache.storage.granulekv.sparse_admission import SparseAdmissionController
    from sglang.srt.mem_cache.storage.granulekv.sparse_backend import GranuleKVSparseBackend
    from sglang.srt.mem_cache.storage.granulekv.sparse_policy import SparseConfig, page_envelopes
    from sglang.srt.mem_cache.storage.granulekv.sparse_resources import SparseResourceManager
    from sglang.srt.mem_cache.storage.granulekv.sparse_residency import Owner
    from sglang.srt.mem_cache.storage.granulekv.sparse_session import SparseSession
    from sglang.srt.mem_cache.storage.granulekv.sparse_prefetch import LayerWindowPrefetcher
    from sglang.srt.mem_cache.storage.granulekv.sparse_store import SparseBlockStore

    torch.manual_seed(73)
    layers, heads, dim = 28, 4, 128
    pool = MHATokenToKVPool(496, 16, torch.float16, heads, dim, layers, 'cuda', enable_memory_saver=False, kv_cache_layout='nhd')
    allocator = PagedTokenToKVPoolAllocator(496, 16, torch.float16, 'cuda', pool, False)
    host = MHATokenToKVPoolHost(pool, 4, 0, 16, 'layer_first')
    runtime = GranuleKVRuntime(pool, host, 16, store_factory=SparseBlockStore)
    config = SparseConfig(budget=1, initial_pages=1, recent_pages=1)
    manager = SparseResourceManager(SparseAdmissionController(host_page_capacity=host.size//16,
        gpu_page_capacity=496//16, config=config, query_heads=4, max_query_tokens=33,
        auxiliary_capacity_bytes=512*1024**2, summary_bytes_per_page=layers*2*heads*dim*2,
        workspace_bytes_per_request=128*1024**2 + layers*33*4*dim*2),
        allocator, SimpleNamespace(page_size=16, host_pool_group=host), runtime.store, layers, 'session-test')
    result = dict(status='FAIL', serving_integration=False, raw_ssd_io=False)
    sessions, references = [], []
    try:
        for i in range(2):
            res = manager.try_acquire(Owner(f'r{i}', 1), prompt_tokens=127, max_output_tokens=160)
            assert res
            session = SparseSession(res, pool, host, runtime, config,
                prefetch_factory=LayerWindowPrefetcher if os.environ.get('GRANULEKV_TEST_PREFETCH')=='1' else None)
            native = MHATokenToKVPool(128, 16, torch.float16, heads, dim, layers, 'cuda', enable_memory_saver=False, kv_cache_layout='nhd')
            ref = torch.randn(layers, 2, 127, heads, dim, dtype=torch.float16)
            for l in range(layers):
                native.k_buffer[l][:127].copy_(ref[l, 0])
                native.v_buffer[l][:127].copy_(ref[l, 1])
            session.handoff(native, torch.arange(127, device='cuda'))
            # No native history is used after this one-shot handoff.
            del native
            sessions.append(session)
            references.append(ref)
        errors = []
        for count in (1, 16, 17, 33, 1):
            for i, session in enumerate(sessions):
                start = session.state.history_tokens
                added = torch.randn(layers, 2, count, heads, dim, dtype=torch.float16)
                references[i] = torch.cat((references[i], added), dim=2)
                session.begin(count)
                fb = SimpleNamespace(batch_size=1, forward_mode=ForwardMode.DECODE if count==1 else ForwardMode.EXTEND)
                backend = GranuleKVSparseBackend(session, session.state, session.plan_layer)
                backend.init_forward_metadata(fb)
                for l in range(layers):
                    q = torch.randn(count, heads, dim, dtype=torch.float16, device='cuda')
                    out = backend.forward(q, added[l, 0].cuda(), added[l, 1].cuda(),
                        RadixAttention(heads, dim, dim**-.5, heads, l), fb).reshape(count, heads, dim)
                    view = backend.last_execution.view
                    positions = torch.tensor([t for p in view.logical_pages for t in range(p*16, min(start+count, p*16+16))])
                    k, v = references[i][l]
                    scores = torch.einsum('qhd,khd->hqk', q.cpu().float(), k[positions].float())*dim**-.5
                    scores.masked_fill_((positions[None] > torch.arange(start,start+count)[:, None])[None], float('-inf'))
                    expected = torch.einsum('hqk,khd->qhd', scores.softmax(-1), v[positions].float())
                    torch.testing.assert_close(out.cpu().float(), expected, atol=.002, rtol=.002)
                    errors.append(float((out.cpu().float()-expected).abs().max()))
                    torch.testing.assert_close(session.summaries[l, :(start+count)//16].cpu(),
                                               page_envelopes(k), rtol=0, atol=0)
                assert session.state.history_tokens == start+count
        records = [r for s in sessions for r in s.records]
        assert sum(r['ssd_reads'] for r in records) > 0
        # Complete full pages use SSD despite valid CPU backing; H2D is for tail only.
        assert all(r['cpu_reads'] <= 1 for r in records)
        prefetch_stats = [dict(s.prefetch.stats) for s in sessions if s.prefetch is not None]
        sessions[0].close()
        sessions[0].close()
        sessions[1].begin(1)
        sessions[1].close(cancelled=True)
        assert allocator.available_size() == 496 and host.available_size() == host.size
        assert not manager.active and not runtime.store.claims
        assert len(runtime.store.free) == runtime.store.capacity
        result.update(status='PASS', layer_steps=len(records), max_abs_error=max(errors),
                      stats=dict(runtime.stats), cpu_gpu_ssd_reclaimed=True,
                      prefetch_stats=prefetch_stats)
    finally:
        runtime.close()
        host.destroy()
        (run/'result.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
