"""Finite-residency Sparse loop with real CUDA/HiCache; mock SSD by default.

Runs the transfer/ledger executor, not a serving scheduler. Real SSD requires
the reviewed 49-only MPS wrapper. Independent FP32 oracle uses logical positions.
"""

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace


def main():
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    assert gpu.startswith('GPU-') and ',' not in gpu
    clients = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    assert not any(line.split(',')[0].strip() == gpu for line in clients.splitlines())
    run = Path(os.environ['GRANULEKV_TEST_RUN'])
    run.mkdir(parents=True, exist_ok=False)
    os.environ['STRATA_CASE_DIR'] = str(run)

    import torch
    real = os.environ.get('GRANULEKV_TEST_REAL') == '1'
    if real:
        assert gpu == 'GPU-c71993c2-1a63-2462-2d0c-33c8bf79108c'
        assert os.environ.get('CUDA_MPS_PIPE_DIRECTORY')
        from sglang.srt.mem_cache.storage.granulekv.config import load_config
        assert load_config() == dict(bdf='0000:49:00.0', serial='PHAO235601Q31P9EGN',
                                    ssd_offset=4096, ssd_bytes=2147483648)
    else:
        from mock_io import install_mock
        install_mock()
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
    from sglang.srt.mem_cache.storage.granulekv.runtime import GranuleKVRuntime
    from sglang.srt.mem_cache.storage.granulekv.sparse_execution import SynchronousSparseExecutor
    from sglang.srt.mem_cache.storage.granulekv.sparse_host import SparseHostLease
    from sglang.srt.mem_cache.storage.granulekv.sparse_policy import SparseConfig, SparseSelector, page_envelopes
    from sglang.srt.mem_cache.storage.granulekv.sparse_request import SparsePoolLease, SparseRequestState, append_spans
    from sglang.srt.mem_cache.storage.granulekv.sparse_residency import Owner, PageKey

    torch.manual_seed(217)
    torch.backends.cuda.matmul.allow_tf32 = False
    pool = MHATokenToKVPool(496, 16, torch.float16, 1, 128, 2, 'cuda',
                           enable_memory_saver=False, kv_cache_layout='nhd')
    allocator = PagedTokenToKVPoolAllocator(496, 16, torch.float16, 'cuda', pool, False)
    host = MHATokenToKVPoolHost(pool, 4, 0, 16, 'layer_first')
    lease = SparsePoolLease(allocator, 10, 2)
    host_lease = SparseHostLease(SimpleNamespace(page_size=16, host_pool_group=host), lease.ledgers)
    initial = host_lease.allocate(8)
    shared = [PageKey('sparse-test', f'initial-{p}') for p in range(8)]
    history = torch.randn(2, 2, 128, 1, 128, dtype=torch.float16)
    for layer in range(2):
        host.k_buffer[layer][initial] = history[layer, 0]
        host.v_buffer[layer][initial] = history[layer, 1]
    runtime = GranuleKVRuntime(pool, host, 16)
    result = dict(status='FAIL', raw_ssd_io=real, serving_integration=False, cases=[])
    try:
        assert runtime.write_async([key.storage_key for key in shared], initial).result(timeout=120)
        states = [SparseRequestState(Owner(f'req-{i}', 1), 128, 2) for i in range(2)]
        maps = [{p: key for p, key in enumerate(shared)} for _ in states]
        refs = [history.clone() for _ in states]
        for state in states:
            runtime.store.lookup(state.owner.request, [key.storage_key for key in shared])
            for ledger in lease.ledgers:
                for p, key in enumerate(shared):
                    ledger.acquire(key, state.owner, int(initial[p * 16]) // 16,
                                   ssd_ready=True)
        # Poison CPU history after persistence: cold reads must really use SSD.
        for layer in range(2):
            host.k_buffer[layer][initial] = float('nan')
            host.v_buffer[layer][initial] = float('nan')
        executor = SynchronousSparseExecutor(pool, host, lease, runtime)
        selector = SparseSelector(SparseConfig(budget=1, initial_pages=1, recent_pages=1))
        for count in (1, 1, 17, 33, 1, 16, 1, 1):
            for index, state in enumerate(states):
                start = state.history_tokens
                state.begin(count)
                page_keys = maps[index]
                for span in append_spans(start, count):
                    if span.page not in page_keys:
                        key = PageKey('sparse-test', f'{state.owner.request}-page-{span.page}', state.owner)
                        page_keys[span.page] = key
                        slots = host_lease.allocate(1)
                        for ledger in lease.ledgers:
                            ledger.acquire(key, state.owner, int(slots[0]) // 16, valid_tokens=0)
                added = torch.randn(2, 2, count, 1, 128, dtype=torch.float16)
                refs[index] = torch.cat((refs[index], added), dim=2)
                for layer in range(2):
                    q = torch.randn(count, 4, 128, dtype=torch.float16, device='cuda')
                    keys, values = refs[index][layer]
                    selection = selector.select(q, page_envelopes(keys[:start]).cuda(), start)
                    executed = executor.run_layer(
                        state, layer, selection, page_keys, q,
                        added[layer, 0].cuda(), added[layer, 1].cuda(),
                        scale=128 ** -.5, rid=state.owner.request)
                    assert executed.owner == state.owner and executed.step == state.step
                    positions = torch.tensor([pos for p in selection.attention
                                              for pos in range(p * 16, min(p * 16 + 16, start + count))])
                    selected_k = keys[positions].float().repeat_interleave(4, dim=1)
                    selected_v = values[positions].float().repeat_interleave(4, dim=1)
                    scores = torch.einsum('qhd,khd->hqk', q.cpu().float(), selected_k) * 128 ** -.5
                    scores.masked_fill_((positions[None] > torch.arange(start, start + count)[:, None])[None], float('-inf'))
                    reference = torch.einsum('hqk,khd->qhd', scores.softmax(-1), selected_v)
                    output = executed.output.cpu().float()
                    torch.testing.assert_close(output, reference, atol=.002, rtol=.002)
                    # Verify actual restored pages and every newly written token byte-for-byte.
                    ledger = lease.ledgers[layer]
                    for p in selection.attention:
                        page = ledger.pages[page_keys[p]]
                        n = min(16, start + count - p * 16)
                        src = slice(page.gpu_slot * 16, page.gpu_slot * 16 + n)
                        assert torch.equal(pool.k_buffer[layer][src].cpu(), keys[p * 16:p * 16 + n])
                        assert torch.equal(pool.v_buffer[layer][src].cpu(), values[p * 16:p * 16 + n])
                    result['cases'].append(dict(request=index, layer=layer, query_tokens=count,
                        history_tokens=start, gpu_hits=executed.gpu_hits, cpu_reads=executed.cpu_reads,
                        ssd_reads=executed.ssd_reads, max_abs_error=float((output-reference).abs().max())))
                assert state.history_tokens == start + count
                full = [page_keys[p] for p in range(start // 16, (start + count) // 16)]
                if full:
                    executor.persist(full)
                all_full = [page_keys[p].storage_key for p in range(state.history_tokens // 16)]
                assert len(runtime.store.lookup(state.owner.request, all_full)) == len(all_full)
        # Re-read persisted private full pages into distinct host storage, proving
        # all-layer CPU writeback, not just directory readiness or GPU results.
        for state, page_keys, reference in zip(states, maps, refs):
            logical = list(range(8, state.history_tokens // 16))
            dest = host_lease.allocate(len(logical))
            assert all(runtime.read_host([page_keys[p].storage_key for p in logical], dest))
            for layer in range(2):
                expected_k = torch.cat([reference[layer, 0, p*16:p*16+16] for p in logical])
                expected_v = torch.cat([reference[layer, 1, p*16:p*16+16] for p in logical])
                assert torch.equal(host.k_buffer[layer][dest], expected_k)
                assert torch.equal(host.v_buffer[layer][dest], expected_v)
        assert any(c['gpu_hits'] for c in result['cases'])
        assert any(c['cpu_reads'] for c in result['cases'])
        assert any(c['ssd_reads'] for c in result['cases'])
        # Cancel both after completed work. No request row or fake GPU indices.
        for state in states:
            state.cancel()
            runtime.store.release(state.owner.request)
            for ledger in lease.ledgers:
                ledger.release_owner(state.owner)
        for ledger in lease.ledgers:
            for key in list(ledger.pages):
                ledger.reclaim(key)
        runtime.drain()
        result['stats'] = dict(runtime.stats)
        assert result['stats']['history_h2d_bytes'] == sum(c['cpu_reads'] for c in result['cases']) * runtime.gpu.layer_bytes[0]
        runtime.close()
        host_lease.close()
        lease.close(quiescent=True)
        assert allocator.available_size() == 496
        assert host.available_size() == host.size
        result.update(status='PASS', gpu_pages_per_layer=10, allocator_fully_reclaimed=True,
                      host_available=host.available_size(), dma_closed=runtime.dma_closed)
    finally:
        runtime.close()
        (run / 'result.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
