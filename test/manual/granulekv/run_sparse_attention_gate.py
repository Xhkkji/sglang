"""GPU contract gate: native pool + compact pages vs logical FP32 Attention.

No model or SSD. Select one idle physical GPU by UUID in CUDA_VISIBLE_DEVICES.
This is not a claim that the serving scheduler or dynamic Mix is integrated.
"""

import json
import os
import subprocess
from pathlib import Path


def main():
    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not gpu.startswith('GPU-') or ',' in gpu:
        raise RuntimeError('Select one idle physical GPU UUID explicitly')
    clients = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    if any(row.split(',')[0].strip() == gpu for row in clients.splitlines()):
        raise RuntimeError('Selected GPU has another compute client')
    run = Path(os.environ['GRANULEKV_TEST_RUN'])
    run.mkdir(parents=True, exist_ok=False)

    import torch
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.storage.granulekv.sparse_attention import CompactAttention
    from sglang.srt.mem_cache.storage.granulekv.sparse_policy import Selection
    from sglang.srt.mem_cache.storage.granulekv.sparse_request import (
        LayerView, SparsePoolLease, append_spans,
    )
    from sglang.srt.mem_cache.storage.granulekv.sparse_residency import Owner, PageKey, Transfer

    dtype = getattr(torch, os.environ.get("GRANULEKV_TEST_DTYPE", "float16"))
    assert dtype in (torch.float16, torch.bfloat16)
    heads = int(os.environ.get("GRANULEKV_TEST_QUERY_HEADS", "28"))
    assert heads % 4 == 0
    torch.manual_seed(208)
    pool = MHATokenToKVPool(size=512, page_size=16, dtype=dtype,
                           head_num=4, head_dim=128, layer_num=2, device='cuda',
                           enable_memory_saver=False, kv_cache_layout='nhd')
    allocator = PagedTokenToKVPoolAllocator(512, 16, dtype, 'cuda', pool, False)
    attention = CompactAttention('cuda')
    results = []
    for tokens, tail, batch in [(t,h,b) for b in (1,2,4)
                               for t,h in [(1,0),(16,0),(17,15),(33,1)]]:
        lease = SparsePoolLease(allocator, 24, 2)
        owners = [Owner(f'r{i}', tokens) for i in range(batch)]
        history = 128 + tail
        end = history + tokens
        current = tuple(range(8, (end + 15) // 16))
        logical = (0, 3, 7) + current
        selected_history = (0, 3, 7) + ((8,) if tail else ())
        selection = Selection(selected_history, logical, history, tokens)
        for layer in range(2):
            k_pool, v_pool = pool.get_kv_buffer(layer)
            k_pool.fill_(float('nan'))
            v_pool.fill_(float('nan'))
            ledger = lease.ledgers[layer]
            queries, views, expected, reservations, consumes = [], [], [], [], []
            all_keys = []
            native_expected = []
            bf16_metrics = []
            for index, owner in enumerate(owners):
                keys = {page: PageKey('test-mix', f'{index}/{page}', owner if page >= 8 else None)
                        for page in logical}
                all_keys.append(keys)
                k = torch.randn(end, 4, 128, dtype=dtype)
                v = torch.randn(end, 4, 128, dtype=dtype)
                q = torch.randn(tokens, heads, 128, dtype=dtype)
                for page in logical:
                    valid = max(0, min(16, history - page * 16))
                    ledger.acquire(keys[page], owner, index * 100 + page,
                                   host_ready=valid > 0, valid_tokens=valid)
                # Alternate physical order between layers to catch a shared page table.
                reserve_keys = [keys[p] for p in (logical if layer == 0 else tuple(reversed(logical)))]
                reservations.append(ledger.reserve_working_set(reserve_keys))
                for page in selected_history:
                    ticket = ledger.begin_transfer(keys[page], Transfer.H2D)
                    slot = ledger.pages[keys[page]].gpu_slot
                    count = min(16, history - page * 16)
                    k_pool[slot * 16 : slot * 16 + count].copy_(k[page * 16 : page * 16 + count])
                    v_pool[slot * 16 : slot * 16 + count].copy_(v[page * 16 : page * 16 + count])
                    ready = torch.cuda.Event()
                    ready.record()
                    ready.synchronize()
                    ledger.complete(ticket, success=True)
                for span in append_spans(history, tokens):
                    ticket = ledger.begin_write(keys[span.page], owner, span.end, token_count=span.tokens)
                    slot = ledger.pages[keys[span.page]].gpu_slot
                    src = slice(span.page * 16 + span.start, span.page * 16 + span.end)
                    dest = slice(slot * 16 + span.start, slot * 16 + span.end)
                    k_pool[dest].copy_(k[src])
                    v_pool[dest].copy_(v[src])
                    ready = torch.cuda.Event()
                    ready.record()
                    ready.synchronize()
                    ledger.complete(ticket, success=True)
                views.append(LayerView.ready(selection, ledger, keys))
                consumes.extend(ledger.begin_consume(keys[p] for p in logical))
                queries.append(q)
                # Oracle uses ORIGINAL logical token positions and explicit causal
                # mask, not FlashInfer's compact lengths or page table arithmetic.
                positions = torch.tensor([pos for p in logical
                                          for pos in range(p * 16, min((p + 1) * 16, end))])
                selected_k = k[positions].float().repeat_interleave(heads // 4, dim=1)
                selected_v = v[positions].float().repeat_interleave(heads // 4, dim=1)
                scores = torch.einsum('qhd,khd->hqk', q.float(), selected_k) / (128 ** .5)
                future = positions[None, :] > torch.arange(history, end)[:, None]
                scores.masked_fill_(future[None], float('-inf'))
                if dtype is torch.bfloat16:
                    from multigpu_numeric_reference import logical_reference, high_precision_metrics
                    gpu_q, gpu_k, gpu_v = q.cuda(), k[positions].cuda(), v[positions].cuda()
                    gpu_positions = positions.cuda()
                    gpu_qpositions = torch.arange(history, end, device='cuda')
                    oracle = logical_reference(gpu_q, gpu_k, gpu_v, gpu_positions,
                                               gpu_qpositions, 128**-.5)
                    native_expected.append(oracle.cpu().float())
                    bf16_metrics.append((gpu_q, gpu_k, gpu_v, gpu_positions, gpu_qpositions))
                expected.append(torch.einsum('hqk,khd->qhd', scores.softmax(-1), selected_v))
            result = attention.run(torch.cat(queries).cuda(), pool, layer, tuple(views), scale=128 ** -.5)
            output = result.wait().cpu().float()
            reference = torch.cat(expected)
            if dtype is torch.float16:
                torch.testing.assert_close(output, reference, atol=2e-3, rtol=2e-3)
            else:
                # Same fixed partition, independently gathered KV and logical mask.
                # Keep the old FP32 result; do not relabel it PASS.
                torch.testing.assert_close(output, torch.cat(native_expected), atol=0, rtol=0)
                bf16_precision = []
                for i, args in enumerate(bf16_metrics):
                    bf16_precision.append(high_precision_metrics(
                        output[i*tokens:(i+1)*tokens].to(device='cuda', dtype=dtype),
                        *args, 128**-.5))
            for ticket in consumes:
                ledger.complete(ticket, success=True)
            for reservation in reservations:
                ledger.release_working_set(reservation)
            for owner, keys in zip(owners, all_keys):
                # Real D2H of dirty pages before returning their lease.
                for page in current:
                    ticket = ledger.begin_transfer(keys[page], Transfer.D2H)
                    slot = ledger.pages[keys[page]].gpu_slot
                    backed_k = k_pool[slot * 16 : (slot + 1) * 16].cpu()
                    backed_v = v_pool[slot * 16 : (slot + 1) * 16].cpu()
                    ready = torch.cuda.Event()
                    ready.record()
                    ready.synchronize()
                    ledger.complete(ticket, success=True)
                ledger.release_owner(owner)
            results.append(dict(tokens=tokens, history=history, layer=layer, batch=batch,
                                max_abs_error=float((output-reference).abs().max()),
                                fp32_tolerance_violations=int((~torch.isclose(
                                    output,reference,atol=2e-3,rtol=2e-3)).sum()),
                                criterion=('fp32_atol_rtol_0.002' if dtype is torch.float16
                                           else 'logical_ragged_same_partition_bit_identity'),
                                bf16_precision=(bf16_precision if dtype is torch.bfloat16 else None)))
        lease.close(quiescent=True)
        assert allocator.available_size() == 512
    (run / 'result.json').write_text(json.dumps(dict(
        status='PASS', gpu=gpu, dtype=str(dtype), query_heads=heads, cases=results, model_test=False, raw_ssd_io=False,
        allocator_fully_reclaimed=True), indent=2) + '\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
