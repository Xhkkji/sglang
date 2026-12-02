"""Test-only layer replay BEFORE native current-token KV write/Attention.

Native history is an explicit fixture. Independent CPU/GPU pools own the
replay; the production factory, scheduler and native backend are unchanged.
"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch

RECORDS = []


class ReplayBatch:
    batch_size = 1

    def __init__(self, mode):
        self.forward_mode = mode

    def __getattr__(self, name):
        raise AssertionError(f'Sparse replay touched native metadata: {name}')


def replay(q, k, v, old_k, old_v, layer, mode, sparse):
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
    from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
    from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
    from sglang.srt.mem_cache.storage.granulekv.sparse_backend import GranuleKVSparseBackend, SparseLayerPlan
    from sglang.srt.mem_cache.storage.granulekv.sparse_execution import SynchronousSparseExecutor
    from sglang.srt.mem_cache.storage.granulekv.sparse_host import SparseHostLease
    from sglang.srt.mem_cache.storage.granulekv.sparse_policy import SparseConfig, SparseSelector, Selection, page_envelopes
    from sglang.srt.mem_cache.storage.granulekv.sparse_request import SparsePoolLease, SparseRequestState
    from sglang.srt.mem_cache.storage.granulekv.sparse_residency import Owner, PageKey

    history, count = len(old_k), len(q)
    end = history + count
    query = q.reshape(count, layer.tp_q_head_num, layer.head_dim)
    new_k, new_v = k.reshape(count, layer.tp_k_head_num, layer.head_dim), v.reshape(count, layer.tp_v_head_num, layer.head_dim)
    if sparse:
        selection = SparseSelector(SparseConfig(budget=1)).select(query, page_envelopes(old_k), history)
    else:
        selection = Selection(tuple(range((history + 15)//16)), tuple(range((end + 15)//16)), history, count)
    capacity = (len(selection.attention) + 3) * 16
    pool = MHATokenToKVPool(capacity, 16, torch.float16, layer.tp_k_head_num,
                           layer.head_dim, 1, 'cuda', enable_memory_saver=False, kv_cache_layout='nhd')
    allocator = PagedTokenToKVPoolAllocator(capacity, 16, torch.float16, 'cuda', pool, False)
    host = MHATokenToKVPoolHost(pool, max(2, (end + capacity - 1)//capacity + 1), 0, 16, 'layer_first')
    lease = SparsePoolLease(allocator, len(selection.attention), 1)
    # Reverse the real allocated page order to exercise a nonlogical mapping.
    lease.ledgers[0].free.reverse()
    host_lease = SparseHostLease(SimpleNamespace(page_size=16, host_pool_group=host), lease.ledgers)
    indices = host_lease.allocate((end + 15)//16)
    host.k_buffer[0][indices[:history]] = old_k.cpu()
    host.v_buffer[0][indices[:history]] = old_v.cpu()
    owner = Owner('layer-replay', 1)
    state = SparseRequestState(owner, history, 1)
    state.begin(count)
    ledger = lease.ledgers[0]
    keys = {}
    for p in range((end + 15)//16):
        valid = max(0, min(16, history - p*16))
        keys[p] = PageKey('backend-test', str(p), owner)
        ledger.acquire(keys[p], owner, int(indices[p*16])//16,
                       valid_tokens=valid, host_ready=valid > 0)
    executor = SynchronousSparseExecutor(pool, host, lease)
    backend = GranuleKVSparseBackend(executor, state, lambda *_: SparseLayerPlan(selection, keys))
    fb = ReplayBatch(mode)
    local_layer = RadixAttention(layer.tp_q_head_num, layer.head_dim, layer.scaling,
                                layer.tp_k_head_num, 0)
    backend.init_forward_metadata(fb)
    pool.k_buffer[0].fill_(float('nan'))
    pool.v_buffer[0].fill_(float('nan'))
    with forward_context(ForwardContext(attn_backend=backend)):
        output = local_layer(q, new_k, new_v, fb)
    all_k, all_v = torch.cat((old_k, new_k)), torch.cat((old_v, new_v))
    positions = torch.tensor([i for p in selection.attention for i in range(p*16, min(end, p*16+16))], device=q.device)
    repeat = layer.tp_q_head_num // layer.tp_k_head_num
    ref_k, ref_v = all_k[positions].float().repeat_interleave(repeat, 1), all_v[positions].float().repeat_interleave(repeat, 1)
    scores = torch.einsum('qhd,khd->hqk', query.float(), ref_k) * layer.scaling
    scores.masked_fill_((positions[None] > torch.arange(history, end, device=q.device)[:, None])[None], float('-inf'))
    reference = torch.einsum('hqk,khd->qhd', scores.softmax(-1), ref_v).reshape_as(output)
    torch.testing.assert_close(output.float(), reference, atol=.002, rtol=.002)
    for logical, physical in zip(backend.last_execution.view.logical_pages, backend.last_execution.view.physical_pages):
        n = min(16, end-logical*16)
        assert torch.equal(pool.k_buffer[0][physical*16:physical*16+n], all_k[logical*16:logical*16+n])
        assert torch.equal(pool.v_buffer[0][physical*16:physical*16+n], all_v[logical*16:logical*16+n])
    assert torch.equal(host.k_buffer[0][indices[:end]].cpu(), all_k.cpu())
    assert torch.equal(host.v_buffer[0][indices[:end]].cpu(), all_v.cpu())
    assert state.history_tokens == end and not ledger.tickets and not ledger.reservations
    state.cancel()
    ledger.release_owner(owner)
    for key in keys.values():
        ledger.reclaim(key)
    host_lease.close()
    lease.close(quiescent=True)
    assert allocator.available_size() == capacity and host.available_size() == host.size
    host.destroy()
    return output, dict(sparse=sparse, history=history, query_tokens=count,
                       selected_pages=len(selection.attention), total_pages=(end+15)//16,
                       cpu_reads=backend.last_execution.cpu_reads,
                       max_abs_error=float((output.float()-reference).abs().max()), reclaimed=True)


def install():
    from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
    from sglang.srt.managers.scheduler import Scheduler

    def dump(self):
        (Path(os.environ['GRANULEKV_TEST_RUN'])/'layers.json').write_text(json.dumps(RECORDS, indent=2)+'\n')

    Scheduler.granulekv_backend_gate_dump = dump

    def wrap(original, decode):
        def forward(self, q, k, v, layer, fb, save_kv_cache=True):
            counts = [1]*fb.batch_size if decode else fb.extend_seq_lens_cpu
            history = int(fb.seq_lens_cpu[0])-1 if decode else fb.extend_prefix_lens_cpu[0]
            tag = (decode, history % 16, counts[0])
            if (layer.layer_id != 27 or fb.batch_size != 1 or history <= 0
                    or counts[0] > 33 or any(tuple(r['tag']) == tag for r in RECORDS)):
                return original(self, q, k, v, layer, fb, save_kv_cache)
            row = self.req_to_token_pool.req_to_token[fb.req_pool_indices[0]].clone()
            native_k, native_v = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
            indices = row[:history].long()
            old_k, old_v = native_k[indices].clone(), native_v[indices].clone()
            # Include upcoming destinations in the unchanged-native check.
            touched = torch.cat((indices, fb.out_cache_loc.long())).unique()
            before_k, before_v = native_k[touched].clone(), native_v[touched].clone()
            full, first = replay(q, k, v, old_k, old_v, layer, fb.forward_mode, False)
            _, second = replay(q, k, v, old_k, old_v, layer, fb.forward_mode, True)
            assert torch.equal(row, self.req_to_token_pool.req_to_token[fb.req_pool_indices[0]])
            torch.testing.assert_close(native_k[touched], before_k, rtol=0, atol=0, equal_nan=True)
            torch.testing.assert_close(native_v[touched], before_v, rtol=0, atol=0, equal_nan=True)
            native_output = original(self, q, k, v, layer, fb, save_kv_cache)
            torch.testing.assert_close(full, native_output, atol=.002, rtol=.002)
            RECORDS.append(dict(tag=tag, layer=layer.layer_id, native_unchanged=True, cases=[first, second]))
            dump(None)
            return native_output  # explicit oracle replay, not production Sparse serving
        return forward

    FlashInferAttnBackend.forward_decode = wrap(FlashInferAttnBackend.forward_decode, True)
    FlashInferAttnBackend.forward_extend = wrap(FlashInferAttnBackend.forward_extend, False)
