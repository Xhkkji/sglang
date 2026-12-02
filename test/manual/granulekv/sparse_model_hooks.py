"""Test-only model Attention oracle; uses native KV as a fully resident source.

This is deliberately not the production sparse restore path. It validates the
adapter inside Qwen before adding SSD/CPU lifecycle and scheduler integration.
"""

import json
import os
from dataclasses import asdict
from pathlib import Path

import torch

MODE = 'all_blocks'
RECORDS = []


def install():
    from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.storage.granulekv.sparse_attention import CompactAttention
    from sglang.srt.mem_cache.storage.granulekv.sparse_policy import SparseConfig, SparseSelector, page_envelopes
    from sglang.srt.mem_cache.storage.granulekv.sparse_request import LayerView

    if getattr(FlashInferAttnBackend, '_granulekv_model_gate', False):
        return
    FlashInferAttnBackend._granulekv_model_gate = True

    def status(self, mode=None):
        global MODE
        if mode is not None:
            assert mode in ('all_blocks', 'sparse')
            MODE = mode
            RECORDS.clear()
        else:
            # Engine.collective_rpc acknowledges success but discards method
            # return values. Persist the worker's records before acknowledging.
            run = Path(os.environ['GRANULEKV_TEST_RUN'])
            (run / f'{MODE}.json').write_text(json.dumps(RECORDS, indent=2) + '\n')
        return list(RECORDS)

    Scheduler.granulekv_sparse_gate_status = status

    def wrap(original, decode):
        def forward(self, q, k, v, layer, forward_batch, save_kv_cache=True):
            native_output = original(self, q, k, v, layer, forward_batch, save_kv_cache)
            fb = forward_batch
            counts = [1] * fb.batch_size if decode else fb.extend_seq_lens_cpu
            if not counts or max(counts) > 32:
                return native_output  # normal full/chunked Prefill creates the source
            histories = ([int(n) - 1 for n in fb.seq_lens_cpu]
                         if decode else fb.extend_prefix_lens_cpu)
            if min(histories) <= 0:
                return native_output
            query = q.view(-1, layer.tp_q_head_num, layer.head_dim)
            pool = self.token_to_kv_pool
            k_pool, v_pool = pool.get_kv_buffer(layer.layer_id)
            views, references, selections = [], [], []
            offset = 0
            for row, history, count in zip(fb.req_pool_indices.tolist(), histories, counts):
                end = history + count
                indices = self.req_to_token_pool.req_to_token[row, :end].long()
                q_one = query[offset : offset + count]
                keys, values = k_pool[indices], v_pool[indices]
                if MODE == 'all_blocks':
                    pages = tuple(range((end + 15) // 16))
                else:
                    selected = SparseSelector(SparseConfig()).select(
                        q_one, page_envelopes(keys[:history]), history)
                    pages = selected.attention
                physical = tuple(int(indices[p * 16]) // 16 for p in pages)
                views.append(LayerView(pages, physical, (end - 1) % 16 + 1,
                                       history, count, 16))
                positions = torch.tensor([pos for p in pages
                                          for pos in range(p * 16, min((p + 1) * 16, end))],
                                         device=q.device)
                selected_k = keys[positions].float().repeat_interleave(7, dim=1)
                selected_v = values[positions].float().repeat_interleave(7, dim=1)
                scores = torch.einsum('qhd,khd->hqk', q_one.float(), selected_k) * layer.scaling
                future = positions[None] > torch.arange(history, end, device=q.device)[:, None]
                scores.masked_fill_(future[None], float('-inf'))
                references.append(torch.einsum('hqk,khd->qhd', scores.softmax(-1), selected_v))
                selections.append(len(pages))
                offset += count
            if not hasattr(self, '_compact_gate'):
                self._compact_gate = CompactAttention(q.device)
            result = self._compact_gate.run(query, pool, layer.layer_id, tuple(views), scale=layer.scaling)
            output = result.wait()
            reference = torch.cat(references)
            try:
                torch.testing.assert_close(output.float(), reference, atol=2e-3, rtol=2e-3)
                if MODE == 'all_blocks':
                    torch.testing.assert_close(output.reshape_as(native_output), native_output,
                                               atol=2e-3, rtol=2e-3)
            except AssertionError:
                # Save only referenced pages once, not the model or full KV pool.
                # This survives the scheduler's fatal-error process shutdown and
                # permits isolated replay without loading the model repeatedly.
                run = Path(os.environ['GRANULEKV_TEST_RUN'])
                physical = sorted({p for view in views for p in view.physical_pages})
                page_ids = torch.tensor(physical, device=q.device)
                native = native_output.reshape_as(output).float()
                record = dict(mode=MODE, layer=layer.layer_id, decode=decode,
                              query_tokens=counts, history_tokens=histories,
                              native_reference_max_abs=float((native-reference).abs().max()),
                              compact_reference_max_abs=float((output.float()-reference).abs().max()),
                              compact_native_max_abs=float((output.float()-native).abs().max()),
                              head_max_abs=(output.float()-reference).abs().amax(dim=(0, 2)).cpu().tolist(),
                              tf32=torch.backends.cuda.matmul.allow_tf32)
                (run / 'failure.json').write_text(json.dumps(record, indent=2) + '\n')
                torch.save(dict(query=query.detach().cpu(), native=native.cpu(),
                                compact=output.detach().cpu(), reference=reference.detach().cpu(),
                                k_pages=k_pool.view(-1, 16, 4, 128)[page_ids].detach().cpu(),
                                v_pages=v_pool.view(-1, 16, 4, 128)[page_ids].detach().cpu(),
                                physical=physical, views=[asdict(view) for view in views],
                                scale=layer.scaling, record=record), run / 'failure.pt')
                raise
            RECORDS.append(dict(mode=MODE, layer=layer.layer_id, query_tokens=counts,
                                history_tokens=histories, selected_pages=selections,
                                max_abs_error=float((output.float() - reference).abs().max())))
            return output.reshape_as(native_output)
        return forward

    FlashInferAttnBackend.forward_extend = wrap(FlashInferAttnBackend.forward_extend, False)
    FlashInferAttnBackend.forward_decode = wrap(FlashInferAttnBackend.forward_decode, True)
