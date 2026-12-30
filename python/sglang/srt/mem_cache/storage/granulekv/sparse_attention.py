"""Eager compact Attention over real, independently mapped per-layer pages.

The caller has already applied RoPE at ORIGINAL logical positions, completed
the current K/V writes and pinned each LayerView through the returned event.
This adapter does not allocate KV, select blocks or publish a radix prefix.
"""

from dataclasses import dataclass
from itertools import accumulate

import torch

from .sparse_request import LayerView


@dataclass
class AttentionResult:
    output: torch.Tensor
    completion: torch.cuda.Event
    lse: torch.Tensor | None = None

    def wait(self):
        self.completion.synchronize()
        return self.output


class CompactAttention:
    def __init__(self, device, *, workspace_bytes=128 * 1024**2):
        from flashinfer import BatchPrefillWithPagedKVCacheWrapper

        self.workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=device)
        self.wrapper = BatchPrefillWithPagedKVCacheWrapper(
            self.workspace, kv_layout="NHD", backend="fa2"
        )
        self.pending = None
        self._metadata_buffers = {}

    def _host_metadata(self, name, values):
        """Reuse pinned staging, only after the preceding consumer completed."""
        size = len(values)
        buffer = self._metadata_buffers.get(name)
        if buffer is None or buffer.numel() < size:
            buffer = torch.empty(max(size, 2 * (buffer.numel() if buffer is not None else 0)),
                                 dtype=torch.int32, pin_memory=True)
            self._metadata_buffers[name] = buffer
        result = buffer[:size]
        result.numpy()[:] = values
        return result

    def run(self, query, pool, layer_id: int, views: tuple[LayerView, ...], *, scale: float, causal=True, return_lse=False):
        from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

        if (type(pool) is not MHATokenToKVPool or pool.kv_cache_layout != 'nhd'
                or pool.is_quantized_kv_cache or pool.post_capture_active):
            raise ValueError("compact Attention requires stable ordinary NHD MHA KV")
        if not views or any(view.page_size != 16 for view in views):
            raise ValueError("compact Attention requires page16 layer views")
        if (query.ndim != 3 or query.shape[0] != sum(view.query_tokens for view in views)
                or query.dtype not in (torch.float16, torch.bfloat16) or not query.is_cuda):
            raise ValueError("invalid FP16/BF16 CUDA query batch")
        k, v = pool.get_kv_buffer(layer_id)
        if (query.shape[-1] != k.shape[-1] or query.shape[1] % k.shape[1]
                or k.device != query.device or k.dtype != query.dtype
                or k.shape != v.shape or not k.is_contiguous() or not v.is_contiguous()):
            raise ValueError("query and NHD GQA KV geometry differ")
        if self.pending is not None:
            # Initial correctness path: do not reuse wrapper workspace or index
            # buffers until the previous kernel actually completed.
            self.pending.synchronize()
        indices = [page for view in views for page in view.physical_pages]
        if any(page < 0 or (page + 1) * 16 > k.shape[0] for page in indices):
            raise ValueError("Attention page outside native pool")
        device = query.device
        qo_indptr = self._host_metadata('qo', [0, *accumulate(view.query_tokens for view in views)])
        kv_indptr = self._host_metadata('kv', [0, *accumulate(len(view.physical_pages) for view in views)])
        host_indices = self._host_metadata('indices', indices)
        page_buffer = self._metadata_buffers.get('device_indices')
        if page_buffer is None or page_buffer.numel() < len(indices):
            page_buffer = torch.empty(self._metadata_buffers['indices'].numel(),
                                      dtype=torch.int32, device=device)
            self._metadata_buffers['device_indices'] = page_buffer
        page_indices = page_buffer[:len(indices)]
        page_indices.copy_(host_indices, non_blocking=True)
        last_len = self._host_metadata('last', [view.last_page_len for view in views])
        self.wrapper.plan(
            qo_indptr, kv_indptr, page_indices, last_len,
            query.shape[1], k.shape[1], query.shape[2], 16,
            causal=causal, pos_encoding_mode="NONE", sm_scale=scale,
            q_data_type=query.dtype, kv_data_type=k.dtype, non_blocking=False,
            # FA2's automatic split count depends on batch size. Fix the
            # reduction partition in pages so identical compact views do not
            # change softmax rounding when a second request joins the batch.
            fixed_split_size=256,
        )
        output = self.wrapper.run(
            query.contiguous(),
            (k.view(-1, 16, k.shape[1], k.shape[2]),
             v.view(-1, 16, v.shape[1], v.shape[2])),
            return_lse=return_lse,
        )
        lse = None
        if return_lse:
            output, lse = output
        self.pending = torch.cuda.Event()
        self.pending.record(torch.cuda.current_stream(device))
        # Retain metadata allocations through completion, including the CUDA
        # index buffer accessed by the kernel. Replaced only after the wait above.
        self.metadata = qo_indptr, kv_indptr, page_indices, last_len
        return AttentionResult(output, self.pending, lse)
