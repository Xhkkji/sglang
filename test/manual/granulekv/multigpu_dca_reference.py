"""First-chunk full-selection diagnostic against the actual native DCA method.

No SSD or model weights; this is an Attention adapter test, not model quality
or IO acceptance. Original logical positions and the native scale are retained.
"""
import torch


def run():
    from flashinfer import single_prefill_with_kv_cache
    from sglang.srt.layers.attention.dual_chunk_flashattention_backend import DualChunkFlashAttentionBackend
    from sglang.srt.mem_cache.storage.granulekv.multigpu.dca import intra_query

    native = object.__new__(DualChunkFlashAttentionBackend)
    native.original_max_position_embeddings = 262144
    torch.manual_seed(2901)
    cases = []
    for history, count in ((0, 17), (1007, 17), (8191, 1), (8191, 17)):
        q = torch.randn(count, 20, 128, device='cuda', dtype=torch.bfloat16) * .2
        packed = torch.cat([q.flatten(1)] + [torch.randn_like(q.flatten(1)) for _ in range(4)], dim=-1)
        restored = intra_query(packed, 20 * 128).view_as(q)
        assert torch.equal(restored, q)
        k = torch.randn(history+count, 4, 128, device='cuda', dtype=torch.bfloat16) * .2
        v = torch.randn_like(k) * .2
        expected = native._dual_chunk_flash_attn_prefill_func(
            q, q+1, q+2, q+3, q+4, k, v, None,
            softmax_scale=128**-.5, chunk_size=262144, local_size=8192,
            scaling_factor=1., k_length=history+count, sparse_attn_enabled=False)
        positions = torch.arange(history+count, device='cuda')
        mask = positions[None, :] <= torch.arange(history, history+count, device='cuda')[:, None]
        actual = single_prefill_with_kv_cache(restored, k, v, custom_mask=mask,
                                            sm_scale=128**-.5, backend='fa2')
        torch.testing.assert_close(actual.float(), expected.float(), atol=.002, rtol=.002)
        cases.append(dict(history=history, query=count, max_abs_error=float((actual.float()-expected.float()).abs().max())))
    torch.cuda.synchronize()
    return dict(status='PASS', criterion='native_dca_atol_rtol_0.002', cases=cases,
                sparse_selection=False, real_ssd=False)
