"""Independent logical-KV BF16 oracle, never imported by the serving route.

Paged production partitions 256 page16 pages. Ragged FA2 expresses the same
partition in TOKENS, not pages. Gather order and the original-position mask
remain independent of production's physical page table and causal lengths.
"""
import torch

SPLIT_TOKENS = 256 * 16


def logical_reference(query, k, v, positions, qpositions, scale, wrapper=None):
    from flashinfer import BatchPrefillWithRaggedKVCacheWrapper

    if (positions.numel() != k.shape[0] or qpositions.numel() != query.shape[0]
            or not bool((positions[1:] > positions[:-1]).all())
            or not torch.equal(positions[-len(query):], qpositions)):
        raise ValueError('logical KV must be sorted and include every current query token')
    if wrapper is None:
        wrapper = BatchPrefillWithRaggedKVCacheWrapper(
            torch.empty(128 * 1024**2, dtype=torch.uint8, device=query.device),
            kv_layout='NHD', backend='fa2')
    mask = positions[None, :] <= qpositions[:, None]
    wrapper.plan(torch.tensor([0, len(query)], dtype=torch.int32),
                 torch.tensor([0, len(k)], dtype=torch.int32),
                 query.shape[1], k.shape[1], query.shape[-1],
                 custom_mask=mask, sm_scale=scale, pos_encoding_mode='NONE',
                 q_data_type=query.dtype, kv_data_type=k.dtype,
                 fixed_split_size=SPLIT_TOKENS)
    return wrapper.run(query.contiguous(), k.contiguous(), v.contiguous())


def high_precision_metrics(output, query, k, v, positions, qpositions, scale, *, native_output=None):
    """FP64 mathematical oracle with explicit BF16 representation accounting.

    Keep the old .002 abs/rel result and native comparison visible, even when
    they fail. BF16 has three rounding sites in FA2: unnormalized P, partial O
    (when split), final O. With u=eps(BF16)/2 and A=sum(p*abs(V)), rounding P
    and its denominator contributes <=2u/(1-u)*A. Rounding partial and final
    O contributes <=[u*(1+u)+u*(1+u)**2]/(1-u)*A. Thus the conservative bound
    is (4u+3u**2+u**3)/(1-u)*A, including the non-split case. Keep the original
    .002 abs/rel budget for FP32 QK/exp/accumulation on top, not a tuned BF16
    scalar tolerance. Strict independent same-partition identity is separate.
    Native errors are diagnostics, never an automatically increasing tolerance.
    """
    group = query.shape[1] // k.shape[1]
    kk = k.double().repeat_interleave(group, dim=1)
    vv = v.double().repeat_interleave(group, dim=1)
    references = []
    magnitudes = []
    for start in range(0, len(query), 4):
        stop = start + 4
        scores = torch.einsum('qhd,khd->hqk', query[start:stop].double(), kk) * scale
        mask = positions[None, :] <= qpositions[start:stop, None]
        scores.masked_fill_(~mask[None], float('-inf'))
        probabilities = scores.softmax(-1)
        references.append(torch.einsum('hqk,khd->qhd', probabilities, vv))
        magnitudes.append(torch.einsum('hqk,khd->qhd', probabilities, vv.abs()))
    reference = torch.cat(references)
    actual = output.double()
    if not bool(torch.isfinite(actual).all() and torch.isfinite(reference).all()):
        raise AssertionError('nonfinite Attention result/reference')
    nearest = reference.to(output.dtype).double()
    unavoidable = (nearest - reference).abs()
    error = (actual - reference).abs()
    old_budget = .002 + .002 * reference.abs()
    excess = (error - unavoidable).clamp_min(0)
    metrics = dict(max_abs_error=float(error.max()), rms_error=float(error.square().mean().sqrt()),
        old_fp64_002_violations=int((error > old_budget).sum()),
        nearest_bf16_old_002_violations=int((unavoidable > old_budget).sum()),
        max_extra_error=float(excess.max()),
        extra_error_002_violations=int((excess > old_budget).sum()))
    baseline = unavoidable
    if native_output is not None:
        native_error = (native_output.double() - reference).abs()
        if not bool(torch.isfinite(native_output).all()):
            raise AssertionError('nonfinite native DCA result')
        baseline = torch.maximum(unavoidable, native_error)
        metrics.update(native_max_abs_error=float(native_error.max()),
            native_rms_error=float(native_error.square().mean().sqrt()),
            native_old_fp64_002_violations=int((native_error > old_budget).sum()))
    regression = (error - baseline).clamp_min(0)
    metrics.update(max_extra_error_vs_baseline=float(regression.max()),
        baseline_extra_002_violations=int((regression > old_budget).sum()))
    u = torch.finfo(output.dtype).eps / 2
    roundoff_bound = ((4*u + 3*u*u + u**3)/(1-u)) * torch.cat(magnitudes)
    metrics.update(bf16_unit_roundoff=u,
        roundoff_bound_violations=int((error > roundoff_bound + old_budget).sum()),
        max_roundoff_bound=float(roundoff_bound.max()))
    if metrics['roundoff_bound_violations']:
        raise AssertionError(f'Attention error beyond derived BF16 rounding + original FP32 budget: {metrics}')
    return metrics


def native_reference(query, k, v, scale):
    # Only first-chunk/scale1 semantics. Inputs already have ORIGINAL-position
    # RoPE; native DCA does no RoPE in this Attention function. The independently
    # validated logical mask is causal over a sorted selection with a full tail.
    from sglang.srt.layers.attention.dual_chunk_flashattention_backend import DualChunkFlashAttentionBackend
    native = object.__new__(DualChunkFlashAttentionBackend)
    native.original_max_position_embeddings = 262144
    return native._dual_chunk_flash_attn_prefill_func(
        query, query, query, query, query, k, v, None, softmax_scale=scale,
        chunk_size=262144, local_size=8192, scaling_factor=1.,
        k_length=len(k), sparse_attn_enabled=False)
