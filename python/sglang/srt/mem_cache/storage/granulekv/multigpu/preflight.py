"""Pure model/capacity checks, before allocating KV or starting an IO owner."""
import math

from .dca import first_chunk_limit


def validate_model(args, model_config):
    from ..policy import GranuleKVPolicy
    if GranuleKVPolicy.from_env().name != 'mix':
        raise ValueError('reviewed TP2 route requires Mix')
    hf = model_config.hf_config
    if (args.tp_size != 2 or args.pp_size != 1 or args.page_size != 16
            or not args.disable_cuda_graph or not args.disable_overlap_schedule
            or args.enable_hierarchical_cache or args.enable_mixed_chunk
            or args.speculative_algorithm
            or getattr(args, 'disaggregation_mode', 'null') != 'null'):
        raise ValueError('TP2 Mix requires BF16/page16/eager/synchronous/PP1 without HiCache or PD')
    if str(model_config.dtype) not in ('torch.bfloat16', 'bfloat16'):
        raise ValueError('reviewed TP2 model route requires BF16')
    if (hf.num_attention_heads % 2 or hf.num_key_value_heads % 2
            or hf.num_attention_heads % hf.num_key_value_heads
            or getattr(hf, 'use_sliding_window', False)
            or getattr(args, 'enable_lmcache', False)
            or getattr(args, 'enable_flexkv', False)
            or getattr(args, 'hicache_storage_backend', None)
            or getattr(args, 'enable_session_radix_cache', False)
            or (getattr(args, 'enable_priority_scheduling', False)
                and not getattr(args, 'disable_priority_preemption', False))):
        raise ValueError('unsupported TP2 head geometry or concurrent cache/lifecycle owner')
    dca = getattr(hf, 'dual_chunk_attention_config', None)
    if (not dca or args.attention_backend != 'dual_chunk_flash_attn'
            or model_config.context_len > first_chunk_limit(dca)):
        raise ValueError('native DCA config/backend must be retained within its first chunk')
    if args.hicache_size <= 0 or args.chunked_prefill_size != 1024:
        raise ValueError('TP2 requires explicit host budget and native Prefill chunk1024')


def capacity(config, *, input_tokens, output_tokens, batch, rank_bytes,
             host_bytes, gpu_tokens):
    """Whole-prefix capacity plus private tails, never just Sparse residency."""
    limit = first_chunk_limit(config['dual_chunk_attention_config'])
    if min(input_tokens, output_tokens, batch) <= 0 or input_tokens + output_tokens > limit:
        raise ValueError('input plus output exceeds the reviewed first DCA chunk')
    per_token = (config['num_hidden_layers'] * 2 * (config['num_key_value_heads']//2)
                 * (config['hidden_size']//config['num_attention_heads']) * 2)
    history = max(0, (input_tokens - 1)//16)
    total = math.ceil((input_tokens + output_tokens)/16)
    pages = history + batch * (total-history)
    # Populate captures the complete native prompt; retain room for request tail.
    staging = math.ceil(input_tokens/16)*16*per_token
    needed = max(staging, pages*16*per_token)
    if needed > rank_bytes or needed > host_bytes:
        raise ValueError('rank SSD/host budget cannot fit full prefix and private tails')
    if gpu_tokens <= input_tokens + 32:
        raise ValueError('native Prefill requires full prompt capacity before Sparse restore')
    return dict(kv_bytes_per_token_per_rank=per_token,required_bytes=needed,
                first_chunk_limit=limit)
