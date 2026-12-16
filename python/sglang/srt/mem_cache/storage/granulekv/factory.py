"""Optional factory; native startup does not import this module."""

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_disagg, get_memory


def create_standalone(ctx):
    """TP2 uses native ChunkCache, not the HiCache tree or controller."""
    from .multigpu.preflight import validate_model
    from .multigpu.cache import GranuleKVChunkCache
    from .host_resources import standalone_host_resources
    from .sparse_factory import attach_to_hicache

    validate_model(ctx.server_args, ctx.model_config)
    if (ctx.enable_hierarchical_cache or not ctx.disable_radix_cache
            or ctx.effective_chunked_prefill_size is None
            or ctx.is_hybrid_swa or ctx.is_hybrid_ssm or ctx.is_dsa):
        raise ValueError('standalone TP2 requires native non-hybrid ChunkCache without HiCache')
    cache = GranuleKVChunkCache(ctx.params)
    resources = standalone_host_resources(ctx.tp_worker.model_runner.token_to_kv_pool,
                                          ctx.server_args)
    attach_to_hicache(cache, ctx.tp_worker.model_runner, ctx.server_args,
                     host_resources=resources)
    return cache


def attach(ctx, cache):
    args = ctx.server_args
    memory = get_memory()
    if (
        not ctx.enable_hierarchical_cache
        or ctx.disable_radix_cache
        or ctx.is_hybrid_swa
        or ctx.is_hybrid_ssm
        or ctx.is_dsa
        or ctx.tp_size != 1
        or ctx.params.pp_size != 1
        or ctx.params.attn_cp_size != 1
    ):
        raise ValueError(
            "GranuleKV v1 requires single-GPU full attention with CPU HiCache"
        )
    if get_disagg().disaggregation_mode != "null":
        raise ValueError("GranuleKV v1 does not support PD disaggregation")
    if envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.get() != "python":
        raise ValueError("GranuleKV requires Python TreeCore")
    if (
        memory.enable_lmcache
        or memory.enable_flexkv
        or memory.hicache_storage_backend
        or memory.enable_session_radix_cache
        or args.speculative_algorithm
    ):
        raise ValueError(
            "GranuleKV v1 cannot combine external cache, sessions or speculation"
        )
    if (
        memory.hicache_mem_layout != "layer_first"
        or memory.hicache_io_backend != "kernel"
        or memory.hicache_host_memory_mode != "cache"
        or memory.hicache_write_policy != "write_through"
    ):
        raise ValueError(
            "GranuleKV requires layer_first/kernel/cache/write_through HiCache"
        )
    from .coordinator import GranuleKVCoordinator

    cache.init_hicache(args, ctx.params)
    ctx.tp_worker.register_hicache_layer_transfer_counter(
        cache.cache_controller.layer_done_counter
    )
    from .policy import GranuleKVPolicy

    if GranuleKVPolicy.from_env().name == "dense":
        cache.granulekv = GranuleKVCoordinator(cache)
    else:
        from .sparse_factory import attach_to_hicache

        attach_to_hicache(cache, ctx.tp_worker.model_runner, args)
