"""Optional factory; native startup does not import this module."""

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_disagg, get_memory


def attach(ctx, cache):
    args = ctx.server_args
    memory = get_memory()
    if (
        ctx.enable_hierarchical_cache
        or ctx.disable_radix_cache
        or ctx.is_hybrid_swa
        or ctx.is_hybrid_ssm
        or ctx.is_dsa
        or ctx.tp_size != 1
        or ctx.params.pp_size != 1
        or ctx.params.attn_cp_size != 1
    ):
        raise ValueError(
            "GranuleKV v1 requires single-GPU full attention without CPU HiCache"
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
    from .linker import GranuleKVLinker

    linker = GranuleKVLinker(args, ctx.params)
    try:
        cache.init_cache_linker(linker)
        ctx.tp_worker.register_hicache_layer_transfer_counter(linker.layer_done_counter)
        ctx.tp_worker.model_runner.granulekv_layer_counter = linker.layer_done_counter
    except BaseException:
        linker.close()
        raise
