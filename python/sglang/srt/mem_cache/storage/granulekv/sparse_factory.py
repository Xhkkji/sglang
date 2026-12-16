"""Sparse composition over native HiCache pools; no production selector here.

The existing dense/mix selector calls this only for Mix. Dense and Sparse
must never create two SSD runtimes for the same deployment.
"""

import torch

from .sparse_admission import SparseAdmissionController
from .sparse_engine import SparseDispatchBackend, SparseEngineCoordinator
from .sparse_placement import FixedLayerPlacement
from .sparse_policy import SparseConfig
from .sparse_prefetch import LayerWindowPrefetcher
from .sparse_resources import SparseResourceManager
from .sparse_store import SparseBlockStore


def attach_to_hicache(cache, model_runner, server_args, *, config=None, selector=None, host_resources=None):
    from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

    import os
    multi = bool(os.environ.get('SGLANG_GRANULEKV_TP_DEPLOYMENT'))
    args = server_args
    if (not args.disable_cuda_graph or args.enable_mixed_chunk or args.speculative_algorithm
            or (args.enable_priority_scheduling and not args.disable_priority_preemption)
            or args.tp_size != (2 if multi else 1) or args.pp_size != 1):
        raise ValueError('Sparse Mix requires eager TP1/PP1 without mixed chunks or preemption')
    if (getattr(cache, 'granulekv', None) is not None or getattr(cache, 'granulekv_sparse', None) is not None
            or (host_resources is None and (getattr(cache, 'host_pool_group', None) is None
                                          or cache.cache_controller is None))):
        raise ValueError('Sparse Mix requires unclaimed native HiCache pools')
    pool = model_runner.token_to_kv_pool
    if host_resources is None:
        from .host_resources import host_resources as resolve_host_resources
        host_resources = resolve_host_resources(cache)
    cache.granulekv_host_resources = host_resources
    host = host_resources.pool
    if (type(pool) is not MHATokenToKVPool or pool.kv_cache_layout != 'nhd'
            or pool.is_quantized_kv_cache or pool.post_capture_active
            or pool.k_buffer[0].dtype not in (torch.float16, torch.bfloat16)
            or host.layout != 'layer_first' or host.page_size != 16 or cache.page_size != 16):
        raise ValueError('Sparse Mix requires stable FP16/BF16 NHD MHA and layer_first/page16 host pools')
    config = config or SparseConfig()
    heads = model_runner.model_config.num_attention_heads
    summary_bytes = pool.layer_num * 2 * pool.head_num * pool.head_dim * 2
    workspace_bytes = 128 * 1024**2 + pool.layer_num * heads * pool.head_dim * 2
    # Bound separate summary/Attention allocations against remaining physical
    # memory. They are not slots in the already allocated native KV pool.
    free_bytes, _ = torch.cuda.mem_get_info(pool.k_buffer[0].device)
    request_capacity = max(1, args.max_running_requests or 2)
    # 256K metadata plus Extend workspace exceeds the old 1GiB/request cap. Bound
    # the actual summary + maximum supported Extend workspace by free memory.
    context = model_runner.model_config.context_len
    extended_workspace = 128*1024**2 + pool.layer_num*1024*heads*pool.head_dim*2
    per_request = ((context+15)//16)*summary_bytes + extended_workspace
    auxiliary_capacity = min(request_capacity * max(1024**3, per_request), free_bytes // 2)
    admission = SparseAdmissionController(
        host_page_capacity=host.size//16, gpu_page_capacity=pool.size//16,
        config=config, query_heads=heads, max_query_tokens=1,
        auxiliary_capacity_bytes=auxiliary_capacity,
        summary_bytes_per_page=summary_bytes, workspace_bytes_per_request=workspace_bytes)
    coordinator_type = SparseEngineCoordinator
    tp_context = None
    if multi:
        from sglang.srt.distributed import get_tp_group
        from .multigpu.tp import TPContext, TPSelector, TPCoordinator
        tp_context = TPContext(get_tp_group())
        admission.local_query_heads = heads // args.tp_size
        if heads % args.tp_size or pool.head_num * args.tp_size != model_runner.model_config.hf_config.num_key_value_heads:
            raise ValueError('TP2 requires evenly sharded query and KV heads')
        selector = TPSelector(config,tp_context)
        coordinator_type = TPCoordinator
        # Native pools/costs can differ by rank; admission uses common minima.
        caps=tp_context.gather('capacities',(admission.auxiliary_capacity,admission.host_capacity,admission.gpu_capacity))
        admission.auxiliary_capacity,admission.host_capacity,admission.gpu_capacity=map(min,zip(*caps))
    # Validate a single query's minimum lease before claiming the SSD.
    admission.requirements(prompt_tokens=1, max_output_tokens=1)
    from .runtime import GranuleKVRuntime

    runtime = GranuleKVRuntime(pool, host, 16, store_factory=SparseBlockStore)
    try:
        resources = SparseResourceManager(admission, cache.token_to_kv_pool_allocator,
            cache, runtime.store, pool.layer_num, 'sparse-mix:' + args.model_path)
        coordinator = coordinator_type(cache, resources, pool, host, runtime, config,
            selector=selector, prefetch_factory=LayerWindowPrefetcher,
            placement=FixedLayerPlacement(frozenset(range(0,pool.layer_num,2))))
        if tp_context is not None:
            coordinator.tp_context = tp_context
            coordinator.shared_gpu_pages = 4096
        coordinator.shared_request_capacity = request_capacity
        coordinator.overlap_enabled = not args.disable_overlap_schedule
        from .sparse_prefix import SparsePrefixCatalog
        import json
        catalog_type = SparsePrefixCatalog
        if multi:
            from .multigpu.radix import TPPrefixCatalog
            from functools import partial
            catalog_type = partial(TPPrefixCatalog, threshold=model_runner.attn_backend.sparse_attention_threshold)
        coordinator.prefix_catalog = catalog_type(cache, runtime, json.dumps(
            dict(model=args.model_path, config=model_runner.model_config.hf_config.to_dict(),
                 dtype=str(pool.k_buffer[0].dtype), layout='nhd', page_size=16,
                 **(dict(tp_size=2,rank=tp_context.rank,local_kv_heads=pool.head_num) if multi else {})), sort_keys=True))
        backend_type = SparseDispatchBackend
        dca = getattr(model_runner.model_config.hf_config, 'dual_chunk_attention_config', None)
        if dca:
            from .multigpu.dca import FirstChunkDCADispatch, first_chunk_limit
            if not multi or context > first_chunk_limit(dca):
                raise ValueError('reviewed DCA Mix requires TP2 within the first chunk')
            coordinator.dca_first_chunk_limit = first_chunk_limit(dca)
            backend_type = FirstChunkDCADispatch
        backend = backend_type(model_runner.attn_backend, coordinator)
    except BaseException:
        runtime.close()
        raise
    cache.granulekv_sparse = coordinator
    model_runner.attn_backend = backend
    return coordinator
