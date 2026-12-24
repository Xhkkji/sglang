"""Idle-only corpus build/import RPC, used by the explicit experiment runner."""
def install():
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.storage.granulekv.persistent_prefix import export_catalog,import_catalog
    import json
    import os
    from pathlib import Path
    bounded=os.getenv("GKV_TP1_BOUNDED")=="1"
    if bounded:
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parent))
        import bounded_single
        bounded_single.install()

    def control(self,action,report_path):
        sparse=getattr(self.tree_cache,'granulekv_sparse',None)
        if sparse is None or sparse.sessions or not self.is_fully_idle():
            raise RuntimeError('persistent prefix requires an idle engine')
        sparse.runtime.drain()
        if action=='export': result=export_catalog(sparse.prefix_catalog)
        elif bounded and action=="audit":
            result=sparse.resources.history.snapshot()
        elif bounded and action in ("mode-direct","mode-lru","mode-joint"):
            sparse.resources.admission.bounded_mode=action[5:]
            result={"mode":action[5:]}
        elif action=='import':
            if bounded:
                bounded_single.setup(sparse)
            result=import_catalog(sparse.prefix_catalog,self.server_args.model_path)
            if os.environ.get('GRANULEKV_PREFIX_COMPARISON') == '1':
                assert sparse.pool.size == 131072
                sparse.shared_gpu_pages = 8192
                sparse.shared_request_capacity = 4
                sparse.enable_shared()
                admission = sparse.resources.admission
                pages, _ = admission.requirements(prompt_tokens=262144, max_output_tokens=512)
                required = 4 * admission.auxiliary_bytes(pages)
                if admission.auxiliary_capacity < required:
                    raise RuntimeError('fixed B4 recipe needs more summary/workspace headroom; do not silently serialize')
                result.update(gpu_pool_tokens=sparse.pool.size, shared_gpu_pages=sparse.resources.gpu_pages,
                              auxiliary_required=required, auxiliary_capacity=admission.auxiliary_capacity)
        else: raise ValueError(action)
        Path(report_path).write_text(json.dumps(result,indent=2)+'\n')
    Scheduler.granulekv_persistent_prefix=control

    if os.environ.get('GRANULEKV_PREFIX_COMPARISON') == '1':
        # Experiment-only logical context. Keep tuple[0] physical capacity and
        # the native request row/allocator unchanged. No production flag.
        from sglang.srt.managers.tp_worker import TpModelWorker
        original = TpModelWorker.get_worker_info
        def worker_info(self):
            info = list(original(self))
            assert self.server_args.cache_io_backend == 'granulekv'
            assert os.environ.get('SGLANG_GRANULEKV_POLICY') == 'mix'
            assert self.model_runner.max_total_num_tokens == 131072
            info[4] = self.model_config.context_len - 1
            info[5] = info[4] - 5
            # Use the native numerical implementation only in this explicit
            # comparison recipe. The global deterministic flag also disables
            # FlashInfer radix/HiCache; do not change those lifecycle settings.
            from sglang.srt.batch_invariant_ops import enable_batch_invariant_mode
            # Selector einsum is already per-request with identical shapes;
            # keep its existing bmm and only stabilize model-wide mm/addmm.
            enable_batch_invariant_mode(enable_bmm=False)
            return tuple(info)
        TpModelWorker.get_worker_info = worker_info
