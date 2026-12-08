"""Idle-only corpus build/import RPC, used by the explicit experiment runner."""
def install():
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.storage.granulekv.persistent_prefix import export_catalog,import_catalog
    import json
    from pathlib import Path
    def control(self,action,report_path):
        sparse=getattr(self.tree_cache,'granulekv_sparse',None)
        if sparse is None or sparse.sessions or not self.is_fully_idle():
            raise RuntimeError('persistent prefix requires an idle engine')
        sparse.runtime.drain()
        if action=='export': result=export_catalog(sparse.prefix_catalog)
        elif action=='import': result=import_catalog(sparse.prefix_catalog,self.server_args.model_path)
        else: raise ValueError(action)
        Path(report_path).write_text(json.dumps(result,indent=2)+'\n')
    Scheduler.granulekv_persistent_prefix=control
