"""Short-gate-only snapshots before storage access and after Attention."""
def install():
    import os
    from pathlib import Path
    import torch
    from sglang.srt.mem_cache.storage.granulekv.sparse_backend import GranuleKVSparseBackend
    from sglang.srt.mem_cache.storage.granulekv.sparse_attention import CompactAttention
    directory = Path(os.environ['GRANULEKV_MIX_NUMERIC']).parent/'first-extend'
    directory.mkdir(exist_ok=True)
    counter = {}
    original = GranuleKVSparseBackend.layer_inputs
    def inputs(self,q,k,v,layer,*args,**kwargs):
        result = original(self,q,k,v,layer,*args,**kwargs)
        plan,query,new_k,new_v = result
        if len(query)>1:
            index=counter.get(layer.layer_id,0)
            counter[layer.layer_id]=index+1
            torch.save(dict(q=query.detach().cpu(),k=new_k.detach().cpu(),v=new_v.detach().cpu(),
                pages=plan.selection.attention),directory/f'input-{layer.layer_id}-{index}.pt')
        return result
    GranuleKVSparseBackend.layer_inputs=inputs
    attention=CompactAttention.run
    counts={}
    def output(self,query,pool,layer,views,**kwargs):
        result=attention(self,query,pool,layer,views,**kwargs)
        if len(query)>len(views):
            index=counts.get(layer,0);counts[layer]=index+1
            result.completion.synchronize()
            torch.save(result.output.detach().cpu(),directory/f'output-{layer}-{index}.pt')
        return result
    CompactAttention.run=output
