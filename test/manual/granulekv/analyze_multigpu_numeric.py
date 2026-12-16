"""Offline analysis of a failed real-model Attention snapshot; no SSD access."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys


def worker(directory):
    import torch
    from flashinfer import single_prefill_with_kv_cache, BatchPrefillWithPagedKVCacheWrapper
    from sglang.srt.layers.attention.dual_chunk_flashattention_backend import DualChunkFlashAttentionBackend
    torch.backends.cuda.matmul.allow_tf32=False
    from multigpu_numeric_reference import logical_reference, high_precision_metrics, native_reference
    reports=[]
    for path in sorted(directory.glob('numeric-rank-*.pt')):
        data=torch.load(path,weights_only=True)
        q,k,v=(data[n].cuda() for n in ('query','k','v'))
        mask=(data['positions'][None,:]<=data['qpositions'][:,None]).cuda()
        scale=data['scale']
        outputs={'actual':data['actual'].cuda(),'saved_reference':data['expected'].cuda()}
        outputs['single_mask']=single_prefill_with_kv_cache(q,k,v,custom_mask=mask,sm_scale=scale,backend='fa2')
        outputs['single_causal']=single_prefill_with_kv_cache(q,k,v,causal=True,sm_scale=scale,backend='fa2')
        pages=(len(k)+15)//16
        pk=torch.zeros(pages*16,*k.shape[1:],dtype=k.dtype,device='cuda');pv=torch.zeros_like(pk)
        pk[:len(k)]=k;pv[:len(v)]=v
        wrapper=BatchPrefillWithPagedKVCacheWrapper(torch.empty(128*1024**2,dtype=torch.uint8,device='cuda'),kv_layout='NHD',backend='fa2')
        wrapper.plan(torch.tensor([0,len(q)],dtype=torch.int32),torch.tensor([0,pages],dtype=torch.int32),
            torch.arange(pages,dtype=torch.int32,device='cuda'),torch.tensor([(len(k)-1)%16+1],dtype=torch.int32),
            q.shape[1],k.shape[1],q.shape[-1],16,causal=True,pos_encoding_mode='NONE',sm_scale=scale,
            q_data_type=q.dtype,kv_data_type=k.dtype,fixed_split_size=256)
        outputs['independent_paged']=wrapper.run(q,(pk.view(pages,16,*k.shape[1:]),pv.view(pages,16,*v.shape[1:])))
        native=object.__new__(DualChunkFlashAttentionBackend);native.original_max_position_embeddings=262144
        outputs['native_dca']=native._dual_chunk_flash_attn_prefill_func(q,q,q,q,q,k,v,None,
            softmax_scale=scale,chunk_size=262144,local_size=8192,scaling_factor=1.,k_length=len(k),sparse_attn_enabled=False)
        kk=k.float().repeat_interleave(q.shape[1]//k.shape[1],dim=1)
        vv=v.float().repeat_interleave(q.shape[1]//v.shape[1],dim=1)
        scores=torch.einsum('qhd,khd->hqk',q.float(),kk)*scale
        scores.masked_fill_(~mask[None],float('-inf'))
        fp32=torch.einsum('hqk,khd->qhd',scores.softmax(-1),vv)
        outputs['logical_same_partition'] = logical_reference(q,k,v,
            data['positions'].cuda(),data['qpositions'].cuda(),scale)
        torch.testing.assert_close(outputs['actual'], outputs['logical_same_partition'],atol=0,rtol=0)
        high_precision = high_precision_metrics(outputs['actual'],q,k,v,
            data['positions'].cuda(),data['qpositions'].cuda(),scale,native_output=outputs['native_dca'])
        metrics={}
        for name,value in outputs.items():
            metrics[name]=dict(max_diff_actual=float((value.float()-outputs['actual'].float()).abs().max()),
                mismatches_actual=int((value!=outputs['actual']).sum()),
                violations_actual_002=int((~torch.isclose(value.float(),outputs['actual'].float(),atol=.002,rtol=.002)).sum()),
                max_diff_fp32=float((value.float()-fp32).abs().max()),
                violations_fp32_002=int((~torch.isclose(value.float(),fp32,atol=.002,rtol=.002)).sum()))
        reports.append(dict(snapshot=path.name,q_shape=list(q.shape),kv_shape=list(k.shape),
            step=data['step'],layer=data['layer'],metrics=metrics,high_precision=high_precision))
    (directory/'numeric-analysis.json').write_text(json.dumps(reports,indent=2)+'\n')
    print(json.dumps(reports,indent=2))


if __name__=='__main__':
    if sys.argv[1]=='--worker':worker(Path(sys.argv[2]))
    else:
        sg=Path(__file__).resolve().parents[3]
        gpu='GPU-c71993c2-1a63-2462-2d0c-33c8bf79108c'
        users=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid','--format=csv,noheader'],text=True)
        if gpu in users:raise RuntimeError('GPU0 busy')
        env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,PYTHONPATH=str(sg/'python'),CXX='/usr/bin/g++-13',
            NVCC_CCBIN='/usr/bin/g++-13',FLASHINFER_WORKSPACE_BASE='/home/xhk/llm-inference/dependencies/flashinfer-multigpu-workspace')
        runpy.run_path(str(sg/'scripts/dependencies/flashinfer-4401/runtime.py'))['configure'](env)
        cuda='/home/xhk/miniconda3/envs/sglang-strata-a40/lib/python3.11/site-packages/nvidia/cu13'
        env.update(CUDA_HOME=cuda,PATH=cuda+'/bin:'+env['PATH'])
        subprocess.run([sys.executable,__file__,'--worker',sys.argv[1]],env=env,check=True)
