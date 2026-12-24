"""Build once, then restore across independent Engine/daemon lifetimes."""
import json
import os
from pathlib import Path
import time


def worker(args,root,repo):
    import sglang as sgl
    from sglang.srt.mem_cache.storage.granulekv.persistent_prefix import registry,prepare_build
    build=args.stage=='prefix-build'
    record=registry()
    if build and record is None:
        record=prepare_build(args.prefix_input_dir/'tokens.json',args.prefix_input_dir/'source.json',root/'models/Qwen2.5-7B-Instruct')
    if record is None: raise RuntimeError('build the corpus before importing')
    directory=Path(record['directory'])
    ids=json.loads((directory/'tokens.json').read_text())
    if build:
        if record['state']!='BUILDING': raise RuntimeError('corpus is already built; use prefix-reuse')
        os.environ['SGLANG_GRANULEKV_PREFIX_BUILD']=record['build_token']
    elif record['state']!='READY': raise RuntimeError('corpus not ready')
    result=dict(status='RUNNING',stage=args.stage,tokens=len(ids),prefill_executed=build,
                ssd_start=record['start'],ssd_end=record['end'],cases=[])
    bounded=os.getenv("GKV_TP1_BOUNDED")=="1"
    if bounded:
        import bounded_single
    engine=None
    try:
        engine=sgl.Engine(model_path=str(root/'models/Qwen2.5-7B-Instruct'),dtype='float16',
            context_length=263168,json_model_override_args=json.dumps({'max_position_embeddings':263168}),
            max_total_tokens=bounded_single.GPU if bounded else 263200,max_running_requests=1 if bounded else 2,page_size=16,mem_fraction_static=.90,
            random_seed=42,attention_backend='flashinfer',cache_io_backend='granulekv',
            disable_cuda_graph=True,disable_overlap_schedule=False,enable_mixed_chunk=False,
            chunked_prefill_size=1024,enable_hierarchical_cache=True,
            hicache_size=bounded_single.HOST if bounded else (65544*16-8)*57344/1e9,hicache_mem_layout='layer_first',
            hicache_io_backend='kernel',hicache_host_memory_mode='cache',hicache_write_policy='write_through')
        def control(action,persistent=False):
            path=args.run/(action+'.json');deadline=time.monotonic()+120
            while True:
                try:
                    engine.collective_rpc('granulekv_persistent_prefix' if persistent else 'granulekv_experiment',
                                          action=action,report_path=str(path));break
                except AssertionError as error:
                    if 'requires an idle engine' not in str(error): raise
                    if time.monotonic()>deadline: raise
                    time.sleep(.05)
            return json.loads(path.read_text())
        assert engine.flush_cache()
        if build:
            control('populate')
            result['prefill_output']=engine.generate(input_ids=ids,sampling_params=dict(temperature=0,max_new_tokens=1,ignore_eos=True))
            control('status')
            result['export']=control('export',True)
        else:
            result['import']=control('import',True)
        # This boundary drops all payload residency but preserves SSD catalog.
        before=control('cold')
        assert before['gpu_free']==before['gpu_size'] and before['host_free']==before['host_size']
        assert before['catalog']['retained_kv_payload_bytes']==0
        result['cold']=before
        if bounded:
            return bounded_single.run(engine,control,ids,result)
        for batch in args.batches:
            before=control('cold')
            started=time.perf_counter()
            output=engine.generate(input_ids=ids if batch==1 else [ids]*2,
                sampling_params=dict(temperature=0,max_new_tokens=4,ignore_eos=True))
            after=control('status')
            elapsed=time.perf_counter()-started
            io_delta={k:after['io'].get(k,0)-before['io'].get(k,0)
                      for k in ('gpu_read_bytes','cpu_read_bytes','cpu_write_bytes','history_h2d_bytes')}
            # The final page is recomputed by Extend, once per request. All
            # complete history pages are shared and read only once, even B2.
            history_bytes=(len(ids)//16-1)*record['page_bytes']
            assert io_delta['gpu_read_bytes']+io_delta['cpu_read_bytes']==history_bytes
            outputs=[output] if batch==1 else output
            assert all(len(v['output_ids'])==4 for v in outputs)
            assert after['sparse_reserved_gpu_tokens']==2135*16
            assert after['io']['gpu_read_bytes']>before['io']['gpu_read_bytes']
            assert after['io']['cpu_read_bytes']>before['io']['cpu_read_bytes']
            assert after['stats']['restore_extend_tokens']-before['stats'].get('restore_extend_tokens',0)==16*batch
            reference=result['cases'][0]['outputs'][0]['output_ids'] if result['cases'] else outputs[0]['output_ids']
            assert all(v['output_ids']==reference for v in outputs)
            result['cases'].append(dict(batch=batch,outputs=outputs,before=before,after=after,
                                      io_delta=io_delta,elapsed_seconds=elapsed))
            (args.run/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        reference_path=directory/'restore-reference.json'
        outputs=result['cases'][0]['outputs'][0]['output_ids']
        if build:
            reference_path.write_text(json.dumps(outputs)+'\n')
        else:
            assert outputs==json.loads(reference_path.read_text()),'cross-process restored output mismatch'
            assert result['cold']['io']['cpu_write_bytes']==0,'import performed unexpected writes'
        result['status']='PASS'
    except BaseException as error:
        result.update(status='FAIL',error=repr(error));raise
    finally:
        try:
            if engine is not None: engine.shutdown()
            assert (args.run/'dma-closed.json').exists(),'DMA close unconfirmed'
        except BaseException as error:
            result.update(status='FAIL',close_error=repr(error));raise
        finally:
            (args.run/'result.json').write_text(json.dumps(result,indent=2)+'\n')
