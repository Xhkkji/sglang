"""Fixed 256K persisted-prefix recipe; no Prefill and no corpus mutation."""
import json
import os
from pathlib import Path
import runpy
import time


def worker(args, root, repo):
    import sglang as sgl
    from sglang.srt.mem_cache.storage.granulekv.persistent_prefix import registry, sha256_file
    helpers = repo/'test/manual/granulekv'
    perf = runpy.run_path(str(helpers/'mix_performance.py'))
    pair = runpy.run_path(str(helpers/'pair_comparison.py'))['measure_pair']
    corpus = registry()
    assert corpus and corpus['state'] == 'READY'
    directory = Path(corpus['directory'])
    ids = json.loads((directory/'tokens.json').read_text())
    reference4 = json.loads((directory/'restore-reference.json').read_text())
    # Metadata is read-only, including the previous short acceptance reference.
    def fingerprints():
        files = [p for p in directory.iterdir() if p.is_file()]
        files.append(directory.parent/'registry.json')
        return {p.name: sha256_file(p) for p in files}
    frozen = fingerprints()
    result = dict(status='RUNNING', stage=args.stage, real_ssd=True, prefill_executed=False,
        samples=[], shared_gpu_authorized=args.allow_shared_gpu,
        diagnostic_numeric=bool(os.environ.get('GRANULEKV_MIX_NUMERIC')),
        method=dict(model='Qwen2.5-7B-Instruct', dtype='float16', tp=1, page_size=16,
            input_tokens=len(ids), output_tokens=args.output, gpu_pool_tokens=131072,
            sparse_gpu_pages_per_layer=8192, host_pages=65544, context_length=263168,
            cuda_graph=False, overlap=True, seed=42, repeats=1, http=False,
            numerical_ops='SGLang batch_invariant_ops', attention_fixed_split_pages=256,
            boundary='Engine submission through streamed outputs and writeback/drain',
            excluded='model/import/full SSD verification, warmup and cold reset',
            sequential='A drains before B; keep caches between A and B',
            cold='GPU/CPU KV clear before each group; preserve SSD prefix',
            b4='8 outputs per request only; no sustained B4 performance claim'))
    engine = None
    def save():
        (args.run/'result.json').write_text(json.dumps(result, indent=2)+'\n')
    try:
        engine = sgl.Engine(model_path=str(root/'models/Qwen2.5-7B-Instruct'), dtype='float16',
            context_length=263168, json_model_override_args=json.dumps({'max_position_embeddings':263168}),
            max_total_tokens=131072, max_running_requests=4, page_size=16, mem_fraction_static=.90,
            random_seed=42, attention_backend='flashinfer', cache_io_backend='granulekv',
            disable_cuda_graph=True, disable_overlap_schedule=False, enable_mixed_chunk=False,
            chunked_prefill_size=1024, enable_hierarchical_cache=True,
            hicache_size=(65544*16-8)*57344/1e9, hicache_mem_layout='layer_first',
            hicache_io_backend='kernel', hicache_host_memory_mode='cache', hicache_write_policy='write_through',
            incremental_streaming_output=False, stream_interval=1)
        def control(action, persistent=False):
            path = args.run/'control.json'
            deadline = time.monotonic()+120
            while True:
                try:
                    engine.collective_rpc('granulekv_persistent_prefix' if persistent else 'granulekv_experiment',
                        action=action, report_path=str(path))
                    return json.loads(path.read_text())
                except (AssertionError, RuntimeError) as error:
                    if 'requires an idle engine' not in str(error) or time.monotonic()>deadline:
                        raise
                    time.sleep(.05)
        assert engine.flush_cache()
        result['import'] = control('import', True)
        assert result['import']['verified_pages'] == 16384
        assert control('cold')['io']['cpu_write_bytes'] == 0
        perf['measure'](engine, control, ids, 2, 2)  # untimed kernel warmup
        reference = None
        def validate(sample, before, batch, output, cache):
            nonlocal reference
            perf['validate_sample'](sample, before, batch=batch, output_tokens=output,
                cache=cache, host_pages=65544, gpu_pages=8192)
            sample['io_delta'] = {k: v-before['io'].get(k,0) for k,v in sample['report']['io'].items()}
            sample['tail_delta'] = {k: v-before.get('tail_writeback',{}).get(k,0)
                                   for k,v in sample['report'].get('tail_writeback',{}).items()}
            if cache == 'cold':
                io = sample['io_delta']
                assert io['gpu_read_bytes']+io['cpu_read_bytes'] == (len(ids)//16-1)*corpus['page_bytes']
            actual = [o['output_ids'] for o in sample['outputs']]
            assert all(v[:4] == reference4 for v in actual), 'immutable four-token reference differs'
            if reference is None:
                reference = actual[0]
            sample['same_policy_output_equal'] = all(v == reference[:output] for v in actual)
            # Preserve both outputs and verify the immutable corpus even when
            # this numerical gate fails. Never start formal timing after FAIL.
        cases = [('gate-b1',1,32), ('gate-b2',2,32)] if args.output==32 else [('sequential',1,512),('batched',2,512),('b4-short',4,8)]
        for name, batch, output in cases:
            before = control('cold')
            assert before['gpu_free']==before['gpu_size']==131072
            assert before['host_free']==before['host_size']==65544*16
            assert before['catalog']['retained_kv_payload_bytes']==0
            result['current'] = name
            save()
            if name == 'sequential':
                sample = pair(engine,control,ids,output,perf['measure'])
                result['samples'].append(sample)
                previous = before
                for index, request in enumerate(sample['requests']):
                    validate(request,previous,1,output,'cold' if index==0 else 'retained')
                    previous = request['report']
            else:
                request = perf['measure'](engine,control,ids,batch,output)
                sample = dict(mode=name, requests=[request], service_with_drain_seconds=request['service_with_drain_seconds'])
                result['samples'].append(sample)
                validate(request,before,batch,output,'cold')
            save()
        control('cold')
        result['final_verify'] = control('verify')
        assert result['final_verify']['verified_pages'] == 16384
        assert fingerprints() == frozen, 'persisted metadata changed'
        result['metadata_unchanged'] = True
        assert all(r['same_policy_output_equal'] for s in result['samples'] for r in s['requests']), 'same-policy serial/batch output mismatch'
        result['status'] = 'PASS'
    except BaseException as error:
        result.update(status='FAIL', error=repr(error))
        raise
    finally:
        try:
            if engine is not None:
                engine.shutdown()
            assert (args.run/'dma-closed.json').exists(), 'DMA close unconfirmed'
        except BaseException as error:
            result.update(status='FAIL', close_error=repr(error))
            raise
        finally:
            save()
