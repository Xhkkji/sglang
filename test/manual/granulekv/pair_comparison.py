"""Actual retained-cache A->B versus B2; production Mix/resident Dense unchanged.

Both routes share input, pool capacity, eager execution, overlap and drain timing.
Full Attention and Sparse have different semantics; no cross-policy token parity
is assumed. Prefix sharing is intentional: both requests use the same body.
"""
import os
import json
import runpy
import time


def measure_pair(engine, control, ids, output_tokens, measure, *, clock=time.perf_counter):
    start = clock()
    first = measure(engine, control, ids, 1, output_tokens)
    # No clear/evict/reset here: B uses everything retained after A's drain.
    second = measure(engine, control, ids, 1, output_tokens)
    elapsed = clock() - start
    return dict(mode='sequential', requests=[first, second],
                service_with_drain_seconds=elapsed,
                output_tokens_per_second=2*output_tokens/elapsed)


def worker(args, root, repo):
    from pathlib import Path
    import sglang as sgl
    helpers = repo/'test/manual/granulekv'
    perf = runpy.run_path(str(helpers/'mix_performance.py'))
    workloads = runpy.run_path(str(helpers/'mix_workloads.py'))
    count = args.tokens[0]
    rows = []
    if count <= 32768:
        source = Path(os.getenv("GKV_INPUTS", root / "experiments/strata_a40_20261128_071856/inputs.jsonl"))
        rows = [json.loads(line) for line in source.read_text().splitlines()]
    ids = workloads['body'](root, rows, count)
    capacity = workloads['capacities'](count,args.output,2) if count>32768 else dict(native_tokens=40048,host_pages=8200,host_gb=perf['HOST_GB'])
    result = dict(shared_gpu_authorized=args.allow_shared_gpu, status='RUNNING', performance_eligible=False, policy=args.policy,
        input_tokens=count, output_tokens=args.output, real_ssd=True,
        input_sha256=workloads['digest'](ids), samples=[],
        method=dict(model='Qwen2.5-7B-Instruct', dtype='float16', tp=1, page_size=16,
            gpu_pool_tokens=capacity['native_tokens'], host_pages=capacity['host_pages'], sparse_gpu_pages_per_layer=2135,
            cuda_graph=False, overlap=args.overlap, seed=42,
            boundary='Engine submission through final outputs and writeback/drain; excludes populate and cold/hot resets',
            sequential='A completes and drains, then B; retain GPU/CPU/SSD caches between A and B',
            batched='two identical requests submitted together; verify actual batch counters',
            cold='clear GPU and CPU before each pair; keep SSD',
            hot='same-mode full-length cold pair warms CPU; clear GPU before hot pair',
            repeats=1, oracle=os.environ.get('GRANULEKV_DENSE_ORACLE')=='1', http=False,
            dense_chunk_pages=int(os.environ.get('GRANULEKV_DENSE_CHUNK_PAGES','1024')),
            limitations='full-attention vs sparse; single-run timings, no QA quality claim'))
    path = args.run/'result.json'
    def save():
        path.write_text(json.dumps(result, indent=2)+'\n')
    engine = None
    try:
        engine = sgl.Engine(model_path=os.getenv('GKV_MODEL_7B',str(root/'models/Qwen2.5-7B-Instruct')), dtype='float16',
            context_length=max(16384,count+args.output+16),
            json_model_override_args=json.dumps({'max_position_embeddings': count+args.output+16} if count+args.output+16>32768 else {}),
            max_total_tokens=capacity['native_tokens'], max_running_requests=2, page_size=16,
            mem_fraction_static=.80, random_seed=42, attention_backend='flashinfer',
            cache_io_backend='granulekv', disable_cuda_graph=True,
            disable_overlap_schedule=not args.overlap, enable_mixed_chunk=False,
            chunked_prefill_size=1024, enable_hierarchical_cache=True,
            hicache_size=capacity['host_gb'], incremental_streaming_output=False, stream_interval=1,
            hicache_mem_layout='layer_first', hicache_io_backend='kernel',
            hicache_host_memory_mode='cache', hicache_write_policy='write_through')
        def control(action):
            report = args.run/'control.json'
            deadline = time.monotonic()+120
            while True:
                try:
                    engine.collective_rpc('dense_benchmark_control' if args.policy=='dense' else 'granulekv_experiment',
                        action=action, report_path=str(report))
                    return json.loads(report.read_text())
                except AssertionError as error:
                    if 'requires an idle engine' not in str(error) or time.monotonic() >= deadline:
                        raise
                    time.sleep(.05)
        assert engine.flush_cache()
        if args.policy != 'dense':
            control('populate')
        engine.generate(input_ids=ids, sampling_params=dict(temperature=0,max_new_tokens=1,ignore_eos=True))
        result['populated'] = control('status')
        assert result['populated']['io']['cpu_write_bytes'] >= count*57344
        control('cold')
        perf['measure'](engine, control, ids, 2, 2)  # untimed kernel warmup
        reference = None
        trials = [(mode,os.environ.get('GRANULEKV_TP1_IO_MODE'),0) for mode in ('sequential','batched')]
        if os.environ.get('GRANULEKV_TP1_PAIR'):
            trials = runpy.run_path(str(helpers/'tp1_pairs.py'))['schedule'](args.run)
            result['method'].update(repeats=3, limitations='B2 paired trials; one sequential pair per primary mode')
        for mode,io_mode,trial in trials:
            for cache in ('cold','hot'):
                before = control(cache)
                if cache=='cold':
                    assert before['gpu_free']==before['gpu_size'] and before['host_free']==before['host_size']
                result['current'] = dict(mode=mode,cache=cache)
                save()
                started_ns = time.monotonic_ns()
                if mode == 'sequential':
                    sample = measure_pair(engine, control, ids, args.output, perf['measure'])
                else:
                    one = perf['measure'](engine, control, ids, 2, args.output)
                    sample = dict(mode=mode,requests=[one],service_with_drain_seconds=one['service_with_drain_seconds'],
                                  output_tokens_per_second=one['output_tokens_per_second'])
                sample.update(cache=cache, initial=before, io_mode=io_mode, trial=trial,
                              started_ns=started_ns, finished_ns=time.monotonic_ns())
                result['samples'].append(sample)
                previous = before
                for index, request in enumerate(sample['requests']):
                    after = request['report']
                    request['io_delta'] = {k:v-previous['io'].get(k,0) for k,v in after['io'].items()}
                    if args.policy != 'dense':
                        perf['validate_sample'](request,previous,batch=1 if mode=='sequential' else 2,
                            output_tokens=args.output,cache=cache if index==0 else 'retained',host_pages=capacity['host_pages'])
                        if args.policy=='dense-streaming' and count>32768:
                            delta=request['stats_delta']
                            assert delta.get('observed_gpu_evictions',0)>0
                            assert after['sparse_reserved_gpu_tokens']==2135*16 < count
                            steps=args.output+int(args.overlap)
                            expected_pages=count//16-1 + sum((count+i)//16 for i in range(steps-1))
                            consumers=1 if mode=='sequential' else 2
                            assert delta['dense_history_pages']==expected_pages*28*consumers
                            assert delta['dense_history_chunk_calls']>0
                    else:
                        request['stats_delta'] = {k:v-previous['stats'].get(k,0) for k,v in after['stats'].items()}
                        io = request['io_delta']
                        assert io['history_h2d_bytes']==io['cpu_read_bytes']==0
                        if index==0:
                            assert io['dense_restores']>0 and io['gpu_read_bytes']>0
                        else:
                            assert io['dense_restores']==io['gpu_read_bytes']==0
                        if mode=='batched':
                            assert request['stats_delta'].get('DECODE_b2',0)>0, 'B2 did not execute together'
                    actual = [o['output_ids'] for o in request['outputs']]
                    if reference is None:
                        reference = actual[0]
                    request['matches_first_sample'] = [tokens==reference for tokens in actual]
                    # Preserve evidence before asserting same-policy cache/batch parity.
                    save()
                    assert all(request['matches_first_sample']), 'same-policy sequential/B2 output mismatch'
                    previous = after
                save()
        result['status']='PASS'
    except BaseException as error:
        result.update(status='FAIL',error=repr(error))
        raise
    finally:
        try:
            if engine is not None:
                engine.shutdown()
            assert (args.run/'dma-closed.json').exists(), 'missing normal DMA close receipt'
            result['performance_eligible']=result['status']=='PASS' and count>=32768 and args.output>=32 and not result['method']['oracle']
        except BaseException as error:
            result.update(status='FAIL',performance_eligible=False,close_error=repr(error))
            raise
        finally:
            save()
