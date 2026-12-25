"""Real-SSD experiment driver. Uses the production factory, never mock IO.

The populate gate deliberately does not report inference performance. Later
serving gates use the same scheduler control channel and engine instance.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import time

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO.parent
PYTHON = Path(sys.executable)
CONFIG = Path(os.environ.get('SGLANG_GRANULEKV_CONFIG', ROOT / 'granulekv-local.json')).resolve()
IDENTITY = dict(bdf='0000:49:00.0', serial='PHAO235601Q31P9EGN', ssd_offset=4096, ssd_bytes=45097156608)

if os.environ.get("GKV_TP1_CONFIDENCE") and __name__ == "__mp_main__":
    sys.path.insert(0, str(REPO / "test/manual/granulekv"))
    from confidence_observer import install
    install()

if os.environ.get("GKV_TP1_TASK") and __name__ == "__mp_main__":
    sys.path.insert(0, str(REPO / "test/manual/granulekv"))
    from loogle_single import install
    install()

if os.environ.get('GRANULEKV_PERSISTENT_RUN') == '1':
    runpy.run_path(str(REPO/'test/manual/granulekv/persistent_prefix_control.py'))['install']()

if os.environ.get("GRANULEKV_TP1_PAIR") and __name__ == "__mp_main__":
    runpy.run_path(str(REPO/'test/manual/granulekv/tp1_pairs.py'))['install']()

if os.environ.get('GRANULEKV_PAIR_OBSERVE') == '1':
    runpy.run_path(str(REPO/'test/manual/granulekv/pair_residency_observer.py'))['install']()

if os.environ.get('GRANULEKV_BOUNDED_DENSE') == '1':
    runpy.run_path(str(REPO/'test/manual/granulekv/dense_streaming_control.py'))['install']()

if os.environ.get('GRANULEKV_PAIR_DENSE') == '1':
    runpy.run_path(str(REPO/'test/manual/granulekv/dense_benchmark_control.py'))['install']()

if os.environ.get('GRANULEKV_SHARED_ORACLE') == '1':
    runpy.run_path(str(REPO/'test/manual/granulekv/sparse_shared_validation.py'))['install']()

if os.environ.get('GRANULEKV_PRESSURE_GATE') == '1':
    runpy.run_path(str(REPO/'test/manual/granulekv/sparse_pressure_validation.py'))['install']()

if os.environ.get('GRANULEKV_STRATA_SHADOW'):
    runpy.run_path(str(REPO/'test/manual/granulekv/strata_shadow.py'))['install']()

if os.environ.get('GRANULEKV_MIX_TIMELINE'):
    runpy.run_path(str(REPO/'test/manual/granulekv/mix_timeline.py'))['install']()

if os.environ.get('GRANULEKV_MIX_NUMERIC'):
    runpy.run_path(str(REPO/'test/manual/granulekv/mix_numeric_trace.py'))['install']()
    if os.environ.get('GRANULEKV_PREFIX_COMPARISON') == '1':
        runpy.run_path(str(REPO/'test/manual/granulekv/prefix_numeric_probe.py'))['install']()


def worker(args):
    if args.stage.startswith('loogle-'):
        sys.path.insert(0, str(REPO / 'test/manual/granulekv'))
        from loogle_single import run
        return run(args.run)
    if args.stage == 'prefix-comparison':
        return runpy.run_path(str(REPO/'test/manual/granulekv/prefix_comparison.py'))['worker'](args,ROOT,REPO)
    if args.stage in ('prefix-build','prefix-reuse'):
        return runpy.run_path(str(REPO/'test/manual/granulekv/persistent_prefix_run.py'))['worker'](args,ROOT,REPO)
    if args.stage == 'comparison':
        return runpy.run_path(str(REPO/'test/manual/granulekv/pair_comparison.py'))['worker'](args, ROOT, REPO)
    import sglang as sgl

    run = args.run
    confidence = args.stage == 'confidence'
    if confidence:
        sys.path.insert(0, str(REPO / 'test/manual/granulekv'))
        import confidence_experiment as experiment
    result = dict(status='FAIL', stage=args.stage, real_ssd=True, cases=[])
    source = ROOT / 'experiments/strata_a40_20261128_071856/inputs.jsonl'
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    result['performance_eligible'] = False
    longest = max(args.tokens)
    workload = runpy.run_path(str(REPO/'test/manual/granulekv/mix_workloads.py'))
    batched = confidence and args.batch_layout
    if batched:
        import confidence_batch as experiment
        extended = experiment.capacity(args)
    else:
        extended = (workload['capacities'](longest, args.output, max(args.batches))
                if longest > 32768 or max(args.batches) > 2 else None)
    if extended:
        assert extended['ssd_bytes'] <= (14 << 30)
    result['capacity'] = extended
    result['overlap'] = args.overlap
    context = max(16384,longest+args.output+16)
    model_override = ({'max_position_embeddings': context} if context > 32768 else {})
    # Same launch-only position-table extension as the old vLLM runner. No
    # RoPE frequency/scaling or on-disk model config changes.
    result['model_override'] = model_override
    engine = None
    try:
        performance = (runpy.run_path(str(REPO/'test/manual/granulekv/mix_performance.py'))
                       if args.stage == 'performance' else None)
        host_gb = (runpy.run_path(str(REPO/'test/manual/granulekv/mix_performance.py'))['HOST_GB']
                   if args.pressure or confidence else performance['HOST_GB'] if performance else 8)
        if extended:
            host_gb = extended['host_gb']
        engine = sgl.Engine(model_path=str(ROOT/'models/Qwen2.5-7B-Instruct'), dtype='float16',
            context_length=context, json_model_override_args=json.dumps(model_override),
            max_total_tokens=extended['native_tokens'] if extended else 40048,
            max_running_requests=(max(args.batches) if batched else 1) if confidence else max(2, max(args.batches)),
            page_size=16, mem_fraction_static=.80, random_seed=42,
            attention_backend='flashinfer', cache_io_backend='granulekv',
            disable_cuda_graph=True, disable_overlap_schedule=not args.overlap,
            enable_mixed_chunk=False, chunked_prefill_size=1024,
            enable_hierarchical_cache=True, hicache_size=host_gb,
            incremental_streaming_output=False, stream_interval=1,
            hicache_mem_layout='layer_first', hicache_io_backend='kernel',
            hicache_host_memory_mode='cache', hicache_write_policy='write_through')
        for count in args.tokens:
            if batched:
                bodies, prompts, sources = experiment.inputs(ROOT, args)
                ids = bodies[0]
            elif confidence:
                ids = workload['body'](ROOT, [], 131072)[:count]
            elif count == 32768:
                expected_hash = '55654d95f05461d73b71de5f9c1756868f3749c1eb8dfc5005f00cd6680b2d26'
                ids = next(row['input_ids'] for row in rows if row.get('token_sha256') == expected_hash)
                assert len(ids) == count
                assert hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest() == expected_hash
                # Approved region must cover populate plus two private tails.
                bodies = 2 if args.pressure else 1
                assert (bodies*count//16 + 2*((args.output+31)//16))*917504 <= (14 << 30)
            else:
                # Preserve existing short inputs; long inputs must be a real body,
                # never the first reconstructed prompt that happens to be long.
                ids = (workload['body'](ROOT, rows, count) if count > 32768 else
                       next(row['input_ids'][:count] for row in rows if len(row['input_ids']) >= count))
            assert engine.flush_cache()
            def control(action):
                path = run / f'{count}-{action}.json'
                deadline = time.monotonic() + 120
                while True:
                    try:
                        engine.collective_rpc('granulekv_experiment', action=action, report_path=str(path))
                        break
                    except AssertionError as error:
                        # HTTP/Engine output can precede the scheduler's final
                        # batch and HiCache acknowledgements. Let it progress;
                        # never weaken the idle/IO gate inside the scheduler.
                        if 'requires an idle engine' not in str(error) or time.monotonic() >= deadline:
                            raise
                        time.sleep(.05)
                return json.loads(path.read_text())
            control('populate')
            populate_start = time.perf_counter()
            engine.generate(input_ids=ids, sampling_params=dict(temperature=0,max_new_tokens=1,ignore_eos=True))
            populated = control('status')
            populate_s = time.perf_counter() - populate_start
            assert populated['sparse_reserved_gpu_tokens'] == 0
            assert populated['catalog']['pages'] == count//16
            assert populated['io']['cpu_write_bytes'] > 0
            cold = control('cold')
            assert cold['gpu_free'] == cold['gpu_size']
            assert cold['host_free'] == cold['host_size']
            assert cold['catalog']['retained_kv_payload_bytes'] == 0
            verified = control('verify')
            assert verified['verified_pages'] == count//16
            assert verified['io']['cpu_read_bytes'] > cold['io']['cpu_read_bytes']
            assert verified['gpu_free'] == cold['gpu_free']
            assert verified['host_free'] == cold['host_free']
            result['cases'].append(dict(tokens=count,populated=populated,cold=cold,verified=verified,
                input_sha256=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()))
            if confidence:
                result['cases'][-1]['population_seconds'] = populate_s
                if batched:
                    experiment.run_batch(engine, control, args, bodies, prompts, sources, populate_s)
                else:
                    experiment.run(engine, control, ids, run, args.output, populate_s)
            if performance:
                result['cases'][-1]['performance'] = performance['run'](engine, control, ids, run,
                    batches=tuple(args.batches), output_tokens=args.output,
                    **(dict(host_pages=extended['host_pages'],gpu_pages=extended['gpu_pages']) if extended else {}))
            if args.pressure:
                helper = runpy.run_path(str(REPO/'test/manual/granulekv/mix_pressure.py'))
                result['cases'][-1]['pressure'] = helper['run'](
                    engine, control, ids, rows, run, args.output, args.validate)
            elif args.stage == 'restore':
                samples = []
                result['cases'][-1]['restores'] = samples
                for batch in args.batches:
                    control('cold')
                    previous = control('status')['stats']
                    outputs = engine.generate(input_ids=ids if batch == 1 else [ids]*batch,
                        sampling_params=dict(temperature=0,max_new_tokens=args.output,ignore_eos=True))
                    report = control('status')
                    # One kernel invocation per layer/step, independent of B1/B2.
                    delta = lambda name: report['stats'].get(name,0)-previous.get(name,0)
                    steps = args.output + int(args.overlap)
                    assert delta('discarded_lookahead_request_steps') == int(args.overlap)*batch
                    assert delta('attention_batch_calls') == steps*28
                    assert delta('attention_batch_requests') == steps*28*batch
                    assert delta('attention_multi_request_calls') == (steps*28 if batch>1 else 0)
                    values = outputs if isinstance(outputs,list) else [outputs]
                    assert all(v['meta_info']['completion_tokens'] == args.output for v in values)
                    assert all(v['output_ids'] == values[0]['output_ids'] for v in values)
                    assert report['io']['gpu_read_bytes'] > verified['io']['gpu_read_bytes']
                    if args.validate:
                        assert report['stats'].get('oracle_attention_layers',0) > 0
                        assert report['stats'].get('oracle_ssd_pages',0) > 0
                    samples.append(dict(batch=batch,outputs=outputs,report=report))
                references = [s['outputs'] if isinstance(s['outputs'],dict) else s['outputs'][0] for s in samples]
                assert all(r['output_ids'] == references[0]['output_ids'] for r in references)
                if args.hot:
                    before = control('hot')
                    outputs = engine.generate(input_ids=[ids]*max(args.batches),sampling_params=dict(
                        temperature=0,max_new_tokens=args.output,ignore_eos=True))
                    report = control('status')
                    for field in ('mixed_ssd_gpu_pages','mixed_ssd_cpu_pages'):
                        assert report['stats'].get(field,0) == before['stats'].get(field,0), 'hot history reread SSD'
                    assert report['stats']['mixed_h2d_pages'] > before['stats']['mixed_h2d_pages']
                    assert [v['output_ids'] for v in outputs] == [v['output_ids'] for v in samples[-1]['outputs']]
                    samples.append(dict(batch=max(args.batches),cache='hot',outputs=outputs,report=report))
                result['cases'][-1]['restores'] = samples
                if args.validate:
                    # Different Q spans/content over the same immutable prefix:
                    # one suffix ends before the page boundary, the other starts
                    # a new page. Compare each against its independent B1 run.
                    prompts = [ids[:-1], ids + [ids[-1]]]
                    independent = []
                    for prompt in prompts:
                        control('cold')
                        single = engine.generate(input_ids=prompt, sampling_params=dict(
                            temperature=0,max_new_tokens=args.output,ignore_eos=True))
                        independent.append(single['output_ids'])
                        control('status')
                    control('cold')
                    before = control('status')['stats']
                    outputs = engine.generate(input_ids=prompts,sampling_params=dict(
                        temperature=0,max_new_tokens=args.output,ignore_eos=True))
                    report = control('status')
                    assert [o['output_ids'] for o in outputs] == independent
                    assert report['stats']['attention_multi_request_calls']-before.get('attention_multi_request_calls',0) == (args.output+int(args.overlap))*28
                    result['cases'][-1]['ragged'] = dict(
                        input_tokens=list(map(len,prompts)),outputs=outputs,reference_ids=independent,report=report)
                    # Same length and identical prefix, ONLY the final input
                    # token differs after the populated SSD prefix. No generated
                    # page can share a full prefix. Do not alter catalog matching.
                    prompts = [ids+[ids[-1]], ids+[(ids[-1]+1)%151000]]
                    independent = []
                    for prompt in prompts:
                        control('cold')
                        single = engine.generate(input_ids=prompt,sampling_params=dict(
                            temperature=0,max_new_tokens=args.output,ignore_eos=True))
                        independent.append(single['output_ids'])
                        control('status')
                    control('cold')
                    before = control('status')['tail_writeback']
                    outputs = engine.generate(input_ids=prompts,sampling_params=dict(
                        temperature=0,max_new_tokens=args.output,ignore_eos=True))
                    report = control('status')
                    assert [o['output_ids'] for o in outputs] == independent
                    assert report['tail_writeback'].get('deduplicated_pages',0) == before.get('deduplicated_pages',0)
                    result['cases'][-1]['different_last_token'] = dict(
                        last_tokens=[p[-1] for p in prompts],outputs=outputs,
                        reference_ids=independent,before=before,report=report)
                if args.lifecycle:
                    second_ids = next(r['input_ids'] for r in rows if r.get('token_sha256') ==
                        '17fd9c227d0ea87a5c5723baa82560675f6f268eeb026596eef770dcd8bfe708')
                    result['cases'][-1]['lifecycle'] = runpy.run_path(
                        str(REPO/'test/manual/granulekv/mix_lifecycle.py'))['run'](engine,control,ids,run,second_ids)
        result['status'] = 'PASS'
    finally:
        try:
            if engine is not None:
                engine.shutdown()
            if args.pressure and result['status'] == 'PASS':
                assert (run/'dma-closed.json').exists(), 'missing normal DMA close receipt'
            if (args.stage == 'performance' or (confidence and not args.validate)) and result['status'] == 'PASS':
                assert (run/'dma-closed.json').exists(), 'missing normal DMA close receipt'
                result['performance_eligible'] = True
        except BaseException as error:
            result.update(status='FAIL', performance_eligible=False, close_error=repr(error))
            raise
        finally:
            (run/'result.json').write_text(json.dumps(result,indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--io-mode', choices=['16','32','64','auto','paired'],
                        help='Mix sparse reads only, in KiB. Auto allows up to 128.')
    parser.add_argument('--gpu', default='GPU-c71993c2-1a63-2462-2d0c-33c8bf79108c')
    parser.add_argument('--stage', choices=['confidence','populate','restore','performance','comparison','prefix-build','prefix-reuse','prefix-comparison','loogle-prepare','loogle-probe','loogle-build','loogle-check','loogle-serve'], default='populate')
    parser.add_argument('--batch-layout', choices=['shared','distinct','alternate','serial','serial-distinct'],
                        help='TP1 confidence only, with distinct 16-token query tails')
    parser.add_argument('--trials', nargs='+', help='confidence only, e.g. 1024-full 1024-solid 1024-confidence25')
    parser.add_argument('--tokens', type=int, nargs='+', default=[1024,8192])
    parser.add_argument('--output',type=int,default=18)
    parser.add_argument('--batches', type=int, nargs='+', default=[1,2], choices=[1,2,4])
    parser.add_argument('--validate',action='store_true')
    parser.add_argument('--hot',action='store_true')
    parser.add_argument('--overlap', action='store_true', help='exercise native overlap scheduler; Graph remains disabled')
    parser.add_argument('--lifecycle', action='store_true', help='B4 ragged outputs and shared-owner cancellation gate')
    parser.add_argument('--pressure',action='store_true',help='diagnostic B1/965 and distinct-document B2/1930 pressure gate')
    parser.add_argument('--strata-shadow',action='store_true',help='record read-only Strata queue proposals; keep actual Mix order')
    parser.add_argument('--policy', choices=['mix','dense','dense-streaming'], default='mix', help='comparison stage only; existing production policies')
    parser.add_argument('--allow-shared-gpu', action='store_true', help='explicitly authorized shared-GPU run; timings labelled shared')
    parser.add_argument('--prefix-input-dir',type=Path,default=ROOT/'experiments/prefix256k_input_20261208',help='256K build source tokens.json and source.json')
    parser.add_argument('--data',type=Path, help='TP1 LooGLE dataset directory')
    parser.add_argument('--traffic',choices=['formal','calibrate','gc','fixed','terminal'],default='formal')
    parser.add_argument('--rate',type=float,help='fixed high arrival rate for GC and IO comparisons')
    parser.add_argument('--freeze-gc',action='store_true')
    parser.add_argument('--early-delivery',action='store_true',help='TP1 HTTP only: retire a final Decode before cold Extend')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if os.getenv("GKV_TP1_BOUNDED")=="1" and (args.stage!="prefix-reuse" or args.batches!=[1]):
        parser.error("bounded TP1 only accepts prefix-reuse B1")
    if (os.environ.get('GRANULEKV_BOUNDED_DENSE')=='1' and args.policy!='dense-streaming'
            and not (args.worker and args.stage=='confidence' and args.batch_layout
                     and args.trials and all(x.endswith('-dense') for x in args.trials))):
        parser.error('bounded Dense environment requires explicit dense-streaming policy')
    if os.environ.get('GRANULEKV_DENSE_ORACLE')=='1' and (args.policy!='dense-streaming' or args.tokens!=[1024]):
        parser.error('FP32 Dense oracle requires dense-streaming 1024-token gate')
    if not 0 < int(os.environ.get('GRANULEKV_DENSE_CHUNK_PAGES','1024')) <= 1024:
        parser.error('Dense chunk pages must be in [1,1024]')
    if args.io_mode == 'paired' and not (args.stage=='comparison' and args.policy=='mix'
            and args.tokens==[131072] and args.output==32 and args.overlap):
        parser.error('paired requires 128K/32 Mix comparison with overlap')
    if args.io_mode and args.policy == 'dense':
        parser.error('resident Dense does not use sparse IO')
    if args.policy != 'mix' and args.stage != 'comparison':
        parser.error('dense requires comparison stage')
    if args.stage == 'comparison':
        if args.tokens not in ([1024], [32768], [131072]) or args.output not in (18,32,64,512) or args.batches != [1,2] or args.validate or args.hot or args.pressure or args.lifecycle or args.strata_shadow:
            parser.error('comparison requires tokens1024/32768/131072, output18/32/64/512 and batches1,2 without diagnostic flags')
        if any(os.environ.get(k) for k in ('GRANULEKV_SHARED_ORACLE','GRANULEKV_MIX_TIMELINE','GRANULEKV_MIX_NUMERIC','GRANULEKV_PRESSURE_GATE','GRANULEKV_STRATA_SHADOW')):
            parser.error('comparison cannot include diagnostic hooks')
    if args.stage == 'prefix-comparison':
        if (args.policy != 'mix' or args.tokens != [262144] or args.output not in (32,512)
                or args.batches != [1,2] or not args.overlap
                or args.validate or args.hot or args.pressure or args.lifecycle or args.strata_shadow):
            parser.error('prefix-comparison requires mix/tokens262144/output32 or512/batches1,2/overlap, no diagnostics')
        if any(os.environ.get(k) for k in ('GRANULEKV_SHARED_ORACLE','GRANULEKV_MIX_TIMELINE','GRANULEKV_BOUNDED_DENSE','SGLANG_GRANULEKV_PREFIX_BUILD')):
            parser.error('prefix comparison requires uninstrumented read-only corpus reuse')
        if args.output != 32 and os.environ.get('GRANULEKV_MIX_NUMERIC'):
            parser.error('numeric trace is allowed only for the short correctness gate')
    prefix_batches = ([1], [1,2]) if args.stage == 'prefix-reuse' else ([1],)
    if args.stage in ('prefix-build','prefix-reuse') and (args.policy!='mix' or args.tokens!=[262144] or args.output!=4 or args.batches not in prefix_batches or args.validate or args.pressure or args.lifecycle or args.strata_shadow or not args.overlap):
        parser.error('persistent corpus requires mix/tokens262144/output4/overlap; batches1 for build, batches1 or 1 2 for reuse; no diagnostic policies')
    if args.pressure and (args.stage != 'restore' or args.tokens != [32768] or not args.hot
                         or args.output not in (18,512) or args.validate != (args.output == 18)):
        parser.error('pressure requires restore, tokens32768, hot, and either output18+validate or output512 without validate')
    if os.environ.get('GRANULEKV_PRESSURE_GATE') == '1' and not args.pressure:
        parser.error('pressure environment requires explicit --pressure')
    if args.strata_shadow and args.stage != 'restore':
        parser.error('Strata shadow is diagnostic and requires restore stage')
    if os.environ.get('GRANULEKV_STRATA_SHADOW') and not args.strata_shadow:
        parser.error('Strata shadow environment requires explicit --strata-shadow')
    # 64K's frozen body fails cross-batch greedy equality; 128K passed the
    # short gate. Full-output equality remains mandatory during timing too.
    if args.stage == 'performance' and (args.tokens not in ([32768], [131072]) or args.output != 512
                                       or args.validate or args.hot):
        parser.error('performance requires tokens32768 or131072/output512 without --validate/--hot; 64K acceptance is pending')
    if args.stage == 'confidence':
        sys.path.insert(0, str(REPO / 'test/manual/granulekv'))
        from confidence_experiment import preflight
        preflight(args, parser)
    elif args.batch_layout or args.trials or os.environ.get('GKV_TP1_CONFIDENCE'):
        parser.error('confidence hooks require the dedicated stage')
    if args.stage not in ('confidence','prefix-build','prefix-reuse') and (args.batches != sorted(set(args.batches)) or args.batches[:1] != [1] or 2 not in args.batches):
        parser.error('batches must be 1 2 or 1 2 4, in ascending order')
    if args.pressure and args.batches != [1,2]:
        parser.error('pressure gate requires B1/B2')
    if args.lifecycle and (args.stage != 'restore' or args.batches != [1,2,4] or args.tokens != [32768]):
        parser.error('lifecycle requires restore, tokens32768 and batches 1 2 4')
    if args.stage == 'performance' and os.environ.get('GRANULEKV_SHARED_ORACLE') == '1':
        parser.error('performance must not enable GRANULEKV_SHARED_ORACLE')
    if args.stage == 'performance' and any(os.environ.get(key) for key in
            ('GRANULEKV_MIX_TIMELINE', 'GRANULEKV_MIX_NUMERIC')):
        parser.error('performance must not enable diagnostic events/logit copies')
    args.run = args.run.resolve()
    if args.worker:
        if os.environ.get('SGLANG_GRANULEKV_CONFIG') != str(CONFIG):
            raise RuntimeError('worker requires the reviewed real-SSD configuration')
        return worker(args)
    loogle = args.stage.startswith("loogle-")
    if args.stage != "loogle-serve" and (args.early_delivery or args.freeze_gc or args.traffic!="formal" or args.rate is not None):
        parser.error("traffic options require loogle-serve")
    if loogle:
        if any(os.environ.get(k) for k in ("GRANULEKV_SHARED_ORACLE","GRANULEKV_MIX_TIMELINE",
                "GRANULEKV_MIX_NUMERIC","GRANULEKV_PRESSURE_GATE","GRANULEKV_STRATA_SHADOW",
                "GRANULEKV_PAIR_OBSERVE","GRANULEKV_PERSISTENT_RUN","GKV_TP1_TASK",
                "GKV_TP1_BANK_BUILD","GRANULEKV_TP1_PAIR","GKV_TRACE")):
            parser.error("LooGLE requires an isolated experiment environment")
        if args.tokens != [1024,8192] or args.output != 18:
            parser.error("LooGLE fixes inputs and output lengths in the trace")
        if not args.data or args.policy != "mix" or any((args.validate, args.pressure, args.lifecycle,
                args.hot, args.strata_shadow, args.allow_shared_gpu)) or args.batches != [1,2]:
            parser.error("LooGLE requires --data and the dedicated TP1 Mix configuration")
        if args.stage != "loogle-prepare" and not args.overlap:
            parser.error("TP1 LooGLE requires --overlap")
        if args.traffic in ("gc", "fixed") and not (args.rate and 0 < args.rate < float("inf")):
            parser.error("fixed replay needs a calibrated --rate")
        sys.path.insert(0,str(REPO/'test/manual/granulekv'))
        from loogle_single import prepare
        if args.stage == "loogle-prepare":
            return prepare(args.data.resolve())
    if args.stage in ('prefix-build','prefix-reuse','prefix-comparison'):
        registry_path=REPO/'python/sglang/srt/mem_cache/storage/granulekv/local-prefixes/registry.json'
        existing=json.loads(registry_path.read_text()) if registry_path.exists() else None
        if args.stage=='prefix-build' and existing and existing.get('state')=='READY':
            parser.error('persistent prefix already READY; use prefix-reuse, never implicitly overwrite')
        if args.stage in ('prefix-reuse','prefix-comparison') and (not existing or existing.get('state')!='READY'):
            parser.error('prefix-reuse requires a READY corpus; no MPS or IO started')
    if not __debug__ or os.environ.get('SGLANG_GRANULEKV_TP_DEPLOYMENT'):
        parser.error('TP1 requires enabled safety checks and no TP deployment')
    runpy.run_path(str(REPO/'scripts/cache_deployment.py'))['check_checkout'](
        confidence=args.stage == 'confidence'
    )
    assert json.loads(CONFIG.read_text()) == IDENTITY
    assert args.gpu.startswith('GPU-') and ',' not in args.gpu
    clients = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                                       '--format=csv,noheader'],text=True)
    if args.gpu in clients:
        assert args.allow_shared_gpu, 'selected GPU is occupied; do not stop its clients'
        free_mib = int(subprocess.check_output(['nvidia-smi','-i',args.gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
        assert free_mib >= 32768, 'shared run needs 32GiB free headroom'
    gpu_clients_before = clients
    assert Path('/sys/module/libnvm/refcnt').read_text().strip() == '0'
    if loogle:
        from loogle_single import preflight
        preflight(args.data.resolve(),args.stage)
    before = subprocess.check_output(['sudo' ,'-n','/usr/local/sbin/granulekv-bam-g202','status'],text=True)
    status = json.loads(before)
    assert status['allowed_bdf'] == IDENTITY['bdf']
    assert status['receipt']['identity']['serial'] == IDENTITY['serial']
    assert status['drivers'][IDENTITY['bdf']] == 'libnvm helper'
    assert all(v == 'nvme' for k,v in status['drivers'].items() if k != IDENTITY['bdf'])
    args.run.mkdir(parents=True,exist_ok=False)
    revisions = {}
    for name, repo in (('sglang', REPO), ('GranuleKV', ROOT/'GranuleKV')):
        revisions[name] = {field: subprocess.check_output(['git', *command],cwd=repo,text=True).strip()
                           for field,command in (
                               ('head',['rev-parse','HEAD']),
                               ('branch',['branch','--show-current']),
                               ('status',['status','--short']))}
    (args.run/'revisions.json').write_text(json.dumps(revisions,indent=2)+'\n')
    (args.run/'driver-before.json').write_text(before)
    (args.run/'sglang.patch').write_bytes(subprocess.check_output(['git','diff','--binary'],cwd=REPO))
    # Include new adapter files too: git diff alone omits untracked code.
    snapshot = args.run/'source-snapshot'
    manifest = {}
    sources = [Path(__file__).resolve(),
               *sorted((REPO/'python/sglang/srt/mem_cache/storage/granulekv').glob('*.py')),
               *sorted((REPO/'test/manual/granulekv').glob('*.py'))]
    for source in sources:
        relative = source.relative_to(REPO)
        target = snapshot/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        data = source.read_bytes()
        target.write_bytes(data)
        manifest[str(relative)] = hashlib.sha256(data).hexdigest()
    (snapshot/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if args.pressure:
        # Include uncommitted/new helpers as well as the tracked patch, so the
        # exact workload and observer remain reviewable after later edits.
        sources = args.run/'pressure-sources'
        sources.mkdir()
        manifest = {}
        for relative in ('scripts/bench_granulekv_mix.py',
                         'test/manual/granulekv/mix_pressure.py',
                         'test/manual/granulekv/sparse_pressure_validation.py',
                         'test/manual/granulekv/mix_performance.py'):
            data = (REPO/relative).read_bytes()
            (sources/Path(relative).name).write_bytes(data)
            manifest[relative] = hashlib.sha256(data).hexdigest()
        (sources/'sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')
    if args.strata_shadow:
        sources = args.run/'strata-sources'
        sources.mkdir()
        manifest = {}
        for relative in ('test/manual/granulekv/strata_shadow.py',
                         'python/sglang/srt/mem_cache/storage/granulekv/strata_adapter.py',
                         'python/sglang/srt/mem_cache/storage/granulekv/strata_policy.py',
                         'python/sglang/srt/mem_cache/storage/granulekv/sparse_prefix.py',
                         'python/sglang/srt/mem_cache/storage/granulekv/sparse_engine.py',
                         'scripts/bench_granulekv_mix.py'):
            data = (REPO/relative).read_bytes()
            (sources/Path(relative).name).write_bytes(data)
            manifest[relative] = hashlib.sha256(data).hexdigest()
        (sources/'sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')
    mps = Path(tempfile.mkdtemp(prefix='xhk-mix-reproduction-'))
    env = dict(os.environ, SGLANG_GRANULEKV_CONFIG=str(CONFIG), SGLANG_GRANULEKV_POLICY='mix' if args.policy=='dense-streaming' else args.policy,
        CUDA_VISIBLE_DEVICES=args.gpu, VLLM_GRANULEKV_SERVICE_LIFETIME='io_active',
        CUDA_MPS_PIPE_DIRECTORY=str(mps/'pipe'),CUDA_MPS_LOG_DIRECTORY=str(mps/'log'),
        SGLANG_GRANULEKV_CLOSED_RECEIPT=str(args.run/'dma-closed.json'),
        TORCH_EXTENSIONS_DIR=str(Path.home()/'.cache/torch_extensions/sglang-granulekv-a40'),
        SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND='python', SGLANG_BUILD_RUST_EXTS='none',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    for key in ('GKV_TP1_BANK_BUILD','GKV_TP1_TASK','GKV_TP1_DATA','SGLANG_GRANULEKV_PREFIX_BUILD'):
        env.pop(key,None)
    if loogle:
        import uuid
        env.update(GKV_TP1_TASK=args.stage, GKV_TP1_DATA=str(args.data.resolve()),
                   GKV_TP1_RUN=str(args.run), GKV_TP1_TRAFFIC=args.traffic,
                   GKV_TP1_DELIVERY=str(int(args.early_delivery)),
                   GKV_TP1_RATE=str(args.rate or 0), GKV_TP1_FREEZE=str(int(args.freeze_gc)))
        if args.stage == 'loogle-build':
            env['GKV_TP1_BANK_BUILD'] = uuid.uuid4().hex
    if args.stage == 'confidence':
        env['GKV_TP1_CONFIDENCE'] = str(args.run)
        (args.run/'trials.json').write_text(json.dumps(dict(
            tokens=args.tokens[0], output=args.output, trials=args.trials,
            layout=args.batch_layout, batch=max(args.batches))))
        if args.batch_layout and args.trials[0].endswith('-dense'):
            env['GRANULEKV_BOUNDED_DENSE'] = '1'
    env.pop('GRANULEKV_TP1_IO_MODE', None)
    env.pop('GRANULEKV_TP1_PAIR',None)
    if args.io_mode == 'paired':
        env['GRANULEKV_TP1_PAIR']=str(args.run)
    elif args.io_mode:
        env['GRANULEKV_TP1_IO_MODE'] = args.io_mode
    env['PYTHONPATH'] = str(REPO/'python')+':'+str(ROOT/'GranuleKV/gids_module')
    if args.stage in ('prefix-build','prefix-reuse','prefix-comparison'):
        env['GRANULEKV_PERSISTENT_RUN']='1'
    if args.stage == 'prefix-comparison':
        env['GRANULEKV_PREFIX_COMPARISON']='1'
    if args.stage in ('comparison','prefix-comparison') and args.policy != 'dense':
        env['GRANULEKV_PAIR_OBSERVE'] = '1'
    if args.policy == 'dense-streaming':
        env['GRANULEKV_BOUNDED_DENSE'] = '1'
    if args.stage == 'comparison' and args.policy == 'dense':
        env['GRANULEKV_PAIR_DENSE'] = '1'
    if args.validate:
        env['GRANULEKV_SHARED_ORACLE'] = '1'
    if args.pressure:
        env['GRANULEKV_PRESSURE_GATE'] = '1'
    if args.strata_shadow:
        env['GRANULEKV_STRATA_SHADOW'] = str(args.run/'strata-shadow.jsonl')
    env.update(SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY='1',
               SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE='1',SGLANG_CHECK_KV_PAGE_INVARIANTS='1')
    dependency = runpy.run_path(str(REPO/'scripts/dependencies/flashinfer-4401/runtime.py'))['configure'](env)
    toolkit = PYTHON.parent.parent/'lib/python3.11/site-packages/nvidia/cu13'
    env.update(CUDA_HOME=str(toolkit),CC='/usr/bin/gcc-13',CXX='/usr/bin/g++-13',NVCC_CCBIN='/usr/bin/g++-13',
               PATH=str(PYTHON.parent)+':'+str(toolkit/'bin')+':'+env['PATH'])
    (args.run/'deployment.json').write_text(json.dumps(dict(gpu=args.gpu,storage=IDENTITY,dependency=dependency,io_mode=args.io_mode,
        mps=str(mps),python=str(PYTHON),shared_gpu_authorized=args.allow_shared_gpu,gpu_clients_before=gpu_clients_before),indent=2)+'\n')
    helper = ROOT/'GranuleKV/.agents/skills/granulekv-bam-bringup/scripts/mps_control.py'
    common = ['--pipe',env['CUDA_MPS_PIPE_DIRECTORY'],'--log',env['CUDA_MPS_LOG_DIRECTORY'],'--gpu-uuid',args.gpu]
    subprocess.run([str(PYTHON),str(helper),'start',*common,*(['--allow-shared-gpu'] if args.allow_shared_gpu else [])],env=env,check=True)
    try:
        with (args.run/'console.log').open('x') as log:
            completed = subprocess.run([str(PYTHON),str(Path(__file__).resolve()),'--worker',
                '--run',str(args.run),'--stage',args.stage,'--policy',args.policy,'--tokens',*map(str,args.tokens),
                '--output',str(args.output),'--prefix-input-dir',str(args.prefix_input_dir),*(['--allow-shared-gpu'] if args.allow_shared_gpu else []),*(['--validate'] if args.validate else []),
                '--batches', *map(str,args.batches),
                *(['--batch-layout',args.batch_layout] if args.batch_layout else []),
                *(['--io-mode',args.io_mode,'--trials',*args.trials] if args.stage == 'confidence' else []),
                *(['--pressure'] if args.pressure else []),
                *(['--strata-shadow'] if args.strata_shadow else []),
                *(['--hot'] if args.hot else []), *(['--overlap'] if args.overlap else []),
                *(['--lifecycle'] if args.lifecycle else [])],
                cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT)
        (args.run/'exit.json').write_text(json.dumps(dict(exit_code=completed.returncode))+'\n')
    finally:
        receipt = args.run/'dma-closed.json'
        if receipt.is_file() and json.loads(receipt.read_text()).get('dma_closed') is True:
            subprocess.run([str(PYTHON),str(helper),'stop',*common],env=env,check=True)
        else:
            raise RuntimeError('DMA close unconfirmed: retain owned MPS and stop hardware work')
    after = subprocess.check_output(['sudo','-n','/usr/local/sbin/granulekv-bam-g202','status'],text=True)
    (args.run/'driver-after.json').write_text(after)
    assert json.loads(after) == status
    assert Path('/sys/module/libnvm/refcnt').read_text().strip() == '0'
    if loogle and completed.returncode == 0:
        from loogle_single import finish
        finish(args.run,env)
    raise SystemExit(completed.returncode)


if __name__ == '__main__':
    main()
