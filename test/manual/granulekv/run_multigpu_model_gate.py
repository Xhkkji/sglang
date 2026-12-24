"""Bounded BF16 14B TP2 populate/cold/SSD restore gate on GPU2/GPU3."""
import json
import os
from pathlib import Path
import runpy
import sys
import time

SG=Path(__file__).resolve().parents[3]

SEMANTIC = os.environ.get("GKV_SEMANTIC") == "pressure"
PERFORMANCE = os.environ.get('GRANULEKV_TP_PERFORMANCE') == '1'
OVERLAP = os.environ.get('GRANULEKV_TP_GATE_OVERLAP') == '1'
PRP_MATRIX = os.environ.get("GRANULEKV_TP_PRP_MATRIX") == "1"
COLD_REPEATS = int(os.environ.get("GRANULEKV_TP_COLD_REPEATS", "0"))
if COLD_REPEATS and (not PERFORMANCE or PRP_MATRIX or COLD_REPEATS not in (1, 2)):
    raise ValueError("short cold gate requires performance, 1 or 2 runs, no matrix")
if PRP_MATRIX and not PERFORMANCE:
    raise ValueError("PRP matrix requires the performance harness")
PROBE = os.environ.get('GRANULEKV_TP_PREFIX_PROBE') == '1'
TRACE = os.environ.get('GRANULEKV_TP_IO_TRACE') == '1'
if TRACE:
    if os.environ.setdefault("GRANULEKV_TP_IO_MODE", "16") != "16":
        raise ValueError("legacy descriptor capture requires unmerged 16 KiB IO")
    if PERFORMANCE or PROBE or os.environ.get('GRANULEKV_TP_GATE_DIAGNOSTICS') == '1':
        raise ValueError('trace is a separate non-timing experiment')
    import io_trace
    if __name__ == '__mp_main__':
        io_trace.install()
if PROBE:
    if PERFORMANCE or OVERLAP or os.environ.get('GRANULEKV_TP_GATE_DIAGNOSTICS') == '1':
        raise ValueError('native DCA probe needs a separate synchronous run')
    os.environ['GRANULEKV_TP_GATE_TOKENS'] = '35840'
    if __name__ == '__mp_main__':
        from multigpu_prefix_probe import install
        install()
STAGGER = os.environ.get("GRANULEKV_TP_STAGGER") == "1"
if STAGGER:
    if (not OVERLAP or os.environ.get("GRANULEKV_TP_GATE_DIAGNOSTICS") != "1"
            or os.environ.get("GRANULEKV_TP_GATE_TOKENS") != "8192"):
        raise ValueError("stagger requires the 8K overlap diagnostic profile")
    if __name__ == "__mp_main__":
        import multigpu_stagger
        multigpu_stagger.install()

if PERFORMANCE and os.environ.get('GRANULEKV_TP_GATE_DIAGNOSTICS') == '1':
    raise ValueError('performance and diagnostic profiles are mutually exclusive')
if PERFORMANCE and __name__ == '__mp_main__':
    from multigpu_performance import install
    install()
    if PRP_MATRIX or SEMANTIC:
        import prp_performance
        prp_performance.install()
    if SEMANTIC:
        if os.getenv("GKV_SNAPSHOT"):
            from bounded_trial import install_lengths
            install_lengths()
        from semantic_online import install
        install()
    if COLD_REPEATS:
        import cold_restore_gate
        cold_restore_gate.install()

if os.environ.get('GRANULEKV_TP_GATE_DIAGNOSTICS')=='1':
    from multigpu_model_validation import install
    install()
    if __name__ == "__mp_main__" and os.environ.get("GRANULEKV_TP_DEMAND_PROBE") == "1":
        from multigpu_model_validation import install_demand_probe
        install_demand_probe()


def worker(run):
    if not PERFORMANCE:
        from multigpu_dca_reference import run as reference
        (run/'dca-reference.json').write_text(json.dumps(reference(),indent=2)+'\n')
    import sglang as sgl
    counts=[int(x) for x in os.environ.get('GRANULEKV_TP_GATE_TOKENS','1024,8192').split(',')]
    output=int(os.environ.get('GRANULEKV_TP_GATE_OUTPUT','32'))
    model=os.getenv("GKV_MODEL_14B", "/data/xhk/models/Qwen2.5-14B-Instruct-1M")
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
    source=Path(os.getenv('GKV_INPUTS',SG.parent/'experiments/strata_a40_20261128_071856/inputs.jsonl'))
    rows=[json.loads(line) for line in source.read_text().splitlines()]
    # Same local long-context corpus, token IDs retokenized for model identity.
    base=max((row['input_ids'] for row in rows),key=len)
    text=tokenizer.decode(base,skip_special_tokens=True)
    ids=tokenizer.encode(text,add_special_tokens=False)
    if len(ids)<max(counts):
        raise ValueError('existing real corpus too short; do not pad/repeat for the gate')
    longest=max(counts)
    results=dict(status='FAIL',model=model,dtype='bfloat16',tp_size=2,page_size=16,
                 output_tokens=output,real_ssd=True,overlap=OVERLAP,cases=[])
    restore_only = SEMANTIC and os.getenv("GKV_SNAPSHOT")
    if restore_only:
        import bounded_prefix
        from bounded_trial import budgets
        native=bounded_prefix.check(Path(restore_only),ids[:longest],model)
        (run/"ids.json").write_text(json.dumps(ids[:longest]))
        (run/"trial.json").write_text(json.dumps(dict(name="full",check=False)))
        (run/"read-mode").write_text("32 timed")
    engine=None
    try:
        # Leave room for the 128-output cancellation and >1024-token suffix
        # rejection probes; their requests must reach the Sparse admission gate.
        engine=sgl.Engine(model_path=model,dtype='bfloat16',tp_size=2,
            context_length=max(16384,longest+max(output+32,2048)),max_total_tokens=budgets()[0] if restore_only else max(65536,longest+2048),
            max_running_requests=2,page_size=16,mem_fraction_static=.8,random_seed=42,
            attention_backend='dual_chunk_flash_attn',cache_io_backend='granulekv',
            disable_cuda_graph=True,disable_overlap_schedule=not OVERLAP,enable_mixed_chunk=False,
            chunked_prefill_size=1024,enable_hierarchical_cache=False,
            hicache_size=budgets()[1] if restore_only else (16*1024**3/1e9) if longest>65536 else 8,
            hicache_mem_layout='layer_first',hicache_io_backend='kernel',
            hicache_host_memory_mode='cache',hicache_write_policy='write_through',
            incremental_streaming_output=False,stream_interval=1,dist_timeout=120)
        sequence=0
        def control(action):
            nonlocal sequence
            sequence+=1
            path=run/f'{sequence:03d}-{action}.json'
            deadline=time.monotonic()+120
            while True:
                try:
                    engine.collective_rpc('granulekv_experiment',action=action,report_path=str(path))
                    break
                except AssertionError as exc:
                    if 'idle engine' not in str(exc) or time.monotonic()>deadline: raise
                    time.sleep(.05)
            return json.loads(path.read_text())
        if PROBE:
            from multigpu_prefix_probe import run as compare
            results['real_ssd'] = False
            results['output_tokens'] = 1
            results['probe'] = compare(engine, control, ids, run)
            results['status'] = 'PASS'
            return
        for count in counts:
            if restore_only:
                from semantic_pressure import benchmark
                control("snapshot-import")
                benchmark(engine,control,ids[:count],output,run,results,native)
                continue
            assert engine.flush_cache()
            if TRACE:
                io_trace.phase(run, count, 'populate')
            control('populate')
            native=engine.generate(input_ids=ids[:count],sampling_params=dict(temperature=0,max_new_tokens=1,ignore_eos=True))
            populated=control('status')
            for r in populated['ranks']:
                assert r['overlap'] == OVERLAP
                assert r['catalog']['pages']==count//16 and r['io']['cpu_write_bytes']>0
                assert r['sparse_reserved_gpu_tokens']==0
            if SEMANTIC and os.getenv("GKV_BOUNDED_BUILD") == "1":
                from bounded_prefix import seal
                (run/"trial.json").write_text(json.dumps(dict(name="full",check=False)))
                (run/"read-mode").write_text("32 timed")
                control("cold")
                assert all(r["verified_pages"]==8192 for r in control("verify")["ranks"])
                control("snapshot-export")
                seal(run,ids[:count],model,native)
                continue
            if TRACE:
                results['cases'].append(io_trace.measure(run,engine,control,ids[:count],output,populated))
                (run/'partial.json').write_text(json.dumps(results,indent=2))
                continue
            if PERFORMANCE:
                from multigpu_performance import run as benchmark
                if PRP_MATRIX:
                    from prp_performance import run as benchmark
                if COLD_REPEATS:
                    from cold_restore_gate import run as benchmark
                if SEMANTIC:
                    from semantic_pressure import benchmark
                benchmark(engine,control,ids[:count],output,run,results,native)
                continue
            cold=control('cold')
            for r in cold['ranks']:
                assert r['gpu_free']==r['gpu_size'] and r['host_free']==r['host_size']
            verified=control('verify')
            assert all(r['verified_pages']==count//16 for r in verified['ranks'])
            case=dict(tokens=count,populated=populated,cold=cold,verified=verified,samples=[])
            results['cases'].append(case)
            for batch in (1,2):
                control('cold')
                before=control('status')
                started=time.monotonic()
                generated=engine.generate(input_ids=[ids[:count]]*batch,
                    sampling_params=dict(temperature=0,max_new_tokens=output,ignore_eos=True))
                elapsed=time.monotonic()-started
                after=control('status')
                assert len(generated)==batch
                for sample in generated:
                    assert sample['meta_info']['completion_tokens']==output
                if batch==2:
                    assert generated[0]['output_ids']==generated[1]['output_ids']
                for r0,r1 in zip(before['ranks'],after['ranks']):
                    assert r1['io']['gpu_read_bytes']+r1['io']['cpu_read_bytes']>r0['io']['gpu_read_bytes']+r0['io']['cpu_read_bytes']
                    assert r1['stats'].get('released',0)-r0['stats'].get('released',0)==batch
                case['samples'].append(dict(batch=batch,elapsed=elapsed,generated=generated,
                    before=before,after=after,native_prefill_first_token=native.get('output_ids')))
                (run/'partial.json').write_text(json.dumps(results,indent=2)+'\n')
            if os.environ.get('GRANULEKV_TP_GATE_DIAGNOSTICS')=='1':
                from multigpu_model_validation import lifecycle
                case['lifecycle']=lifecycle(engine,control,ids,count)
                if STAGGER:
                    from multigpu_stagger import run as stagger
                    case["stagger"] = stagger(
                        engine, control, ids[:count], case["lifecycle"]["different_final_token"]
                    )
                if os.environ.get("GRANULEKV_TP_DEMAND_PROBE") == "1":
                    from multigpu_model_validation import demand_probe
                    first = case["samples"][0]["generated"][0]["output_ids"]
                    case["demand"] = demand_probe(engine, control, ids[:count], run, first)
                (run/'partial.json').write_text(json.dumps(results,indent=2)+'\n')
        results['status']='PASS'
    finally:
        if engine is not None: engine.shutdown()
        (run/'model-result.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        worker(Path(sys.argv[2]))
    else:
        if PERFORMANCE:
            os.environ.setdefault('GRANULEKV_TP_GATE_TOKENS', '131072')
            os.environ.setdefault('GRANULEKV_TP_GATE_OUTPUT', '128')
            if ',' in os.environ['GRANULEKV_TP_GATE_TOKENS'] or int(os.environ['GRANULEKV_TP_GATE_OUTPUT']) < 2:
                raise ValueError('performance requires a single input length and at least two outputs')
        os.environ['GRANULEKV_TP_MODEL_GATE']='1'
        runpy.run_path(str(Path(__file__).with_name('run_multigpu_daemon_gate.py')),run_name='__main__')
