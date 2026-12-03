"""Real Qwen Prefill -> persistent all-layer Sparse Decode; mock SSD only."""
import json
import os
import subprocess
from pathlib import Path

os.environ['STRATA_CASE_DIR'] = os.environ['GRANULEKV_TEST_RUN']
from sparse_serving_hooks import install
NATIVE = os.environ['GRANULEKV_TEST_MODE'] == 'native'
if not NATIVE:
    install()

if __name__ == '__main__':
    import sglang as sgl
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu.startswith('GPU-') and ',' not in gpu
    clients = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    assert not any(row.split(',')[0].strip()==gpu for row in clients.splitlines())
    run = Path(os.environ['GRANULEKV_TEST_RUN'])
    run.mkdir(parents=True, exist_ok=False)
    root = Path('/home/xhk/llm-inference')
    tokens = int(os.environ.get('GRANULEKV_TEST_TOKENS','1024'))
    output = int(os.environ.get('GRANULEKV_TEST_OUTPUT','32'))
    ids = next(json.loads(row)['input_ids'][:tokens] for row in
        (root/'experiments/strata_a40_20261128_071856/inputs.jsonl').read_text().splitlines()
        if len(json.loads(row)['input_ids'])>=tokens)
    result = dict(status='FAIL', real_model=True, raw_ssd_io=False,
                  production_mix_enabled=False, input_tokens=tokens, output_tokens=output,
                  mode=os.environ['GRANULEKV_TEST_MODE'], cases=[])
    engine = None
    try:
        engine = sgl.Engine(model_path=str(root/'models/Qwen2.5-7B-Instruct'),dtype='float16',
            context_length=16384,max_total_tokens=40048,max_running_requests=2,
            page_size=16,mem_fraction_static=.80,random_seed=42,
            attention_backend='flashinfer',cache_io_backend='native',
            disable_cuda_graph=True,disable_overlap_schedule=True,
            enable_mixed_chunk=False, chunked_prefill_size=1024)
        params = dict(temperature=0,max_new_tokens=output,ignore_eos=True)
        for batch in (1,2):
            assert engine.flush_cache()
            generated = engine.generate(input_ids=ids if batch==1 else [ids,ids],sampling_params=params)
            data = {}
            if not NATIVE:
                engine.collective_rpc('granulekv_sparse_serving_report')
                data=json.loads((run/'worker.json').read_text())
                assert data['layer_checks']>0 and data['io']['gpu_read_bytes']>0
            result['cases'].append(dict(batch=batch,report=data,generated=generated))
        if not NATIVE and os.environ.get('GRANULEKV_TEST_LIFECYCLE') == '1':
            # Nonaligned handoff plus chunked native Prefill, early finish,
            # scheduler abort, queue pressure, and per-request rejection.
            extra = {}
            for name, prompt, count, rid in (
                ('tail', ids[:-1], 18, 'gate-tail'),
                ('chunked', ids*3, 18, 'gate-chunked'),
                ('no_decode', ids, 1, 'gate-one'),
                ('abort', ids, 64, 'gate-abort-running'),
            ):
                assert engine.flush_cache()
                extra[name] = engine.generate(input_ids=prompt, sampling_params=dict(
                    temperature=0,max_new_tokens=count,ignore_eos=True),rid=rid)
                engine.collective_rpc('granulekv_sparse_serving_report')
            assert extra['abort']['meta_info']['finish_reason']['type']=='abort'
            # Fit exactly one request's backing; second must wait then proceed.
            engine.collective_rpc('granulekv_sparse_serving_configure',host_page_capacity=(tokens+32+15)//16)
            extra['wait'] = engine.generate(input_ids=[ids,ids],sampling_params=params)
            engine.collective_rpc('granulekv_sparse_serving_report')
            assert json.loads((run/'worker.json').read_text())['stats']['waits']>0
            engine.collective_rpc('granulekv_sparse_serving_configure',host_page_capacity=1)
            try:
                engine.generate(input_ids=ids,sampling_params=params)
            except ValueError as error:
                assert 'per-request capacity' in str(error)
                extra['oversize'] = dict(rejected=True, error=str(error))
            else:
                raise AssertionError('oversized request was accepted')
            engine.collective_rpc('granulekv_sparse_serving_report')
            engine.collective_rpc('granulekv_sparse_serving_configure')
            result['lifecycle']=extra
        if not NATIVE:
            assert result['cases'][-1]['report']['batches']==[1,2]
            engine.collective_rpc('granulekv_sparse_serving_report',close=True)
        if os.environ.get('GRANULEKV_TEST_REFERENCE'):
            reference = json.loads(Path(os.environ['GRANULEKV_TEST_REFERENCE']).read_text())
            assert reference['status']=='PASS' and reference['mode']=='native'
            assert reference['input_tokens']==tokens and reference['output_tokens']==output
            for actual, expected in zip(result['cases'], reference['cases']):
                def outputs(case):
                    values = case['generated']
                    return [row['output_ids'] for row in (values if isinstance(values,list) else [values])]
                assert outputs(actual)==outputs(expected), 'all-block generation differs from native'
            result['native_output_ids_equal']=True
        result['status']='PASS'
    finally:
        if engine is not None:
            engine.shutdown()
        (run/'result.json').write_text(json.dumps(result,indent=2)+'\n')
