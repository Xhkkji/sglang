"""Real Qwen Prefill -> persistent all-layer Sparse Decode; mock SSD by default; real I/O requires the reviewed wrapper."""
import json
import os
import subprocess
from pathlib import Path

os.environ['STRATA_CASE_DIR'] = os.environ['GRANULEKV_TEST_RUN']
from sparse_serving_hooks import install
NATIVE = os.environ['GRANULEKV_TEST_MODE'] == 'native'
REAL = os.environ.get('GRANULEKV_TEST_REAL') == '1'
assert not (NATIVE and REAL)
if not NATIVE:
    install()

if __name__ == '__main__':
    import sglang as sgl
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu.startswith('GPU-') and ',' not in gpu
    clients = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
    if REAL and gpu in clients:
        def mps_query(command):
            return subprocess.run(['/usr/bin/nvidia-cuda-mps-control'],input=command+'\n',
                                  text=True,capture_output=True,check=True).stdout.strip()
        servers = {int(p) for p in mps_query('get_server_list').splitlines() if p.strip().isdigit()}
        for pid in servers:
            proc = Path(f'/proc/{pid}')
            assert proc.stat().st_uid == os.getuid()
            assert (proc/'exe').resolve().name == 'nvidia-cuda-mps-server'
            env = (proc/'environ').read_bytes().split(b'\0')
            assert ('CUDA_MPS_PIPE_DIRECTORY='+os.environ['CUDA_MPS_PIPE_DIRECTORY']).encode() in env
            owned = {int(p) for p in mps_query(f'get_client_list {pid}').splitlines() if p.strip().isdigit()}
            assert owned <= {os.getpid()}
        selected = {int(row.split(',')[1]) for row in clients.splitlines() if gpu in row}
        assert selected <= servers | {os.getpid()}
    else:
        assert not any(row.split(',')[0].strip()==gpu for row in clients.splitlines())
    if REAL:
        from sglang.srt.mem_cache.storage.granulekv.config import load_config
        assert load_config() == dict(bdf='0000:49:00.0',serial='PHAO235601Q31P9EGN',
                                     ssd_offset=4096,ssd_bytes=2147483648)
        assert os.environ.get('CUDA_MPS_PIPE_DIRECTORY')
        assert gpu == 'GPU-c71993c2-1a63-2462-2d0c-33c8bf79108c'
    run = Path(os.environ['GRANULEKV_TEST_RUN'])
    run.mkdir(parents=True, exist_ok=False)
    root = Path('/home/xhk/llm-inference')
    tokens = int(os.environ.get('GRANULEKV_TEST_TOKENS','1024'))
    output = int(os.environ.get('GRANULEKV_TEST_OUTPUT','32'))
    ids = next(json.loads(row)['input_ids'][:tokens] for row in
        (root/'experiments/strata_a40_20261128_071856/inputs.jsonl').read_text().splitlines()
        if len(json.loads(row)['input_ids'])>=tokens)
    result = dict(status='FAIL', real_model=True, raw_ssd_io=REAL,
                  mixed=os.environ.get('GRANULEKV_TEST_MIXED') == '1',
                  cold_cpu=os.environ.get('GRANULEKV_TEST_COLD_CPU') == '1',
                  shared_host=os.environ.get('GRANULEKV_TEST_SHARED_HOST') == '1' or os.environ.get('GRANULEKV_TEST_PRODUCTION') == '1',
                  production=os.environ.get('GRANULEKV_TEST_PRODUCTION') == '1',
                  prefetch=os.environ.get('GRANULEKV_TEST_PREFETCH') == '1',
                  forced_eviction=os.environ.get('GRANULEKV_TEST_EVICT_PREDICTIONS') == '1',
                  production_mix_enabled=os.environ.get('GRANULEKV_TEST_PRODUCTION') == '1',
                  input_tokens=tokens, output_tokens=output,
                  mode=os.environ['GRANULEKV_TEST_MODE'], cases=[])
    engine = None
    try:
        if result['production']:
            os.environ['SGLANG_GRANULEKV_POLICY'] = 'mix'
        cache_args = (dict(enable_hierarchical_cache=True, hicache_size=8,
                          hicache_mem_layout='layer_first', hicache_io_backend='kernel',
                          hicache_host_memory_mode='cache', hicache_write_policy='write_through')
                      if result['shared_host'] else {})
        engine = sgl.Engine(model_path=str(root/'models/Qwen2.5-7B-Instruct'),dtype='float16',
            context_length=16384,max_total_tokens=40048,max_running_requests=2,
            page_size=16,mem_fraction_static=.80,random_seed=42,
            attention_backend='flashinfer',cache_io_backend='granulekv' if result['production'] else 'native',
            disable_cuda_graph=True,disable_overlap_schedule=True,
            enable_mixed_chunk=False, chunked_prefill_size=1024, **cache_args)
        params = dict(temperature=0,max_new_tokens=output,ignore_eos=True)
        for batch in (1,2):
            assert engine.flush_cache()
            generated = engine.generate(input_ids=ids if batch==1 else [ids,ids],sampling_params=params)
            data = {}
            if not NATIVE:
                engine.collective_rpc('granulekv_sparse_serving_report')
                data=json.loads((run/'worker.json').read_text())
                assert data['layer_checks']>0
                assert data['io']['gpu_read_bytes']>0 or data['stats'].get('mixed_h2d_pages',0)>0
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
            if result['mixed']:
                stats=result['cases'][-1]['report']['stats']
                assert stats['mixed_h2d_pages']>0
                if result['cold_cpu']:
                    assert stats['mixed_ssd_gpu_pages']>0 and stats['mixed_ssd_cpu_pages']>0
                    assert stats['mixed_mixed_submissions']>0
                else:
                    assert stats['mixed_cpu_hits']>0
                    assert stats.get('mixed_ssd_gpu_pages',0)==stats.get('mixed_ssd_cpu_pages',0)==0
            if result['prefetch'] and result['forced_eviction'] and (not result['mixed'] or result['cold_cpu']):
                stats=result['cases'][-1]['report']['stats']
                assert stats['prefetch_submitted_pages']>0 and stats['prefetch_transferred_hits']>0
                assert stats['prefetch_transferred_extras']>0 and stats['ssd_reads']>0
            assert result['cases'][-1]['report']['batches']==[1,2]
            engine.collective_rpc('granulekv_sparse_serving_report',close=True)
        if os.environ.get('GRANULEKV_TEST_REFERENCE'):
            reference = json.loads(Path(os.environ['GRANULEKV_TEST_REFERENCE']).read_text())
            assert reference['status']=='PASS' and reference['mode'] in ('native', 'sparse')
            if reference['mode']=='sparse':
                assert (not reference.get('prefetch') or
                        (result['production'] and reference.get('production')
                         and not reference.get('cold_cpu')))
            assert reference['input_tokens']==tokens and reference['output_tokens']==output
            for actual, expected in zip(result['cases'], reference['cases']):
                def outputs(case):
                    values = case['generated']
                    return [row['output_ids'] for row in (values if isinstance(values,list) else [values])]
                assert outputs(actual)==outputs(expected), 'generation differs from reference'
                if reference['mode']=='sparse':
                    assert actual['report']['selection_sha256']==expected['report']['selection_sha256']
            result['reference_output_ids_equal']=True
        result['status']='PASS'
    finally:
        if engine is not None:
            engine.shutdown()
        (run/'result.json').write_text(json.dumps(result,indent=2)+'\n')
