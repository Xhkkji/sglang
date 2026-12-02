"""Qwen model adapter gate; native resident oracle, no SSD/GranuleKV runtime."""

import json
import os
import subprocess
from pathlib import Path

from sparse_model_hooks import install

install()


if __name__ == '__main__':
    import sglang as sgl

    gpu = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    assert gpu.startswith('GPU-') and ',' not in gpu
    clients = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    assert not any(row.split(',')[0].strip() == gpu for row in clients.splitlines())
    run = Path(os.environ['GRANULEKV_TEST_RUN'])
    run.mkdir(parents=True, exist_ok=False)
    root = Path('/home/xhk/llm-inference')
    records = [json.loads(line) for line in
               (root / 'experiments/strata_a40_20261128_071856/inputs.jsonl').read_text().splitlines()]
    tokens = int(os.environ.get('GRANULEKV_TEST_TOKENS', '1024'))
    ids = next(row['input_ids'][:tokens] for row in records if len(row['input_ids']) >= tokens)
    engine = None
    result = dict(status='FAIL', gpu=gpu, input_tokens=tokens, cases={}, raw_ssd_io=False,
                  serving_sparse_integration=False)
    try:
        engine = sgl.Engine(
            model_path=str(root / 'models/Qwen2.5-7B-Instruct'), dtype='float16',
            context_length=16384, max_total_tokens=20000, max_running_requests=2,
            page_size=16, mem_fraction_static=.80, random_seed=42,
            attention_backend='flashinfer', cache_io_backend='native',
            disable_cuda_graph=True, disable_overlap_schedule=True,
        )
        params = dict(temperature=0, max_new_tokens=4, ignore_eos=True)
        for mode in ('all_blocks', 'sparse'):
            assert engine.flush_cache()
            engine.collective_rpc('granulekv_sparse_gate_status', mode=mode)
            engine.generate(input_ids=ids, sampling_params=params)
            engine.generate(input_ids=[ids, ids], sampling_params=params)
            engine.collective_rpc('granulekv_sparse_gate_status')
            report = json.loads((run / f'{mode}.json').read_text())
            # RPC shape depends on worker fanout; inspect records recursively.
            def rows(value):
                if isinstance(value, list):
                    return [row for item in value for row in rows(item)]
                if isinstance(value, dict):
                    if 'query_tokens' in value:
                        return [value]
                    return [row for item in value.values() for row in rows(item)]
                return []
            checked = rows(report)
            assert checked and any(16 in row['query_tokens'] for row in checked)
            assert any(len(row['query_tokens']) == 2 for row in checked)
            result['cases'][mode] = dict(layers_checked=len(checked),
                                        max_abs_error=max(r['max_abs_error'] for r in checked))
        result['status'] = 'PASS'
    finally:
        if engine is not None:
            engine.shutdown()
        (run / 'result.json').write_text(json.dumps(result, indent=2) + '\n')
