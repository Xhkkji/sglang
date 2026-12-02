"""Model layer replay in independent CPU/GPU pools; no SSD operations."""
import json
import os
import subprocess
from pathlib import Path

from sparse_backend_hooks import install

install()

if __name__ == '__main__':
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu.startswith('GPU-') and ',' not in gpu
    clients = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader'], text=True)
    assert not any(line.split(',')[0].strip() == gpu for line in clients.splitlines())
    run = Path(os.environ['GRANULEKV_TEST_RUN'])
    run.mkdir(parents=True, exist_ok=False)
    root = Path('/home/xhk/llm-inference')
    inputs = [json.loads(s) for s in (root/'experiments/strata_a40_20261128_071856/inputs.jsonl').read_text().splitlines()]
    ids = next(r['input_ids'][:1024] for r in inputs if len(r['input_ids']) >= 1024)
    result = dict(status='FAIL', raw_ssd_io=False, serving_integration=False, gpu=gpu)
    engine = None
    try:
        import torch
        torch.backends.cuda.matmul.allow_tf32 = False
        import sglang as sgl
        engine = sgl.Engine(model_path=str(root/'models/Qwen2.5-7B-Instruct'), dtype='float16',
                            context_length=4096, max_total_tokens=8192, max_running_requests=1,
                            page_size=16, mem_fraction_static=.65, random_seed=42,
                            attention_backend='flashinfer', cache_io_backend='native',
                            disable_cuda_graph=True, disable_overlap_schedule=True)
        params = dict(temperature=0, max_new_tokens=4, ignore_eos=True)
        engine.generate(input_ids=ids, sampling_params=params)
        engine.generate(input_ids=ids, sampling_params=params)
        engine.collective_rpc('granulekv_backend_gate_dump')
        rows = json.loads((run/'layers.json').read_text())
        cases = [c for r in rows for c in r['cases']]
        assert any(c['query_tokens'] == 16 for c in cases)
        assert any(c['history'] % 16 for c in cases)
        assert any(c['sparse'] and c['selected_pages'] < c['total_pages'] for c in cases)
        assert all(c['reclaimed'] and c['cpu_reads'] > 0 for c in cases)
        result.update(status='PASS', cases=cases, native_unchanged=all(r['native_unchanged'] for r in rows))
    finally:
        if engine is not None:
            engine.shutdown()
        (run/'result.json').write_text(json.dumps(result, indent=2)+'\n')
