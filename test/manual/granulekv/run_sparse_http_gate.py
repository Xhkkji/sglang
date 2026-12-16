"""Production Mix launcher arguments + HTTP lifecycle, simulated SSD only."""
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import requests


def main():
    assert os.environ.get('GRANULEKV_TEST_REAL') != '1'
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    assert gpu.startswith('GPU-') and ',' not in gpu
    clients = subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid',
                                       '--format=csv,noheader'],text=True)
    assert not any(row.split(',')[0].strip()==gpu for row in clients.splitlines())
    repo = Path(__file__).resolve().parents[3]
    run = Path(os.environ['GRANULEKV_TEST_RUN'])
    run.mkdir(parents=True,exist_ok=False)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    spec = importlib.util.spec_from_file_location('cache_launcher',repo/'scripts/run_cache_backend.py')
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    command = launcher.build_command('granulekv','mix')
    command[command.index('--port')+1] = str(port)
    bootstrap = run/'mock_server.py'
    bootstrap.write_text("from mock_io import install_mock\ninstall_mock()\n"
                         "if __name__ == '__main__':\n"
                         "    import runpy\n    runpy.run_module('sglang.launch_server',run_name='__main__')\n")
    command = [command[0],str(bootstrap),*command[3:]]
    env = dict(os.environ, SGLANG_GRANULEKV_POLICY='mix',STRATA_CASE_DIR=str(run),
               SGLANG_GRANULEKV_CLOSED_RECEIPT=str(run/'dma-closed.json'))
    env['PYTHONPATH'] = str(Path(__file__).parent)+':'+env.get('PYTHONPATH','')
    tokens = int(os.environ.get('GRANULEKV_TEST_TOKENS','1024'))
    output = int(os.environ.get('GRANULEKV_TEST_OUTPUT','32'))
    result = dict(status='FAIL',production_factory=True,policy='mix',budget=32,raw_ssd_io=False,
                  input_tokens=tokens,output_tokens=output)
    with (run/'server.log').open('x') as log:
        server = subprocess.Popen(command,cwd=repo,env=env,stdout=log,stderr=subprocess.STDOUT)
        try:
            url = f'http://127.0.0.1:{port}'
            deadline = time.monotonic()+240
            while True:
                assert server.poll() is None, 'server exited during startup'
                try:
                    if requests.get(url+'/health',timeout=2).status_code==200:
                        break
                except requests.RequestException:
                    pass
                assert time.monotonic()<deadline, 'HTTP startup timeout'
                time.sleep(1)
            prompt = next(json.loads(line)['input_ids'][:tokens] for line in
                (repo.parent/'experiments/strata_a40_20261128_071856/inputs.jsonl').read_text().splitlines()
                if len(json.loads(line)['input_ids'])>=tokens)
            def generate():
                response=requests.post(url+'/generate',json=dict(input_ids=[prompt,prompt],
                    sampling_params=dict(temperature=0,max_new_tokens=output,ignore_eos=True)),timeout=1800)
                response.raise_for_status()
                values=response.json()
                assert len(values)==2 and all(v['meta_info']['completion_tokens']==output for v in values)
                assert values[0]['text']==values[1]['text']
                return values
            first=generate()
            response=requests.post(url+'/flush_cache',timeout=30)
            response.raise_for_status()
            second=generate()
            assert [v['text'] for v in first]==[v['text'] for v in second]
            result.update(status='PASS',before_flush=first,after_flush=second)
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGTERM)
            # No force-kill fallback; retain any process with unknown completion.
            result['exit_code']=server.wait(timeout=120)
            result['dma_closed']=(run/'dma-closed.json').exists()
            (run/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    assert result['status']=='PASS' and result['exit_code']==0 and result['dma_closed']


if __name__=='__main__':
    main()
