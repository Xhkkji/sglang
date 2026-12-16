"""Reviewed 49-only Sparse real-model gate; no driver switching, private MPS."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

raise SystemExit("Retired: the old 2 GiB area now holds a protected prefix. Use scripts/run_cache_backend.sh granulekv --task compare.")

ROOT = Path(__file__).resolve().parents[4]
RUN = Path(sys.argv[1]).resolve()
GPU = 'GPU-c71993c2-1a63-2462-2d0c-33c8bf79108c'
CFG = ROOT / 'experiments/ssd49_range_audit_20261201/granulekv-local.reviewed.json'
assert json.loads(CFG.read_text()) == dict(bdf='0000:49:00.0', serial='PHAO235601Q31P9EGN',
                                         ssd_offset=4096, ssd_bytes=2147483648)
for repo in ('sglang', 'GranuleKV'):
    assert subprocess.check_output(['git', 'branch', '--show-current'], cwd=ROOT/repo,
                                   text=True).strip() == 'xhk/GranuleKV-sglang-cache-linker'
assert Path('/sys/module/libnvm/refcnt').read_text().strip() == '0'
RUN.mkdir(parents=True, exist_ok=False)
status = subprocess.check_output(['sudo', '-n', '/usr/local/sbin/granulekv-bam-g202', 'status'], text=True)
(RUN / 'driver-before.json').write_text(status)
driver = json.loads(status)
assert driver['receipt']['identity']['serial'] == 'PHAO235601Q31P9EGN'
assert driver['allowed_bdf'] == '0000:49:00.0'
assert driver['drivers']['0000:49:00.0'] == 'libnvm helper'
assert all(value == 'nvme' for bdf, value in driver['drivers'].items() if bdf != '0000:49:00.0')
mps_root = Path(tempfile.mkdtemp(prefix='xhk-sparse-serving-mps-'))
(RUN / 'mps-path.json').write_text(json.dumps(dict(root=str(mps_root))))
case = RUN / 'case'
env = dict(os.environ, GRANULEKV_TEST_REAL='1', GRANULEKV_TEST_RUN=str(case), GRANULEKV_TEST_MODE='sparse',
           SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY='1', SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE='1',
           SGLANG_CHECK_KV_PAGE_INVARIANTS='1',
           SGLANG_GRANULEKV_CONFIG=str(CFG), CUDA_VISIBLE_DEVICES=GPU,
           VLLM_GRANULEKV_SERVICE_LIFETIME='io_active',
           SGLANG_GRANULEKV_CLOSED_RECEIPT=str(case / 'dma-closed.json'),
           CUDA_MPS_PIPE_DIRECTORY=str(mps_root / 'pipe'),
           CUDA_MPS_LOG_DIRECTORY=str(mps_root / 'log'))
env['PYTHONPATH'] = str(ROOT/'sglang/python') + ':' + str(ROOT/'GranuleKV/gids_module') + ':' + env.get('PYTHONPATH', '')
helper = ROOT/'GranuleKV/.agents/skills/granulekv-bam-bringup/scripts/mps_control.py'
common = ['--pipe', env['CUDA_MPS_PIPE_DIRECTORY'], '--log', env['CUDA_MPS_LOG_DIRECTORY'], '--gpu-uuid', GPU]
subprocess.run([sys.executable, str(helper), 'start', *common], env=env, check=True)
try:
    with (RUN/'console.log').open('x') as out:
        completed = subprocess.run([sys.executable, str(Path(__file__).with_name('run_sparse_serving_gate.py'))],
                                   env=env, stdout=out, stderr=subprocess.STDOUT)
    (RUN/'exit-code.json').write_text(json.dumps(dict(exit_code=completed.returncode)))
finally:
    if (case/'dma-closed.json').exists():
        subprocess.run([sys.executable, str(helper), 'stop', *common], env=env, check=True)
        (RUN/'mps-stopped.json').write_text('{"stopped":true}\n')
    else:
        print('DMA close unconfirmed; retain owned MPS and investigate', flush=True)
after = subprocess.check_output(['sudo','-n','/usr/local/sbin/granulekv-bam-g202','status'], text=True)
(RUN/'driver-after.json').write_text(after)
assert json.loads(after) == driver
assert Path('/sys/module/libnvm/refcnt').read_text().strip() == '0'
sys.exit(completed.returncode)
