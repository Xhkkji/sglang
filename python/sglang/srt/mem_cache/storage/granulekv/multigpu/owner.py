"""Isolated controller owner process. Start inside an experiment-owned MPS."""
import argparse
import json
import os
from pathlib import Path
import subprocess
from ..config import load_config, verify_bound_device
from ..ownership import claim_device
from .deployment import read_deployment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--deployment', required=True, type=Path)
    args = parser.parse_args()
    data, leases = read_deployment(args.deployment)
    from granulekv import protocol
    from granulekv.io import granulekv_native
    from granulekv.multigpu.service import MultiGPUService
    from ..daemon_connector import ROOT
    claim = claim_device()
    verify_bound_device(load_config())
    status = json.loads(subprocess.check_output(
        ['sudo', '-n', '/usr/local/sbin/granulekv-bam-g202', 'status'], text=True))
    if status['receipt']['identity']['serial'] != data['serial']:
        raise RuntimeError('SSD serial receipt mismatch')
    if Path('/sys/module/libnvm/refcnt').read_text().strip() != '0':
        raise RuntimeError('existing SSD/DMA owner')
    pipe = os.environ.get('CUDA_MPS_PIPE_DIRECTORY')
    if not pipe or not (Path(pipe)/'control').exists():
        raise RuntimeError('private MPS control pipe required')
    versions = granulekv_native.cuda_versions()
    if versions['headers']//1000 != versions['runtime']//1000:
        raise RuntimeError('native CUDA ABI mismatch')
    from granulekv.multigpu.g202 import write_range
    building = data.get("loogle") == "build"
    if building:
        from .corpus import begin
        begin(data["deployment_id"], Path(os.environ["GKV_LOOGLE_DATA"]))
    directory = args.deployment.parent/'control'
    directory.mkdir(mode=0o700, exist_ok=False)
    owner = granulekv_native.SharedController('/dev/libnvm0', 1, 0)
    protocol.atomic_write_json(directory/'owner.json', dict(
        deployment_id=data['deployment_id'], pid=os.getpid(),
        start_ticks=Path(f'/proc/{os.getpid()}/stat').read_text().split()[21],
        versions=versions))
    service = MultiGPUService(owner=owner, leases=leases, directory=directory,
        write_ranges=[write_range(x, building=building) for x in leases],
        cuda_library=ROOT/'gids_module/build/libgranulekv_cuda_ipc.so',
        deployment_id=data['deployment_id'])
    service.run()
    claim.close()

if __name__ == '__main__': main()
