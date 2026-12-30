"""Reviewed local rank leases, independent of policy and tensor allocation."""
import json
import os
from pathlib import Path
from ..config import TARGET, SERIAL, load_config
from ..persistent_prefix import registry, sha256_file


def read_deployment(path):
    from granulekv.multigpu.g202_extents import reviewed_leases
    from granulekv.multigpu.g202 import PREFIX
    data = json.loads(Path(path).read_text())
    if (data.get('version') not in (1, 2) or data.get('bdf') != TARGET or data.get('serial') != SERIAL
            or data.get('tp_size') != 2 or not isinstance(data.get('deployment_id'), str)
            or len(data['deployment_id']) != 32):
        raise ValueError('invalid reviewed TP2 deployment')
    int(data['deployment_id'], 16)
    record = registry()
    if (record is None or record['state'] != 'READY'
            or (record['start'], record['end']) != PREFIX
            or record['config'] != load_config()
            or sha256_file(Path(record['directory']) / 'manifest.json') != record['manifest_sha256']):
        raise ValueError('protected prefix registry changed')
    leases = reviewed_leases(data)
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if visible != [x.gpu_uuid for x in leases]:
        raise ValueError('visible GPU UUID order differs from deployment')
    return data, leases


def identity(data, lease):
    result = dict(deployment_id=data['deployment_id'], rank=lease.rank,
                gpu_uuid=lease.gpu_uuid, tp_size=data['tp_size'])
    if data.get('version') == 2:
        result['map_sha256'] = data['map_sha256']
    return result
