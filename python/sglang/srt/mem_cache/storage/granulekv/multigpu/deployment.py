"""Reviewed local rank leases, independent of policy and tensor allocation."""
import json
import os
from pathlib import Path
from ..config import APPROVED_START, APPROVED_END, TARGET, SERIAL
from ..persistent_prefix import registry


def read_deployment(path):
    from granulekv.multigpu.deployment import RankLease, validate_leases
    data = json.loads(Path(path).read_text())
    if (data.get('version') != 1 or data.get('bdf') != TARGET or data.get('serial') != SERIAL
            or data.get('tp_size') != 2 or not isinstance(data.get('deployment_id'), str)
            or len(data['deployment_id']) != 32):
        raise ValueError('invalid reviewed TP2 deployment')
    int(data['deployment_id'], 16)
    record = registry()
    if record is None or (record['start'], record['end']) != (4096, 15032389632):
        raise ValueError('protected prefix registry changed')
    leases = validate_leases(tuple(RankLease(**item) for item in data['ranks']),
        (APPROVED_START, APPROVED_END), ((record['start'], record['end']),))
    if len(leases) != 2 or tuple(x.device_index for x in leases) != (0, 1):
        raise ValueError('one local visible device per TP rank required')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if visible != [x.gpu_uuid for x in leases]:
        raise ValueError('visible GPU UUID order differs from deployment')
    return data, leases


def identity(data, lease):
    return dict(deployment_id=data['deployment_id'], rank=lease.rank,
                gpu_uuid=lease.gpu_uuid, tp_size=data['tp_size'])
