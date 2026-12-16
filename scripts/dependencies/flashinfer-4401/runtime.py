"""Dependency environment shared by native and GranuleKV launch modes."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(os.environ.get('GKV_FLASHINFER', Path(__file__).resolve().parents[4] / 'dependencies/flashinfer-0.6.18-4401'))
FIX = 'd7f2c64647585b641590e309c75974519dea17db'


def configure(environment):
    manifest = json.loads((ROOT / 'manifest.json').read_text())
    if manifest['upstream_fix'] != FIX:
        raise RuntimeError('Unexpected FlashInfer dependency revision')
    package = ROOT / 'python/flashinfer'
    affected = ['jit/env.py', 'jit/attention/variants.py', 'prefill.py',
                'data/include/flashinfer/math.cuh',
                *['data/include/flashinfer/attention/' + name for name in (
                    'cascade.cuh', 'decode.cuh', 'decode_mla_cute_sm80.cuh',
                    'hopper/attention_updater.cuh', 'mla.cuh', 'mla_hopper.cuh',
                    'prefill.cuh', 'state.cuh')]]
    for name in affected:
        digest = hashlib.sha256((package / name).read_bytes()).hexdigest()
        if digest != manifest['files'][name]:
            raise RuntimeError(f'FlashInfer overlay changed since validation: {name}')
    if any((package / 'data/aot-4401-empty').iterdir()):
        raise RuntimeError('Private AOT directory must remain empty')
    environment['PYTHONPATH'] = os.pathsep.join(filter(None, (
        str(ROOT / 'python'), environment.get('PYTHONPATH'))))
    environment['FLASHINFER_WORKSPACE_BASE'] = str(ROOT / 'workspace')
    environment['MAX_JOBS'] = '4'
    return dict(upstream_fix=FIX, package=str(package),
                workspace=environment['FLASHINFER_WORKSPACE_BASE'],
                manifest_sha256=hashlib.sha256((ROOT / 'manifest.json').read_bytes()).hexdigest())
