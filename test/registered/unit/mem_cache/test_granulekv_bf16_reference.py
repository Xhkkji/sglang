"""BF16 gate must separate unavoidable quantization from injected corruption."""
import importlib.util
from pathlib import Path

import pytest
import torch

_PATH = Path(__file__).resolve().parents[3] / 'manual/granulekv/multigpu_numeric_reference.py'
_SPEC = importlib.util.spec_from_file_location('gkv_numeric_reference_test', _PATH)
_REF = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_REF)


def test_nearest_bf16_can_fail_old_threshold_without_computation_error():
    q = torch.zeros(1, 1, 1, dtype=torch.bfloat16)
    k = torch.zeros(20, 1, 1, dtype=torch.bfloat16)
    v = torch.tensor([2.25]*9 + [2.265625]*11, dtype=torch.bfloat16).reshape(20, 1, 1)
    expected = v.double().mean(0, keepdim=True).to(torch.bfloat16)
    metrics = _REF.high_precision_metrics(expected, q, k, v, torch.arange(20), torch.tensor([19]), 1.)
    assert metrics['old_fp64_002_violations'] == 1
    assert metrics['nearest_bf16_old_002_violations'] == 1
    assert metrics['max_extra_error'] == 0
    assert metrics['baseline_extra_002_violations'] == 0
    with pytest.raises(AssertionError, match='beyond derived BF16'):
        _REF.high_precision_metrics(expected + .125, q, k, v, torch.arange(20), torch.tensor([19]), 1.)


def test_native_baseline_does_not_hide_additional_error():
    q = torch.zeros(1, 1, 1, dtype=torch.bfloat16)
    kv = torch.zeros(1, 1, 1, dtype=torch.bfloat16)
    positions = torch.tensor([0])
    with pytest.raises(AssertionError, match='beyond derived BF16'):
        _REF.high_precision_metrics(torch.ones_like(q), q, kv, kv,
                                    positions, positions, 1., native_output=kv)
