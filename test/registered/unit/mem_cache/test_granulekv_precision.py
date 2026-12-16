import hashlib
import pytest
import torch
from sglang.srt.mem_cache.storage.granulekv.precision import tensor_bytes

@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_hashes_preserve_storage_bits_and_noncontiguous_order(dtype):
    bits = torch.tensor([0, -32768, 1, 32704, 16256, -1], dtype=torch.int16)
    values = bits.view(dtype).reshape(2, 3).t()
    raw = tensor_bytes(values)
    assert raw == values.contiguous().view(torch.int16).numpy().tobytes()
    assert len(raw) == values.numel() * 2
    changed = bits.clone(); changed[0] = 1
    assert hashlib.sha256(tensor_bytes(bits.view(dtype))).digest() != hashlib.sha256(tensor_bytes(changed.view(dtype))).digest()

def test_fp16_existing_prefix_hash_unchanged():
    values = torch.randn(32, 4, 128, dtype=torch.float16)
    assert tensor_bytes(values) == values.numpy().tobytes()
