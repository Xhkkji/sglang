"""GranuleKV-only padded backing, preserving the ordinary NHD tensor shape."""

import math

import torch


def aligned_zeros(shape, *, dtype, device):
    count = math.prod(shape)
    itemsize = torch.empty((), dtype=dtype).element_size()
    alignment = 65536
    # Own the complete rounded allocation; never register allocator-adjacent bytes.
    length = (count * itemsize + alignment - 1) // alignment * alignment
    backing = torch.zeros(length // itemsize, dtype=dtype, device=device)
    if backing.data_ptr() % alignment:
        raise RuntimeError(
            "PyTorch KV allocation base is not 64KiB aligned; unsupported allocator"
        )
    return backing[:count].view(shape)
