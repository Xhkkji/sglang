"""Lossless KV byte identities, independent of the floating-point format."""
import torch

KV_DTYPES = (torch.float16, torch.bfloat16)


def tensor_bytes(tensor):
    """Hash the stored representation, never a numerically converted copy."""
    return tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
