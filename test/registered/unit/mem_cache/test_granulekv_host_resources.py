"""Ownership tests: standalone slots, unknown DMA and native ChunkCache reset."""
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.mem_cache.storage.granulekv.host_resources import HostResources


class Slots:
    logical_size = 32
    def __init__(self):
        self.free_slots = torch.arange(32)
        self.destroy = Mock()
    def available_size(self):
        return len(self.free_slots)
    def alloc(self, n):
        if n > self.available_size():
            return None
        result, self.free_slots = self.free_slots[:n], self.free_slots[n:]
        return result
    def free(self, indices):
        self.free_slots = torch.cat([self.free_slots, indices])


def test_standalone_exhaustion_and_unknown_dma_retain_owner():
    pool = Slots()
    resources = HostResources(pool, pool=pool, owned=True)
    indices = resources.allocate(32)
    assert resources.allocate(16) is None
    runtime = NS(closed=False, dma_closed=False, drain=Mock(side_effect=RuntimeError('unknown DMA')), close=Mock())
    with pytest.raises(RuntimeError, match='unknown DMA'):
        resources.close(runtime)
    pool.destroy.assert_not_called()
    assert not resources.closed
    resources.free(indices)
    runtime.closed = runtime.dma_closed = True
    resources.close(runtime)
    resources.close(runtime)
    pool.destroy.assert_called_once()
