"""CPU comparisons using the paired IO checkout, no controller or CUDA calls."""

import pytest
import numpy as np
from sglang.srt.mem_cache.storage.granulekv.layout import Layout, Region
from sglang.srt.mem_cache.storage.granulekv.multigpu.readv import (
    plan,
    select_mode,
    CAPABILITY,
)
from sglang.srt.mem_cache.storage.granulekv.sparse_io import (
    SparseRead,
    read_descriptors,
)
from sglang.srt.mem_cache.storage.granulekv.runtime import GranuleKVRuntime


def layout(host):
    l = Layout.__new__(Layout)
    l.page_size, l.layers, l.layer_bytes, l.page_bytes = 16, 4, [32768] * 4, 131072

    def segment(i):
        r = Region(0, 2**24, 8 if host else i)
        return (r, 4096 + (i * 2**20 if host else 0), 1024, 16384, 1024)

    l.regions = [[segment(i), segment(i + 1)] for i in range(0, 8, 2)]
    return l


@pytest.mark.parametrize("limit", [32, 64, 128])
@pytest.mark.parametrize("mask", [0, 1, 2, 5, 7, 15])
def test_mixed_layers(limit, mask):
    gpu, host = layout(False), layout(True)
    reads = [
        (
            SparseRead(str(p), i, gpu_page=p + 1)
            if mask & (1 << i)
            else SparseRead(str(p), i, host_page=p + 3)
        )
        for i in (1, 3, 2, 0)
        for p in (1, 3, 0)
    ]
    slots = [int(r.key) for r in reads]
    old = read_descriptors(gpu, host, reads, slots, 2**34)
    new = plan(gpu, host, reads, slots, 2**34, 2**31, limit)
    v = new.vector
    assert np.diff(v.ends, prepend=0).max() * 16 <= limit
    assert sorted(zip(v.expand(), v.ids, v.offsets)) == sorted(
        zip(old["ssd_byte_offsets"], old["region_ids"], old["region_offsets"])
    )
    assert new.gpu_bytes + new.host_bytes == sum(old["lengths"])
    assert new.gpu_bytes == mask.bit_count() * 3 * 32768
    stats = dict(gpu_read_bytes=0, cpu_read_bytes=0)
    new.record(stats)
    assert stats["readv_commands"] == len(v.ends)
    assert stats["readv_segments"] == 24


def test_explicit_mode_requires_support():
    assert select_mode(None, ()) == 16
    assert select_mode(None, (CAPABILITY,)) == 32
    assert select_mode("16", (CAPABILITY,)) == 16
    assert select_mode("auto", (CAPABILITY,)) == 128
    with pytest.raises(ValueError):
        select_mode("128", (CAPABILITY,))
    with pytest.raises(RuntimeError):
        select_mode("auto", ())


def test_legacy_order_and_no_planner(monkeypatch):
    from types import SimpleNamespace
    from sglang.srt.mem_cache.storage.granulekv import readv

    monkeypatch.setattr(readv, "plan", lambda *args: pytest.fail("unexpected merge"))
    r = GranuleKVRuntime.__new__(GranuleKVRuntime)
    r.fatal, r.closed = None, False
    r.host, r.gpu = layout(True), layout(False)
    r.config = dict(ssd_offset=4096)
    r.store = SimpleNamespace(locations=lambda *args: [1, 2, 1])
    r.connector = SimpleNamespace(read_limit=16)
    r._submit = lambda op, desc, *args, **kwargs: desc
    reads = [
        SparseRead("a", 2, host_page=1),
        SparseRead("b", 0, gpu_page=5),
        SparseRead("a", 0, host_page=2),
    ]
    assert r.read_sparse_async("r", reads, []) == read_descriptors(
        r.gpu, r.host, reads, [1, 2, 1], 4096
    )


def test_bounds_and_duplicate():
    r = SparseRead("x", 0, host_page=0)
    for items, slots in (
        ([r, r], [0, 1]),
        ([r], [2]),
        ([SparseRead("x", 0, gpu_page=64)], [0]),
    ):
        with pytest.raises(ValueError):
            plan(layout(False), layout(True), items, slots, 4096, 262144, 128)


@pytest.mark.parametrize("limit", [32, 64, 128])
@pytest.mark.parametrize("slot", [0, 16384, 32768, 49151])
def test_tp1_all_layers_and_banks(limit, slot):
    # Preserve every K/V address, including layer 27 and the last SSD byte.
    gpu, host = layout(False), layout(True)
    for l in (gpu, host):
        l.layers = 28
        l.layer_bytes = [32768] * 28
        l.page_bytes = sum(l.layer_bytes)
        l.regions = [
            [(Region(0, 2**28, i * 2 + j + 1), 0, 1024, 16384, 1024) for j in range(2)]
            for i in range(28)
        ]
    reads = [
        SparseRead("history", i, gpu_page=1)
        if i < 4
        else SparseRead("history", i, host_page=1)
        for i in range(28)
    ]
    old = read_descriptors(gpu, host, reads, [slot] * 28, 4096)
    vector = plan(gpu, host, reads, [slot] * 28, 4096, 42 << 30, limit).vector
    assert len(vector.ends) == 28 * 32 // limit
    assert sorted(zip(vector.expand(), vector.ids, vector.offsets)) == sorted(
        zip(old["ssd_byte_offsets"], old["region_ids"], old["region_offsets"])
    )
