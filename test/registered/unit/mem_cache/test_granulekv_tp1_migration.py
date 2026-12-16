"""TP1 and TP2 must never allocate one another's immutable pages."""

from types import SimpleNamespace as NS

import pytest

from sglang.srt.mem_cache.storage.granulekv.runtime import outside_writable_slots
from sglang.srt.mem_cache.storage.granulekv.sparse_session import SparseSession
from sglang.srt.mem_cache.storage.granulekv.sparse_store import SparseBlockStore


@pytest.mark.parametrize("outputs", [15, 16, 17, 31, 32, 33])
@pytest.mark.parametrize("suffix", [0, 1, 15])
def test_confirmation_caps_discarded_lookahead(outputs, suffix):
    committed = []
    # The final forward consumed the last emitted token ahead of retirement.
    confirmed = 1024 + suffix + outputs - 1
    session = NS(
        state=NS(history_tokens=confirmed + 1),
        persisted_pages=64,
        tail_tokens=object(),
        resources=NS(
            manager=NS(
                tail_writeback=NS(persist=lambda owner, page: committed.append(page))
            )
        ),
    )
    for _ in range(2):
        SparseSession._persist_new_full_pages(session, confirmed)
    assert committed == list(range(64, confirmed // 16))


@pytest.mark.parametrize(
    "base,length,size,first,n,writable",
    [
        (4096, 42 << 30, 917504, 32768, 16384, (30064775168, 14 << 30)),
        (4096, 42 << 30, 917504, 16384, 16384, (15032389632, 14 << 30)),
        (
            15032389632,
            56 << 30,
            1572864,
            9558,
            21845 - 9558,
            (30065823744, 49391603712 - 30065823744),
        ),
        (
            75161931776,
            56 << 30,
            1572864,
            0,
            21845,
            (75161931776, 109521145856 - 75161931776),
        ),
    ],
)
def test_protected_pages_survive_reset(base, length, size, first, n, writable):
    store = SparseBlockStore(length // size)
    cfg = dict(ssd_offset=base, ssd_bytes=length)
    store.exclude(outside_writable_slots(cfg, size, store.capacity, writable))
    for _ in range(2):
        assert len(store.free) == n and min(store.free) == first
        assert min(store.free) * size + base >= writable[0]
        assert (max(store.free) + 1) * size + base <= sum(writable)
        store.reset()
    with pytest.raises(ValueError):
        outside_writable_slots(cfg, size, store.capacity, (base - 4096, 8192))
