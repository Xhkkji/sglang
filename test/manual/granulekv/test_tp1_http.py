"""TP1 summaries must reconcile one real rank, including legacy reads."""

import pytest
from loogle_summary import audit


@pytest.mark.parametrize("merged", [True, False])
def test_single_audit(merged):
    io = dict(gpu_read_bytes=32768, cpu_read_bytes=32768, cpu_write_bytes=32768)
    if merged:
        io.update(readv_commands=2, readv_segments=4)
    group = dict(
        label="tp1",
        requests_detail=[dict(send=1)],
        through_release_s=2,
        ranks=[dict(io=io)],
    )
    read = dict(
        rank=None,
        operation="read",
        done_monotonic_ns=2_000_000_000,
        transferred_bytes=65536,
        physical_command_count=2 if merged else 4,
        logical_fragment_count=4,
    )
    write = dict(read, operation="write", transferred_bytes=32768)
    audit(group, [read, write], single=True)
    for field, bad in (
        ("rank", 0),
        ("transferred_bytes", 65537),
        ("physical_command_count", 1),
        ("logical_fragment_count", 3),
        ("done_monotonic_ns", 4_000_000_000),
    ):
        with pytest.raises(ValueError):
            audit(group, [dict(read, **{field: bad}), write], single=True)
    with pytest.raises(ValueError):
        audit(group, [read], single=True)
