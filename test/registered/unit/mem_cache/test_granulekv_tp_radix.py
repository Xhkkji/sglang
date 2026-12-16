from types import SimpleNamespace as NS

import pytest

from sglang.srt.mem_cache.storage.granulekv.multigpu.radix import (
    LogicalPrefixes, TPPrefixCatalog,
)


def request(ids, salt=None, extra=None):
    return NS(origin_input_ids=ids, cache_salt=salt, extra_key=extra,
              _compute_max_prefix_len=lambda n: n-1)


def test_native_split_fork_and_namespace():
    index = LogicalPrefixes()
    a = request(list(range(96)))
    b = request(list(range(51)) + [10] * 45)
    one, two = NS(tokens=96), NS(tokens=96)
    index.publish(a, one)
    assert index.match(b, strict=False) == (one, 48)
    index.publish(b, two)
    index.publish(a, one)
    assert len(index.records) == 2
    assert index.match(a, strict=True) == (one, 80)
    assert index.match(b, strict=True) == (two, 80)
    assert index.match(request(a.origin_input_ids, "private"), strict=True) is None
    assert index.match(request(a.origin_input_ids, extra="private"), strict=True) is None
    index.clear()
    assert index.match(a, strict=True) is None


def test_sparse_dca_requires_full_chunk_before_last_token_cap():
    index = LogicalPrefixes()
    ids = list(range(34816))
    other = ids[:-1] + [0]
    a, b = NS(tokens=len(ids)), NS(tokens=len(ids))
    index.publish(request(ids), a)
    assert index.match(request(ids[:32768]), strict=False) is None
    assert index.match(request(ids), strict=True) == (a, 34800)
    assert index.match(request(other), strict=True) is None
    assert index.match(request(other), strict=False) == (a, 33792)
    index.publish(request(other), b)
    donor, length = index.match(request(other), strict=True)
    assert donor is b and length == 34800
    assert index.match(request(ids), strict=True)[0] is a


def test_sparse_physical_keys_include_lookahead_context():
    catalog = TPPrefixCatalog(None, None, "rank0")
    ids = list(range(34816))
    a = catalog.keys(ids)
    b = catalog.keys(ids[:-1] + [0])
    assert a[:-64] == b[:-64]
    assert all(x != y for x, y in zip(a[-64:], b[-64:]))
    assert catalog.keys(ids[:32768])[0] != a[0]
    with pytest.raises(ValueError, match="complete"):
        catalog.keys(ids[:-1])
