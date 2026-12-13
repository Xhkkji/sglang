"""External SSD directory must honor the native cacheable prefix limit."""
from types import SimpleNamespace as NS

from sglang.srt.mem_cache.storage.granulekv.sparse_prefix import SparsePrefixCatalog
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import PageKey


def catalog():
    c = SparsePrefixCatalog.__new__(SparsePrefixCatalog)
    keys = tuple(PageKey('model-A', f'chained-{i}') for i in range(4))
    r = NS(keys=keys, tokens=64)
    c.records = {'record': r}
    return c, r


def test_changed_current_page_does_not_invalidate_cacheable_history():
    c, r = catalog()
    changed = r.keys[:-1] + (PageKey('model-A', 'different-last-token'),)
    assert c.match_restore(changed, 48) == (r, 48)
    # If the caller marks that page reusable, its different chained key rejects.
    assert c.match_restore(changed, 64) is None


def test_mismatch_inside_cacheable_range_rejects_even_if_last_token_matches():
    c, r = catalog()
    changed = (PageKey('model-A', 'different-prefix'),) + r.keys[1:]
    assert c.match_restore(changed, 48) is None
    changed_namespace = tuple(PageKey('model-B', k.storage_key) for k in r.keys)
    assert c.match_restore(changed_namespace, 48) is None


def test_zero_short_and_long_limits_never_publish_unverified_tokens():
    c, r = catalog()
    assert c.match_restore(r.keys, 15) is None
    assert c.match_restore(r.keys, 0) is None
    assert c.match_restore((), 64) is None
    assert c.match_restore(r.keys, 47) == (r, 32)
    assert c.match_restore(r.keys[:2], 1000) == (r, 32)
    assert c.match_restore(r.keys, 1000) == (r, 64)
