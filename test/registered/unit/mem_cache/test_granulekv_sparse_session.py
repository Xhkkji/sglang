import pytest

from sglang.srt.mem_cache.storage.granulekv.sparse_session import ssd_history_source
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import LayerResidency, Owner, PageKey, Transfer


def test_ssd_policy_does_not_invalidate_cpu_backing_and_preserves_partial_pages():
    ledger = LayerResidency([1, 2])
    owner = Owner('r', 1)
    full, tail = PageKey('test','full',owner), PageKey('test','tail',owner)
    ledger.acquire(full, owner, 1, host_ready=True, ssd_ready=True)
    ledger.acquire(tail, owner, 2, host_ready=True, valid_tokens=7)
    assert ledger.source(full) == 'cpu'
    assert ssd_history_source(ledger, full) == 'ssd'
    assert ledger.pages[full].host_ready
    assert ssd_history_source(ledger, tail) == 'cpu'
    ticket = ledger.begin_transfer(full, Transfer.SSD_GPU)
    assert ssd_history_source(ledger, full) == 'wait'
    ledger.complete(ticket, success=True)
    assert ssd_history_source(ledger, full) == 'gpu'


def test_missing_ssd_full_page_does_not_silently_fall_back_to_cpu():
    ledger = LayerResidency([1])
    owner = Owner('r', 1)
    key = PageKey('test', 'full', owner)
    ledger.acquire(key, owner, 1, host_ready=True)
    with pytest.raises(RuntimeError, match='committed SSD'):
        ssd_history_source(ledger, key)
    assert ledger.pages[key].host_ready and not ledger.tickets
