import pytest

from sglang.srt.mem_cache.storage.granulekv.sparse_execution import acknowledge
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import (
    LayerResidency, Owner, PageKey, Transfer,
)


def pending():
    ledger = LayerResidency([1, 2])
    owner = Owner('r', 2)
    keys = [PageKey('mix', str(i)) for i in range(2)]
    for i, key in enumerate(keys):
        ledger.acquire(key, owner, i, host_ready=True)
    return ledger, [ledger.begin_transfer(key, Transfer.H2D) for key in keys]


def test_timeout_retains_all_destinations_until_a_real_completion():
    ledger, tickets = pending()

    def timeout():
        raise TimeoutError('completion unknown')

    with pytest.raises(TimeoutError):
        acknowledge(ledger, tickets, timeout)
    assert len(ledger.tickets) == 2
    assert all(p.pending and not p.gpu_ready for p in ledger.pages.values())
    acknowledge(ledger, tickets, lambda: None)
    assert not ledger.tickets and all(p.gpu_ready for p in ledger.pages.values())


def test_mixed_generation_completion_is_rejected_without_partial_publication():
    ledger, tickets = pending()
    _, other = pending()
    with pytest.raises(RuntimeError, match='stale'):
        acknowledge(ledger, [tickets[0], other[1]], lambda: None)
    assert len(ledger.tickets) == 2
    assert not any(p.gpu_ready for p in ledger.pages.values())


def test_duplicate_completion_cannot_partially_publish_a_group():
    ledger, tickets = pending()
    with pytest.raises(ValueError, match='duplicate'):
        acknowledge(ledger, [tickets[0], tickets[0]], lambda: None)
    assert len(ledger.tickets) == 2
    assert not any(p.gpu_ready for p in ledger.pages.values())
