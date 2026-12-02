import pytest
import torch

from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.storage.granulekv.sparse_policy import Selection
from sglang.srt.mem_cache.storage.granulekv.sparse_request import (
    LayerView, SparsePoolLease, SparseRequestState, append_spans,
)
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import (
    CapacityError, LayerResidency, Owner, PageKey, Transfer,
)


@pytest.mark.parametrize('history,tokens,expected', [
    (8176, 16, [(511, 0, 16)]), (8176, 1, [(511, 0, 1)]),
    (8191, 17, [(511, 15, 16), (512, 0, 16)]),
    (8191, 18, [(511, 15, 16), (512, 0, 16), (513, 0, 1)]),
])
def test_native_chunk_is_split_into_physical_page_spans(history, tokens, expected):
    spans = append_spans(history, tokens)
    assert [(s.page, s.start, s.end) for s in spans] == expected
    assert sum(s.tokens for s in spans) == tokens


def test_logical_progress_needs_all_layers_and_rejects_old_step():
    owner = Owner('a', 7)
    state = SparseRequestState(owner, 8176, 2)
    step, _ = state.begin(16)
    state.complete_layer(owner, step, 0)
    assert state.history_tokens == 8176
    state.complete_layer(owner, step, 1)
    assert state.history_tokens == 8192
    next_step, _ = state.begin(1)
    with pytest.raises(RuntimeError, match='stale'):
        state.complete_layer(owner, step, 0)
    state.cancel()
    state.complete_layer(owner, next_step, 0)
    state.complete_layer(owner, next_step, 1)
    assert state.history_tokens == 8192


def test_actual_set_is_atomic_and_protected_from_speculation_until_consumed():
    ledger = LayerResidency([4, 9])
    owner = Owner('a', 1)
    keys = [PageKey('mix', str(i)) for i in range(3)]
    for i, key in enumerate(keys):
        ledger.acquire(key, owner, i, host_ready=True)
    before = list(ledger.free)
    with pytest.raises(CapacityError):
        ledger.reserve_working_set(keys)
    assert ledger.free == before and not ledger.reservations
    reservation = ledger.reserve_working_set(keys[:2])
    for key in keys[:2]:
        ledger.complete(ledger.begin_transfer(key, Transfer.H2D), success=True)
    with pytest.raises(CapacityError):
        ledger.begin_transfer(keys[2], Transfer.H2D)
    tickets = ledger.begin_consume(keys[:2])
    with pytest.raises(RuntimeError, match='in-flight'):
        ledger.release_working_set(reservation)
    for ticket in tickets:
        ledger.complete(ticket, success=True)
    ledger.release_working_set(reservation)
    ledger.complete(ledger.begin_transfer(keys[2], Transfer.H2D), success=True)


def test_layer_view_is_compact_without_fabricating_full_history_indices():
    ledger = LayerResidency([3, 8])
    owner = Owner('a', 1)
    keys = {0: PageKey('mix', 'shared'), 511: PageKey('mix', 'tail', owner)}
    ledger.acquire(keys[0], owner, 7, host_ready=True)
    ledger.acquire(keys[511], owner, 512, valid_tokens=0)
    reservation = ledger.reserve_working_set(keys.values())
    ledger.complete(ledger.begin_transfer(keys[0], Transfer.H2D), success=True)
    ledger.complete(ledger.begin_write(keys[511], owner, 16, token_count=16), success=True)
    view = LayerView.ready(Selection((0,), (0, 511), 8176, 16), ledger, keys)
    assert view.history_tokens == 8176 and len(view.physical_pages) == 2
    assert view.write_locations() == tuple(range(8 * 16, 9 * 16))
    assert view.last_page_len == 16
    ledger.release_working_set(reservation)
    with pytest.raises(RuntimeError, match='ownership'):
        LayerView.ready(Selection((0,), (0, 511), 8176, 16), ledger, keys)


def test_native_allocator_lease_returns_pages_once_after_all_layers_drain():
    allocator = PagedTokenToKVPoolAllocator(128, 16, torch.float16, 'cpu', None, False)
    available = allocator.available_size()
    lease = SparsePoolLease(allocator, 3, 2)
    assert allocator.available_size() == available - 48
    other = allocator.alloc(16)
    assert set(other.tolist()).isdisjoint(lease.indices.tolist())
    owner = Owner('a', 1)
    key = PageKey('mix', 'shared')
    for ledger in lease.ledgers:
        ledger.acquire(key, owner, 1, host_ready=True)
    ticket = lease.ledgers[1].begin_transfer(key, Transfer.H2D)
    for ledger in lease.ledgers:
        ledger.release_owner(owner)
    with pytest.raises(RuntimeError, match='in-flight'):
        lease.close(quiescent=True)
    lease.ledgers[1].complete(ticket, success=True)
    lease.close(quiescent=True)
    lease.close(quiescent=True)
    assert allocator.available_size() == available - 16
    allocator.free(other)
    assert allocator.available_size() == available
