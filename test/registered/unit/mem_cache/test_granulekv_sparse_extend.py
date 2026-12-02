"""Multi-query policy and page append contracts; no GPU or raw SSD access."""

import pytest
import torch

from sglang.srt.mem_cache.storage.granulekv.sparse_policy import (
    SparseConfig, SparseSelector, page_envelopes,
)
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import (
    LayerResidency, Owner, PageKey, Transfer,
)


@pytest.mark.parametrize("tokens", [1, 2, 16, 17, 33])
@pytest.mark.parametrize("tail", [0, 1, 15])
def test_chunk_selection_matches_scalar_reference(tokens, tail):
    gen = torch.Generator().manual_seed(765)
    keys = torch.randn(13 * 16 + tail, 2, 4, generator=gen)
    queries = torch.randn(tokens, 4, 4, generator=gen)
    cfg = SparseConfig(budget=2)
    selected = {0, 1, 11, 12}
    for head in range(4):
        ranked = []
        for page in range(2, 11):
            values = keys[page * 16 : (page + 1) * 16, head // 2]
            score = max(sum(float((values[:, dim] * q[head, dim]).max())
                            for dim in range(4)) for q in queries)
            ranked.append((-score, page))
        selected.update(page for _, page in sorted(ranked)[:2])
    result = SparseSelector(cfg).select(queries, page_envelopes(keys), len(keys))
    assert result.history == tuple(sorted(selected)) + ((13,) if tail else ())
    current_end = (len(keys) + tokens + 15) // 16
    assert result.attention == tuple(sorted(selected)) + tuple(range(13, current_end))
    assert result.query_tokens == tokens
    assert len(result.attention) <= cfg.working_set_bound(4, tokens)
    if tokens == 1:
        assert result == SparseSelector(cfg).select(queries[0], page_envelopes(keys), len(keys))


def test_chunk_max_is_not_last_query_or_per_query_topk_union():
    keys = torch.tensor([1., -1.]).repeat_interleave(16).reshape(-1, 1, 1)
    queries = torch.zeros(16, 1, 1)
    queries[0], queries[-1] = 10., -1.
    selector = SparseSelector(SparseConfig(budget=1, initial_pages=0, recent_pages=0))
    chunk = selector.select(queries, page_envelopes(keys), 32)
    last = selector.select(queries[-1], page_envelopes(keys), 32)
    assert chunk.history == (0,) and last.history == (1,)
    assert chunk.attention == (0, 2)  # budget remains one, not a per-query union


def test_chunk_append_becomes_valid_only_on_its_terminal_completion():
    owner = Owner('a', 1)
    key = PageKey('mix', 'private', owner)
    ledger = LayerResidency([1])
    ledger.acquire(key, owner, 3, valid_tokens=0)
    write = ledger.begin_write(key, owner, 16, token_count=16)
    assert ledger.pages[key].valid_tokens == 0
    with pytest.raises(RuntimeError, match='unavailable'):
        ledger.begin_consume([key])
    ledger.complete(write, success=True)
    assert ledger.pages[key].valid_tokens == 16
    backup = ledger.begin_transfer(key, Transfer.D2H)
    ledger.complete(backup, success=True)
    store = ledger.begin_transfer(key, Transfer.CPU_SSD)
    assert not ledger.pages[key].ssd_ready
    ledger.complete(store, success=True)
    assert ledger.pages[key].ssd_ready


def test_completion_cannot_cross_layers_with_identical_slots_and_counters():
    owner = Owner('a', 1)
    key = PageKey('mix', 'private', owner)
    ledgers = [LayerResidency([1]), LayerResidency([1])]
    writes = []
    for ledger in ledgers:
        ledger.acquire(key, owner, 3, valid_tokens=0)
        writes.append(ledger.begin_write(key, owner, 16, token_count=16))
    with pytest.raises(RuntimeError, match='stale'):
        ledgers[1].complete(writes[0], success=True)
    assert ledgers[1].pages[key].valid_tokens == 0
    for ledger, write in zip(ledgers, writes):
        ledger.complete(write, success=True)


def test_cancel_chunk_does_not_release_inflight_writes():
    owner = Owner('a', 1)
    key = PageKey('mix', 'private', owner)
    ledger = LayerResidency([1])
    ledger.acquire(key, owner, 3, valid_tokens=0)
    write = ledger.begin_write(key, owner, 8, token_count=8)
    ledger.release_owner(owner)
    with pytest.raises(RuntimeError, match='in flight'):
        ledger.discard_cancelled_private(key)
    ledger.complete(write, success=True)
    ledger.discard_cancelled_private(key)
    assert ledger.free == [1]
