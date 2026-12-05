"""CPU policy/adapter contracts; no claim of model or IO acceptance."""

import random
from types import SimpleNamespace

import pytest

from sglang.srt.managers.strata_hicache import (
    HiCacheCandidate,
    HostSpan,
    bundle_hit,
    host_tokens,
    snapshot_candidates,
)
from sglang.srt.managers.strata_policy import balanced_batch


def candidate(name, node, load, compute=1):
    spans = (HostSpan(node, 0, load),) if load else ()
    return HiCacheCandidate(name, load + compute, 0, compute, spans)


def plan(queue, capacity):
    return balanced_batch(
        queue,
        can_add=lambda batch, req: len(batch) < capacity,
        bundle_hit=bundle_hit,
        # Toy units test Algorithm 1 only, not A40 cost calibration.
        loading_bound=lambda batch, req: (
            host_tokens((*batch, req))
            > 10 * sum(r.compute_tokens for r in (*batch, req))
        ),
    )


def test_head_bundle_balance_and_fifo_backfill():
    a = candidate("a", 1, 100)
    b = candidate("b", 2, 100)
    shared = candidate("shared", 1, 100)
    compute = candidate("compute", 3, 0, 40)
    queue = [a, b, shared, compute]
    assert plan(queue, 3) == ((a, shared, compute), (b,))
    assert plan(queue, 4) == ((a, shared, compute, b), ())
    assert plan(queue, 0) == ((), tuple(queue))
    assert plan([], 3) == ((), ())
    assert plan([b, compute], 1) == ((b,), (compute,))


@pytest.mark.parametrize("seed", range(20))
def test_selection_preserves_identity_capacity_and_fifo_remainder(seed):
    rng = random.Random(seed)
    queue = tuple(
        candidate(str(i), rng.randrange(4), 100, rng.randint(1, 30)) for i in range(20)
    )
    chosen, rest = plan(queue, 8)
    assert chosen[0] is queue[0]
    assert len(chosen) <= 8
    identities = {id(r) for r in chosen}
    assert len(identities) == len(chosen)
    assert rest == tuple(r for r in queue if id(r) not in identities)


def test_shared_intervals_deduplicate_without_merging_namespaces_or_gaps():
    def c(*spans):
        return HiCacheCandidate("r", 128, 0, 1, spans)

    a = c(HostSpan(1, 0, 64), HostSpan(2, 0, 32))
    b = c(HostSpan(1, 32, 96), HostSpan(3, 0, 32))
    assert host_tokens([a, b]) == 160
    assert bundle_hit([a, b], c(HostSpan(1, 16, 80)))
    assert not bundle_hit([a], b)
    assert not bundle_hit([a], c())
    assert not bundle_hit(
        [c(HostSpan(1, 0, 4), HostSpan(1, 8, 12))], c(HostSpan(1, 0, 12))
    )


def test_snapshot_reuses_native_partial_match_and_stable_node_ids():
    # Native matching excludes the last token and clips the end-node. Node 7
    # is shared; IDs 8 and 9 represent distinct branches/namespaces.
    def req(rid, end_node, matched):
        return SimpleNamespace(
            rid=rid,
            best_match_node=end_node,
            origin_input_ids=range(151),
            output_ids=[],
            prefix_len=20,
            num_matched_prefix_tokens=matched,
            host_hit_length=150 - 20,
            mamba_host_hit_length=0,
            window_host_hit_lengths={},
        )

    class Tree:
        def collect_path_info(self, ids):
            assert ids == [8, 9]
            return tuple(
                (
                    SimpleNamespace(node_id=7, path_start=0, path_end=100),
                    SimpleNamespace(node_id=i, path_start=100, path_end=151),
                )
                for i in ids
            )

    a, b = snapshot_candidates([req("a", 8, 150), req("b", 9, 149)], Tree())
    assert a.compute_tokens == 1 and b.compute_tokens == 2
    assert a.host_spans == (HostSpan(7, 20, 100), HostSpan(8, 0, 50))
    assert host_tokens([a, b]) == 179
    assert a.context_tokens == 151


def test_snapshot_rejects_uncovered_prefix_instead_of_underpricing_load():
    req = SimpleNamespace(
        rid="a",
        best_match_node=1,
        origin_input_ids=range(101),
        output_ids=[],
        prefix_len=0,
        num_matched_prefix_tokens=100,
        host_hit_length=100,
        mamba_host_hit_length=0,
        window_host_hit_lengths={},
    )
    tree = SimpleNamespace(collect_path_info=lambda ids: ((),))
    with pytest.raises(ValueError, match="not covered"):
        snapshot_candidates([req], tree)
