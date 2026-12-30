import numpy as np
import pytest
from agent_residual import allowance, geometry, past_groups, pick, votes, signals
from agent_screen import decide, source_index, rank_prior


def test_whole_before_score_pending_never_counts_as_ready():
    scores = np.arange(8)
    allowed = np.ones(8, bool)
    allowed[2] = False
    group = [((1, 2), 3)]
    assert pick(scores, allowed, 2, group) == (1, 7)
    assert pick(scores, allowed, 2, group, [2]) == (6, 7)
    assert pick(scores, allowed, 2, group, [1]) == (6, 7)
    assert pick(scores, allowed, 7, (), [0]) == (1, 3, 4, 5, 6, 7)
    assert pick(scores, allowed, 0) == ()
    assert not past_groups([[1, 2]], 10)
    assert past_groups([[2, 3], [2, 3], [5], [6]], 10) == (((2, 3), 2),)


def test_budget():
    assert allowance(80, 100, 4, "P0") == (80, 0, 0, 0)
    assert allowance(80, 100, 4, "P2") == (72, 2, 3, 3)
    assert allowance(80, 100, 1, "P2") == (80,)
    assert allowance(0, 100, 4, "P4") == (0, 0, 0, 0)
    with pytest.raises(ValueError):
        allowance(80, 100, 0, "P2")


def test_geometry():
    reads = [[1, 2], [1, 3], [1, 2], [1, 2]]
    assert geometry(reads, 1) == (4, 8)
    assert geometry(reads, 2) == (2, 5)
    assert geometry(reads, 4) == (1, 4)
    assert geometry([[], [], [], []], 4) == (0, 0)


def test_causal():
    assert source_index(1, 0, 4) is None
    for step in range(1, 4):
        for width in (1, 2, 4):
            for layer in range(width, 48):
                j = source_index(step, layer, width)
                assert step * 48 <= j < step * 48 + layer
    seed = rank_prior([3, 0, 1, 2], 70)
    assert seed.argmax() == 3 and seed[69] > seed[68]
    heads = np.tile(np.arange(64), (4, 1))
    heads[0, -1] = 90
    sh = (heads, -np.tile(np.arange(64), (4, 1)))
    assert votes(70, sh, boundary=True).argmax() == 32
    results = signals(seed, np.zeros(70), sh, None, None)
    assert np.array_equal(results["P2"], results["P3"])


def test_held_out_cannot_change_winner():
    def metric(net):
        return dict(net=net, missing=10, total_variable_reads=100, equal=True)

    train = dict(P1=metric(2), P4=metric(8))
    holdout = dict(P1=metric(200), P4=metric(-1))
    result = decide([dict(width=2, splits=dict(train=train, holdout=holdout))])
    assert not result["passed"] and result["arm"] == "P4"


def test_semantic_precision_and_residual_credit_are_distinct():
    from agent_screen import Metrics

    m = Metrics()
    pages = np.tile(np.arange(2, 66), (40, 1))
    m.top(-np.arange(80), 32, pages, 80)
    m.record("decode", {3, 4}, {4}, {3, 4}, {3}, set(range(2, 34)), pages, 80)
    m.record("decode", {5}, set(), {5}, {5}, set(range(2, 34)), pages, 80)
    report = m.result()
    assert report["rank_recall"] == report["rank_precision"] == 1
    assert report["residual_recall"] == 2 / 3 and report["full_recall"] == 0.5
    assert report["weak_head"] == 2 / 3 and report["net"] == 1


def test_geometry_matches_physical_planner():
    from granulekv.readv import coalesce, UNIT

    for bits in range(1, 16):
        layers = [[0] if bits & (1 << layer) else [] for layer in range(4)]
        addresses = np.array(
            [
                UNIT * (2 * layer + i)
                for layer in range(4)
                if layers[layer]
                for i in (0, 1)
            ]
        )
        count = len(addresses)
        vector = coalesce(
            addresses,
            np.arange(count),
            np.zeros(count, int),
            np.ones(count, bool),
            0,
            96 * UNIT,
            128,
        )
        assert geometry(layers, 4) == (1, len(vector.ends))
