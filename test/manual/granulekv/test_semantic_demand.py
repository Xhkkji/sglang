import itertools

import numpy as np
import pytest
from semantic_demand_oracle import optimum
from semantic_demand_state import Residency
from sglang.srt.mem_cache.storage.granulekv.semantic_budget import allocate
from sglang.srt.mem_cache.storage.granulekv.semantic_cost import DemandCost
from sglang.srt.mem_cache.storage.granulekv.semantic_demand import (
    Demand,
    choose,
    representatives,
    residual,
)
from sglang.srt.mem_cache.storage.granulekv.semantic_reuse import placement

cost = DemandCost((1, 2, 3, 4, 5))


def test_oracle():
    for sizes in ([1, 3, 5], [4, 5, 8], [1, 1, 1], [10, 2]):
        for q in range(sum(sizes) + 1):
            exact = max(
                sum(cost.wait(x) - cost.wait(x - k) for x, k in zip(sizes, t))
                for t in itertools.product(*(range(n + 1) for n in sizes))
                if sum(t) <= q
            )
            assert optimum(sizes, q, cost)["save_lower_us"] == exact
            loose = optimum(sizes, q, cost, 0)
            assert loose["save_lower_us"] <= exact <= loose["save_upper_us"] + 1e-7


def test_residuals():
    g = Demand(frozenset([0, 1, 2]), 2)
    assert residual(g, {0}, {1: 6}, 4) == ({2}, {1})
    assert (
        choose([g], np.ones(3), 1, cost, ready={0}, pending={1: 6}, deadline=4) == set()
    )
    assert choose([g], np.ones(3), 1, cost, ready={0}, pending={1: 4}, deadline=4) == {
        2
    }
    assert choose([g, Demand(frozenset([2, 3]), 2)], np.ones(5), 4, cost) == {
        0,
        1,
        2,
        3,
    }
    rows = np.asarray([[1, 0, 0], [1, 1, 0], [1, 1, 0]], bool)
    assert [g.support for g in representatives([rows, rows])] == [2, 2]


def test_budget():
    assert sum(allocate([8, 8, 8, 8], [20, 0, 0, 0], 0.5)) == 16
    rng = np.random.default_rng(1)
    h = rng.random((6, 80))
    s = [rng.random((4, 6, 80)) > 0.8]
    for mode in range(7):
        p = placement(h, h, s, 0.25, mode, cost)
        assert sum(p.quotas[:4]) == 44
        assert sum(p.quotas[4:]) == 22
        assert sum(len(p.cpu_pages(l, range(34, 78))) for l in range(6)) == 66
    with pytest.raises(ValueError):
        placement(h, h, [s[0][:, :, :20]], 0.25, 4, cost)


def test_state():
    s = Residency(2)
    s.preheat([1, 1], 5)
    assert s.access([1], 2) == (1, 0)
    assert s.stats["demand_wait"] == 3
    s.pins[1] += 1
    s.access([2], 7)
    s.access([3], 8, phase="rolling")
    assert 3 not in s.gpu
    s.access([3], 9)
    assert set(s.gpu) == {1, 3}
    assert s.stats["evictions"] == 1
