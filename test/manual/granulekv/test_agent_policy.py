from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch

from agent_access import Admission, sample_start, tail_queries
from agent_policy import Feedback, Visits, choose, ranking, validate
from sglang.srt.mem_cache.storage.granulekv.sparse_policy import (
    SparseConfig,
    SparseSelector,
)


def test_routes_and_baseline():
    for r in ("mix", "LRU"):
        validate(r, None)
        with pytest.raises(ValueError):
            validate(r, 0.5)
    for r in ("previous", "fusion", "historical"):
        for frac in (0.25, 0.5):
            validate(r, frac)
        with pytest.raises(ValueError):
            validate(r, 1)
        np.testing.assert_array_equal(ranking(r, [1, 0], Visits(), 4), [1, 0, 3, 2])
    with pytest.raises(ValueError):
        validate("guess", 0.25)


def test_history_is_per_completed_turn_and_aligned():
    h = Feedback(1)
    h.publish(7, [[(2, 5), (1, 5)]], False)
    assert not h.previous[0].counts and h.segment == 1
    h.publish(9, [[(3, 4)]], True)
    assert h.turn == 1 and not h.segment
    assert ranking("previous", range(7), h.previous[0], 7).tolist() == [
        5,
        3,
        4,
        1,
        2,
        0,
        6,
    ]
    h.publish(4, [[(3,)]], False)
    assert 5 not in h.previous[0].counts and h.previous[0].counts[3] == 1
    assert 5 not in h.lifetime[0].counts
    h.publish(5, [[(3,)]], True)
    assert h.lifetime[0].counts[3] == 3 and h.previous[0].counts[3] == 2
    assert Feedback(1).previous[0].counts == {}


def test_equal_rank_and_sorted_candidates():
    v = Visits()
    v.add([3, 1])
    v.add([3])
    x = ranking("fusion", range(4), v, 4)
    assert x.tolist() == [1, 3, 0, 2]
    assert choose(x, [0, 2, 3], 2) == (0, 3)
    assert choose(x, [0, 2, 3], 0) == ()
    assert choose(x, [2], 4) == (2,)


def test_admission_skips_real_residents_and_inflight():
    class Key:
        private_owner = None

    keys = dict(enumerate(Key() for _ in range(8)))
    pages = {
        k: NS(gpu_ready=i == 0, host_ready=i == 1, pending=i == 2, ssd_ready=True)
        for i, k in keys.items()
    }
    ledger = NS(pages=pages, history=NS(pool=NS(limit=3)))
    study = NS(
        route="historical",
        ratio=0.5,
        detail=False,
        feedback={0: Feedback(1)},
        lengths=[[128]],
        semantic={0: [range(8)]},
    )
    lease = NS(keys=keys, owner=NS(request="ag-0-0-2"), gpu=NS(ledgers=[ledger]))
    a = Admission(study, lease, 8, 128)
    assert a.cpu_pages(0, range(8)) == (3, 4, 5)
    assert a.stats["capacity_clip"] == 1
    assert not a.may_read_ssd(keys[4], pages[keys[4]])
    pages[keys[4]].ssd_ready = False
    with pytest.raises(RuntimeError):
        a.cpu_pages(0, range(8))


def test_per_query_tail_does_not_change_extend():
    torch.manual_seed(19)
    q = torch.randn(18, 4, 8)
    env = torch.randn(20, 2, 2, 8).sort(dim=1).values
    cfg = SparseConfig(budget=2)
    selector = SparseSelector(cfg)
    masks = tail_queries(q, env, cfg)
    assert masks.shape == (16, 20)
    for x, mask in zip(q[-16:], masks, strict=True):
        assert (
            tuple(torch.where(mask)[0].tolist()) == selector.select(x, env, 320).history
        )
    assert sample_start(25636) == 25616 and sample_start(25632) == 25600


@pytest.mark.parametrize("n", [1, 4, 32, 64])
def test_confirmed_steps_only(tmp_path, n):
    a = Admission.__new__(Admission)
    from collections import Counter

    a.stats = Counter()
    a.rid = "ag-1-0-2"
    a.study = NS(root=tmp_path)
    a.sid, a.version, a.final, a.detail, a.base = 1, 0, True, False, 10
    a.feedback = Feedback(1)
    a.rows = {(step, 0): dict(actual=[3], ssd_n=1, cpu_n=0) for step in range(1, n + 2)}
    a.finish(NS(output_ids=list(range(n))), NS(rank=0))
    assert a.feedback.previous[0].counts[3] == n
    assert a.stats["groups"] == n and a.stats["extra_layer_steps"] == 1


def test_lru_replay_private_and_extra_steps():
    from agent_replay import Host, replay_layer
    from collections import Counter

    hist = Host(2)
    stats = Counter()
    start = dict(gpu=[0], pending=[], complement=[1, 2, 3, 4])
    rows = [(True, [0, 1, 3], {1, 3}), (False, [2, 4], {2, 4})]
    replay_layer(hist, range(5), start, rows, "LRU", None, 0, stats, "initial")
    assert (stats["groups"], stats["missing"], stats["physical_miss"]) == (1, 2, 4)
    assert (
        stats["backup"] == 4 and stats["prefetch"] == 0 and list(hist.slots) == [2, 4]
    )
    new = Counter()
    replay_layer(
        hist,
        range(5),
        start,
        rows,
        "previous",
        np.array([3, 1, 2, 4, 0]),
        0.5,
        new,
        "revisit",
    )
    assert new["prefetch"] == 2 and new["used"] == 2 and new["groups"] == 0


def test_pick_against_same_ratio():
    from agent_replay import pick, ARMS
    from collections import Counter

    d = {key: Counter(groups=100, missing=100) for key in ARMS}
    d["B3"]["groups"] = 30
    d["B4-50"]["groups"] = 26
    d["B5-25"]["groups"] = 80
    assert pick(dict(dynamic=d)) == dict(
        arm="B5-25", against="B2", route="fusion", cpu_ratio=0.25, groups_saved=20
    )
