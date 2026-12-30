from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from agent_run import budget
from agent_signal import Capture, collect_means, save_means
from sglang.srt.mem_cache.storage.granulekv.sparse_policy import (
    SparseConfig,
    SparseSelector,
)


@pytest.mark.parametrize("tokens", [1, 6])
def test_signal_preserves_selection(tmp_path, tokens):
    config = SparseConfig()
    selector = SparseSelector(config)
    q = torch.ones(tokens, 4, 8)
    env = torch.zeros(80, 2, 2, 8)
    s = NS(state=NS(step=1), selector=selector)

    def run(s, layer, query):
        return s.selector.select(query, env, len(env) * 16)

    before = run(s, 0, q)
    c = Capture()
    assert c.plan(run, s, 0, q) == before
    assert not hasattr(selector, "rank_observer")
    with pytest.raises(RuntimeError):
        c.plan(run, s, 0, q)
    c.save(tmp_path / "trace.npz", {(1, 0): None})
    with np.load(tmp_path / "trace.npz") as t:
        assert t["page"].shape == (1, 4, 64)
        assert t["page"][0, 0].tolist() == list(range(2, 66))
        assert not np.any(t["score"])

    def error(*a):
        raise ValueError()

    with pytest.raises(ValueError):
        c.plan(error, s, 0, q)
    assert not hasattr(selector, "rank_observer")


def test_means(tmp_path):
    k = torch.arange(35 * 4).reshape(35, 4)
    table = {}
    backend = NS(num_kv_heads=2, head_size=2)
    collect_means(table, 0, 0, k[:16], backend)
    collect_means(table, 0, 16, k[16:], backend)
    save_means(tmp_path / "means.npy", table, 1, 2)
    assert not table
    np.testing.assert_array_equal(
        np.load(tmp_path / "means.npy")[0], k[:32].float().reshape(2, 32, 2).mean(1)
    )


def test_capture_gates():
    options = dict(route="mix", trace_semantic=True, trace_access=True, budget="16/32")
    budget(options)
    for kwargs in (
        dict(measure_access=True),
        dict(trace_access=False),
        dict(cancel=True),
        dict(route="LRU"),
    ):
        with pytest.raises(RuntimeError):
            budget(options | kwargs)
