"""Opt-in TP1 Prefill adapter; keep only the global logical order at restore."""

import numpy as np
from semantic_index import features, historical
from semantic_pressure_index import proxy
from sglang.srt.mem_cache.storage.granulekv.semantic_policy import (
    PagePlan,
    affinity,
    cluster,
    graph,
    order,
    percentile,
    propagate,
)


def build(queries, summaries, pool, indices, sample):
    n = sample // 16 + 1
    idx = np.arange(34, n - 2)
    rankings = []
    for layer in range(len(queries)):
        q = queries[layer].cpu()
        env = summaries[layer].cpu()
        keys, _ = pool.get_kv_buffer(layer)
        k = keys[indices[: n * 16].long()].view(n, 16, -1, 128)
        x = features([k.float().mean(1).cpu().numpy()])
        labels, centers, _, _ = cluster(x, 32, 42 + layer)
        prior = np.r_[historical(q, env, n - 1), 0].astype(np.float32)
        similarity = affinity(x, labels, centers, x[-1])
        score = 0.85 * percentile(prior) + 0.15 * percentile(similarity)
        groups = proxy(q, env, n - 1)[:, idx]
        edges, weights = graph(groups, 8)
        score[idx] = 0.8 * score[idx] + 0.2 * propagate(score[idx], edges, weights)
        rankings.append(order(score))
    return PagePlan(0.25, np.stack(rankings).astype(np.int32))
