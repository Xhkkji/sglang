"""Logical ranking only. Each call is scoped to one validated document generation."""

import numpy as np

from .semantic_budget import BudgetPlan, allocate
from .semantic_demand import choose, representatives
from .semantic_policy import graph, order, percentile, propagate


def placement(
    history,
    seed,
    states,
    ratio,
    policy,
    cost,
    limit=32,
    *,
    residual=False,
    common_seed=False,
):
    if policy not in range(7) or history.shape != seed.shape:
        raise ValueError("unknown placement policy or geometry")
    layers, n = history.shape
    idx = np.arange(34, n - 2)
    if n <= 36 or any(s.shape[1:] != history.shape for s in states):
        raise ValueError("invalid history geometry")
    groups = [()] * layers
    weights = np.ones(layers)
    score = (history if policy < 2 else seed).copy()
    if states and policy:
        prior = np.concatenate(states, axis=0)
        for l in range(layers):
            rows = prior[:, l, idx]
            freq = rows.mean(0, dtype=np.float32)
            if policy == 1:
                score[l, idx] = freq
                continue
            score[l, idx] = 0.30 * seed[l, idx] + 0.50 * percentile(freq)
            if policy == 3:
                e, w = graph(rows, 8)
                score[l, idx] += 0.20 * propagate(seed[l, idx], e, w)
            if policy >= 4:
                groups[l] = representatives([s[:, l, idx] for s in states], limit)
                weights[l] = sum(g.support * cost.wait(len(g.pages)) for g in groups[l])
    quotas = allocate(
        [len(idx)] * layers, weights if policy == 6 else np.ones(layers), ratio
    )
    rank = order(score)
    if common_seed and not residual:
        raise ValueError("common seed requires residual groups")
    if policy >= 4 and states and not common_seed:
        for l, obs in enumerate(groups):
            picked = choose(
                obs, score[l, idx], quotas[l], cost if policy >= 5 else None
            )
            if picked:
                mask = np.zeros(n, bool)
                mask[idx[list(picked)]] = True
                priority = mask[rank[l]]
                rank[l] = np.r_[rank[l, priority], rank[l, ~priority]]
    if residual:
        from .semantic_residual import ResidualPlan

        if policy != 4:
            raise ValueError("residual experiment requires frozen P4")
        compact = tuple(
            tuple((idx[sorted(g.pages)].astype(np.int32), g.support) for g in layer)
            for layer in groups
        )
        return ResidualPlan(ratio, rank.astype(np.int32), quotas, compact)
    return BudgetPlan(ratio, rank.astype(np.int32), quotas)
