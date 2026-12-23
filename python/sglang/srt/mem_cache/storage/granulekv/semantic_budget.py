"""Allocate equal-byte CPU plans. One immutable layer-page has a fixed size per rank."""

from dataclasses import dataclass

import numpy as np

from .semantic_policy import PagePlan


def allocate(available, weights, ratio, width=4):
    if len(available) != len(weights) or width <= 0 or not 0 <= ratio <= 1:
        raise ValueError("invalid allocation geometry")
    count = np.asarray(available, dtype=np.int64)
    w = np.asarray(weights, dtype=float)
    if np.any(count < 0) or np.any(w < 0) or not np.isfinite(w).all():
        raise ValueError("invalid allocation weights")
    result = np.zeros_like(count)
    for start in range(0, len(count), width):
        sl = slice(start, start + width)
        cap = count[sl]
        q = result[sl]
        left = int((cap * ratio).astype(int).sum())
        while left:
            active = q < cap
            gains = np.where(active, w[sl], 0)
            if not gains.any():
                gains = active.astype(float)
            shares = left * gains / gains.sum()
            add = np.minimum(cap - q, shares.astype(int))
            if not add.any():
                add[shares.argmax()] = 1
            q += add
            left -= int(add.sum())
    return tuple(result.tolist())


@dataclass(frozen=True)
class BudgetPlan(PagePlan):
    quotas: tuple

    def __post_init__(self):
        super().__post_init__()
        if len(self.quotas) != len(self.rankings) or any(
            q < 0 or q > self.rankings.shape[1] for q in self.quotas
        ):
            raise ValueError("invalid layer quotas")

    def cpu_pages(self, layer, complement):
        count = min(self.quotas[layer], len(complement))
        rank = self.rankings[layer]
        mask = np.zeros(len(rank), bool)
        mask[list(complement)] = True
        return tuple(np.sort(rank[mask[rank]][:count]).tolist())
