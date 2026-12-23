"""Represent previously observed co-demand sets by immutable document page IDs."""

from collections import Counter
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Demand:
    pages: frozenset
    support: int


def representatives(observations, limit=32):
    """One layer. Input contains completed requests, never the question being scored."""
    if limit not in (16, 32, 64):
        raise ValueError("invalid group cap")
    counts = Counter()
    for steps in observations:
        if steps.ndim != 2 or steps.dtype != np.bool_:
            raise ValueError("expected step-by-page masks")
        fresh = steps.copy()
        fresh[1:] &= ~np.maximum.accumulate(steps[:-1], axis=0)
        for row in fresh:
            if row.any():
                counts[frozenset(np.flatnonzero(row).tolist())] += 1
    # Retain an observed set; unioning similar examples would invent a larger miss.
    kept = []
    for pages, count in counts.most_common():
        for i, g in enumerate(kept):
            if 5 * min(len(pages), len(g.pages)) < 4 * max(len(pages), len(g.pages)):
                continue
            if 9 * len(pages & g.pages) >= 4 * (len(pages) + len(g.pages)):
                kept[i] = Demand(g.pages, g.support + count)
                break
        else:
            if len(kept) < limit:
                kept.append(Demand(pages, count))
    return tuple(kept)


def residual(group, ready, pending, deadline):
    # A late ticket prevents duplication but cannot remove the predicted stall.
    rest = group.pages - ready
    late = {p for p in rest if p in pending and pending[p] > deadline}
    return rest - pending.keys(), late


def choose(
    groups, score, quota, cost=None, *, ready=frozenset(), pending=None, deadline=0
):
    """Buy sparse sets, re-evaluating all affected groups after every purchase."""
    if quota < 0 or quota > len(score):
        raise ValueError("invalid budget")
    pending = {} if pending is None else pending
    candidates = []
    for group in groups:
        need, late = residual(group, ready, pending, deadline)
        if need and not late:
            weight = group.support * (0.1 + float(np.mean(score[list(group.pages)])))
            candidates.append((need, weight))
    picked = set()
    while len(picked) < quota:
        best = None
        maximum = 0.0
        for need, weight in candidates:
            n = len(need)
            if not n or n > quota - len(picked):
                continue
            gain = weight * (cost.saving(n, 0) if cost else 1)
            if cost:
                for other, prob in candidates:
                    if other is need or not other:
                        continue
                    common = len(need & other)
                    if common:
                        gain += prob * cost.saving(len(other), len(other) - common)
            value = gain / n
            if value > maximum:
                maximum, best = value, need
        if best is None:
            break
        picked.update(best)
        candidates = [(need - best, w) for need, w in candidates if need - best]
    return picked
