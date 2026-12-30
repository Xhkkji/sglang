"""W3 prediction. Accept only already observed head ranks, never a target query."""

from collections import Counter

import numpy as np
from sglang.srt.mem_cache.storage.granulekv.semantic_equal import propose_groups
from sglang.srt.mem_cache.storage.granulekv.semantic_cost import DemandCost
from sglang.srt.mem_cache.storage.granulekv.semantic_policy import (
    graph,
    order,
    percentile,
)

# Unit benefit per complete group. This is an objective, not a device time.
UNIT_GROUP = DemandCost((1,) * 5)
ARMS = ("P0", "split", "P1", "P2", "P3", "P4", "P3-K", "P3-text")


def allowance(available, quota, outputs, arm):
    """Split the realizable initial budget. Never borrow from the next request."""
    if outputs < 1 or quota < 0 or available < 0 or arm not in ARMS:
        raise ValueError("invalid semantic budget")
    total = min(available, quota)
    late = total // 10 if outputs > 1 and arm != "P0" else 0
    return (total - late,) + tuple(
        late * i // (outputs - 1) - late * (i - 1) // (outputs - 1)
        for i in range(1, outputs)
    )


def votes(n, shard, *, boundary=False):
    """Per-head reciprocal ranks. Retain a strongest-head term for rare spikes."""
    pages, scores = shard
    sl = slice(32, 64) if boundary else slice(0, 64)
    p = pages[:, sl].astype(np.int32)
    v = scores[:, sl].astype(np.float32)
    mask = (p >= 0) & (p < n)
    weight = 1 / np.arange(1, p.shape[-1] + 1, dtype=np.float32)
    strength = (v - v[:, -1:]) / np.maximum(1.0e-6, v[:, :1] - v[:, -1:])
    w = weight * (1 + strength)
    total = np.bincount(p[mask], weights=w[mask], minlength=n)
    peak = np.zeros(n, dtype=np.float32)
    np.maximum.at(peak, p[mask], w[mask])
    return (percentile(total) + percentile(peak)) * 0.5


def signals(seed, tail, previous, older, source):
    """P1–3 share the same causal inputs for a target layer."""
    n = len(seed)
    p1 = (seed + percentile(tail)) * 0.5
    boundary = votes(n, previous, boundary=True)
    p2 = (p1 + boundary) * 0.5
    hints = []
    if source is not None:
        hints.append(votes(n, source))
    if older is not None:
        hints.append(
            percentile(np.maximum(boundary - votes(n, older, boundary=True), 0))
        )
    p3 = (p2 + np.mean(hints, axis=0)) * 0.5 if hints else p2
    return dict(split=seed, P1=p1, P2=p2, P3=p3, P4=p3)


def past_groups(history, n):
    """From completed calls only. Build groups around supported co-access anchors."""
    if len(history) < 3:
        return ()
    access = np.zeros((len(history), n), dtype=bool)
    for i, step in enumerate(history):
        access[i, [p for p in step if 2 <= p < n - 2]] = True
    neighbors, weights = graph(access, neighbors=8)
    support = Counter()
    for p in np.flatnonzero(weights[:, 0]):
        linked = neighbors[p, weights[p] > 0].tolist()
        group = tuple(sorted([int(p), *linked]))
        joint = int(np.all(access[:, group], axis=1).sum())
        if joint >= 2:
            support[group] = joint
    return tuple(sorted(support.items(), key=lambda x: (-x[1], len(x[0]), x[0]))[:32])


def pick(scores, eligible, quota, groups=(), pending=()):
    """F2 full residuals first, rank-fill the rest. Return logical pages only."""
    if not quota:
        return ()
    if quota < 0:
        raise ValueError("negative quota")
    mask = np.asarray(eligible, dtype=bool).copy()
    blocked = set(pending)
    if blocked:
        mask[list(blocked)] = False

    def status(p):
        if p in blocked:
            return "pending"
        return "missing" if mask[p] else "resident"

    chosen, _ = propose_groups("F2", groups, status, UNIT_GROUP, quota, Counter())
    if chosen:
        mask[list(chosen)] = False
    ranking = order(scores)
    return tuple(
        sorted((*chosen, *ranking[mask[ranking]][: quota - len(chosen)].tolist()))
    )


def geometry(layers, width):
    """Ideal READs, all to one target, at fixed 32 KiB or automatic K/V coalescing."""
    if width not in (1, 2, 4):
        raise ValueError("unsupported lookahead")
    groups = commands = 0
    for start in range(0, len(layers), width):
        runs = {}
        for i, pages in enumerate(layers[start : start + width]):
            for page in pages:
                runs[page] = runs.get(page, 0) | (1 << i)
        groups += int(bool(runs))
        for bits in runs.values():
            # A 4-run becomes 128 KiB. Each shorter run fits one pair at most.
            commands += (
                1 if bits == 15 else bits.bit_count() - int(bool(bits & (bits >> 1)))
            )
    return groups, commands
