"""Device-independent prediction over immutable document pages.

Decisions carry no SSD addresses, leases or authority to publish readiness.
"""

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def order(x):
    return np.argsort(-x, axis=-1, kind="stable")


def percentile(values):
    """Rank normalization preserving equal scores (including absent evidence)."""
    values = np.asarray(values)
    return np.unique(values, return_inverse=True)[1].reshape(values.shape).astype(
        np.float32
    ) / max(1, len(np.unique(values)) - 1)


def cluster(features, size=32, seed=42, rounds=7):
    """Spherical page clustering. Empty centers keep their previous position."""
    x = unit(np.asarray(features, dtype=np.float32))
    if x.ndim != 2 or not len(x) or size <= 0 or not np.isfinite(x).all():
        raise ValueError("invalid page features")
    k = (len(x) + size - 1) // size
    c = x[np.random.default_rng(seed).choice(len(x), k, replace=False)]
    for _ in range(rounds):
        labels = (x @ c.T).argmax(1)
        sums = np.zeros_like(c)
        np.add.at(sums, labels, x)
        active = np.bincount(labels, minlength=k) > 0
        c[active] = unit(sums[active])
    labels = (x @ c.T).argmax(1)
    reverse = np.argsort(labels, kind="stable")
    bounds = np.r_[0, np.bincount(labels, minlength=k).cumsum()]
    return labels.astype(np.int32), c, reverse, bounds


def affinity(x, labels, centers, anchor):
    coarse = centers @ unit(anchor)
    local = x @ unit(anchor)
    # A cluster ordering with a within-cluster tie breaker.
    return (coarse[labels] * 0.75 + local * 0.25).astype(np.float32)


def bm25(tokens, question, page_count, width=256, stride=128):
    """Tokens are (text, original page) pairs. Keep offsets from the full prompt."""
    words = re.compile(r"\w+")
    terms = set(words.findall(question.lower()))
    scores = np.zeros(page_count, dtype=np.float32)
    if not terms:
        return scores
    chunks = []
    for pos in range(0, len(tokens), stride):
        section = tokens[pos : pos + width]
        doc = Counter(words.findall("".join(t[0] for t in section).lower()))
        chunks.append((doc, section[0][1], section[-1][1] + 1))
    if not chunks:
        return scores
    avg = max(1, sum(sum(c.values()) for c, _, _ in chunks) / len(chunks))
    for term in sorted(terms):
        df = sum(term in c for c, _, _ in chunks)
        idf = np.log((len(chunks) + 1) / (df + 0.5))
        for c, lo, hi in chunks:
            if term in c:
                s = (
                    idf
                    * c[term]
                    * 2.2
                    / (c[term] + 1.2 * (0.25 + 0.75 * sum(c.values()) / avg))
                )
                scores[lo:hi] += s
    return scores


def graph(access, neighbors=8, block=128):
    """Jaccard, exact in bounded row tiles. No full page-pair matrix."""
    n = access.shape[1]
    edges = np.zeros((n, neighbors), np.int32)
    weights = np.zeros_like(edges, dtype=np.float32)
    if not len(access):
        return edges, weights
    freq = access.sum(axis=0)
    keep = np.flatnonzero((freq >= 2) & (freq < len(access)))
    if len(keep) < 2:
        return edges, weights
    x = np.ascontiguousarray(access[:, keep].T, dtype=np.float32)
    support = freq[keep].astype(np.float32)
    m = min(neighbors, len(keep))
    for start in range(0, len(keep), block):
        idx = np.arange(start, min(len(keep), start + block))
        common = x[idx] @ x.T
        common[np.arange(len(idx)), idx] = 0
        common[common < 2] = 0
        score = common / (support[idx, None] + support - common)
        # Partition using page id as tie breaker, then order the top neighbors.
        threshold = np.partition(score, -m, axis=1)[:, -m, None]
        equal = score == threshold
        chosen = score > threshold
        chosen |= equal & (equal.cumsum(1) <= (m - chosen.sum(1, keepdims=True)))
        col = np.nonzero(chosen)[1].reshape(len(idx), m)
        best = np.take_along_axis(
            col, order(np.take_along_axis(score, col, axis=1)), axis=1
        )
        edges[keep[idx], :m] = keep[best]
        weights[keep[idx], :m] = np.take_along_axis(score, best, axis=1)
    return edges, weights


def propagate(scores, edges, weights):
    assoc = np.zeros_like(scores)
    np.maximum.at(assoc, edges, weights * scores[:, None])
    return assoc


def distinct(steps):
    if len(steps) < 2:
        return steps
    # Collapse adjacent repetitions within one completed request only.
    return steps[
        np.r_[
            True, np.any((steps[1:] != steps[:-1]).reshape(len(steps) - 1, -1), axis=1)
        ]
    ]


def complete_groups(score, history, quota, eligible, fixed_us, page_us):
    """Buy complete residual demand groups, charging overlapping pages once."""
    ranked = order(score)
    if not len(history) or not quota:
        return ranked
    groups = history[:, eligible]
    pages = np.flatnonzero(eligible)
    relevance = (groups @ score[pages]) / np.maximum(1, groups.sum(1))
    remaining = quota
    chosen = np.zeros(len(score), bool)
    # Limit CPU work. Finish unused quota in normal relevance order.
    for _ in range(16):
        missing = groups & ~chosen[pages]
        sizes = missing.sum(1)
        gain = relevance * (fixed_us + page_us * sizes) / np.maximum(1, sizes)
        gain[(sizes > remaining) | (sizes == 0)] = 0
        i = int(gain.argmax())
        if gain[i] <= 0:
            break
        chosen[pages[missing[i]]] = True
        remaining -= int(sizes[i])
    return np.r_[ranked[chosen[ranked]], ranked[~chosen[ranked]]]


@dataclass(frozen=True)
class PagePlan:
    """One request's layer rankings, immutable across CPU/GPU consumers."""

    ratio: float
    rankings: np.ndarray

    def __post_init__(self):
        if not 0 <= self.ratio <= 1 or self.rankings.ndim != 2:
            raise ValueError("invalid plan")
        n = self.rankings.shape[1]
        if not np.issubdtype(self.rankings.dtype, np.integer) or not np.all(
            np.sort(self.rankings, axis=1) == np.arange(n)
        ):
            raise ValueError("non-permutation")
        self.rankings.flags.writeable = False

    def cpu_pages(self, layer, complement):
        count = int(len(complement) * self.ratio)
        if not count:
            return ()
        rank = self.rankings[layer]
        if len(complement) > len(rank):
            raise ValueError("invalid history")
        mask = np.zeros(len(rank), bool)
        mask[np.asarray(complement, dtype=np.intp)] = True
        picked = rank[mask[rank]][:count]
        if len(picked) != count:
            raise ValueError("incomplete ranking")
        return tuple(np.sort(picked).tolist())

    @staticmethod
    def may_read_ssd(key, page):
        return key.private_owner is None and page.ssd_ready
