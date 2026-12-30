"""Causal W3 CPU ranking. No leases, token contents or device access."""

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

RANKED = ("historical", "previous", "fusion")
ROUTES = ("mix", "LRU", *RANKED)


def validate(route, ratio):
    if route not in ROUTES or (
        ratio not in (0.25, 0.5) if route in RANKED else ratio is not None
    ):
        raise ValueError("select 0.25 or 0.5 only for ranked CPU admission")


@dataclass
class Visits:
    counts: Counter = field(default_factory=Counter)
    last: dict = field(default_factory=dict)
    clock: int = 0

    def add(self, pages):
        self.clock += 1
        self.counts.update(pages)
        self.last.update(dict.fromkeys(pages, self.clock))

    def trim(self, pages):
        for p in list(self.counts):
            if p >= pages:
                del self.counts[p], self.last[p]


def ranking(route, semantic, visits, n):
    # Newly committed pages have no seed score. Prefer recent ones within that tail.
    base = np.asarray(semantic, dtype=np.int32)
    if n > len(base):
        base = np.r_[base, np.arange(n - 1, len(base) - 1, -1, dtype=np.int32)]
    elif n < len(base):
        base = base[base < n]
    if route == "historical" or not visits.counts:
        return base
    seen = sorted(
        (p for p in visits.counts if p < n),
        key=lambda p: (-visits.counts[p], -visits.last[p], p),
    )
    if not seen:
        return base
    if route == "previous":
        keep = np.ones(n, dtype=bool)
        keep[seen] = False
        return np.r_[np.asarray(seen, dtype=np.int32), base[keep[base]]]
    if route != "fusion":
        raise ValueError("unknown ranking")
    # Equal normalized ranks. Unseen pages have exactly zero access credit.
    score = np.empty(n, dtype=np.float64)
    score[base] = np.arange(n, 0, -1) / n
    score[seen] += np.arange(len(seen), 0, -1) / len(seen)
    return np.argsort(-score, kind="stable")


def choose(order, eligible, quota):
    """Clip by relevance and restore physical coalescing order."""
    if quota >= len(eligible):
        return tuple(eligible)
    mask = np.zeros(len(order), dtype=bool)
    mask[list(eligible)] = True
    return tuple(np.sort(order[mask[order]][:quota]).tolist())


class Feedback:
    """Each segment is a version. Only a final segment advances the turn."""

    def __init__(self, layers):
        self.turn = self.segment = 0
        self.previous = [Visits() for _ in range(layers)]
        self.pending = [Visits() for _ in range(layers)]
        self.lifetime = [Visits() for _ in range(layers)]

    def publish(self, base, selected, final):
        for i, rows in enumerate(selected):
            for bank in (self.previous, self.pending, self.lifetime):
                bank[i].trim(base)
            for pages in rows:
                self.pending[i].add(pages)
        self.segment += 1
        if final:
            for total, current in zip(self.lifetime, self.pending, strict=True):
                total.counts.update(current.counts)
                total.last.update({p: total.clock + t for p, t in current.last.items()})
                total.clock += current.clock
            self.previous = self.pending
            self.pending = [Visits() for _ in self.previous]
            self.turn += 1
            self.segment = 0
