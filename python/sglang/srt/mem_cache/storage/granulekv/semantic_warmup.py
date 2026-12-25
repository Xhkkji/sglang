"""Incremental host warming. Only confirmed Decode progress advances the frontier."""

from collections import Counter
from dataclasses import dataclass, field

# D0 remains the engine's original full path with GPU backup.
ROUTES = {
    "D0": (100, 100),
    "D1": (25, 25),
    "D2": (25, 25),
    "D3": (10, 25),
    "D4": (10, 50),
    "D5": (25, 100),
}


@dataclass
class PrefixBudget:
    initial: int
    target: int
    submitted: int = 0
    reserved: set = field(default_factory=set)

    def reserve(self, layer, pages):
        picked = []
        for page in pages:
            key = (layer, page)
            if key in self.reserved:
                continue
            if len(self.reserved) >= self.initial:
                break
            self.reserved.add(key)
            picked.append(page)
        return tuple(picked)


class Warmup:
    """Ranks share a logical order. Each local ledger filters the actual reads."""

    def __init__(self, plan, route, budget, period=4):
        start, end = ROUTES[route]
        if period not in (1, 4, 8) or start >= end or plan.ratio != start / 100:
            raise ValueError("invalid dynamic plan")
        self.plan = plan
        self.budget = budget
        self.period = period
        self.confirmed = 0
        self.due = 0
        self.pressure = Counter()
        self.feedback = {}
        self.layers, n = plan.rankings.shape
        self.n = n
        self.cursor = [0] * self.layers
        self.ordered = None
        self.queue = list(range(self.layers))
        self.turn = 0

    def cpu_pages(self, layer, complement):
        return self.budget.reserve(layer, self.plan.cpu_pages(layer, complement))

    def may_read_ssd(self, key, page):
        return self.plan.may_read_ssd(key, page)

    def observed(self, step, layer, selected):
        # Only a global mask, never rank-local hits or speculative completions.
        self.feedback.setdefault(step, Counter())[layer] += sum(
            34 <= p < self.n - 2 for p in selected
        )

    def confirm(self, steps):
        if steps < self.confirmed:
            raise RuntimeError("confirmation regressed")
        for i in range(self.confirmed + 1, steps + 1):
            self.pressure.update(self.feedback.pop(i, {}))
        self.confirmed = steps
        if steps > self.due:
            self.queue = sorted(range(self.layers), key=lambda l: -self.pressure[l])
            self.pressure.clear()
            self.turn = 0
            self.due = steps + self.period - 1

    def candidates(self, limit):
        if self.ordered is None:
            # Skip the whole initial slice even when two batch members
            # share it. Recheck the ledger for hits on every submission.
            rank = self.plan.rankings
            self.ordered = rank[(rank >= 34) & (rank < self.n - 2)].reshape(
                self.layers, -1
            )
            self.cursor = list(
                getattr(
                    self.plan,
                    "quotas",
                    [int((self.n - 36) * self.plan.ratio)] * self.layers,
                )
            )
        size = self.ordered.shape[1]
        scanned = 0
        while scanned < limit:
            layer = self.queue[self.turn % self.layers]
            self.turn += 1
            start = self.cursor[layer]
            if start == size:
                if min(self.cursor) == size:
                    return
                continue
            stop = min(size, start + min(16, limit - scanned))
            for p in self.ordered[layer, start:stop]:
                self.cursor[layer] += 1
                scanned += 1
                page = int(p)
                if (
                    34 <= page < self.n - 2
                    and (layer, page) not in self.budget.reserved
                ):
                    yield layer, page

    def pump(self, producer, channel):
        remaining = (
            self.budget.target - len(self.budget.reserved) - self.budget.submitted
        )
        if not self.confirmed or remaining <= 0 or not channel.progress():
            return
        # Bound scheduler work even if most candidates are already cached.
        from itertools import islice

        chunk = islice(
            self.candidates(4 * channel.limit), min(remaining, channel.limit)
        )
        self.budget.submitted += channel.submit(producer, chunk)
