"""Bounded experimental placement. A proposal never grants a physical lease."""

from collections import Counter, OrderedDict
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from .semantic_budget import BudgetPlan
from .semantic_warmup import Warmup


@dataclass(frozen=True)
class ResidualPlan(BudgetPlan):
    # For each layer, compact absolute document offsets and observed support.
    groups: tuple

    def __post_init__(self):
        super().__post_init__()
        layers, n = self.rankings.shape
        if len(self.groups) != layers:
            raise ValueError("wrong group geometry")
        for groups in self.groups:
            for pages, support in groups:
                if (
                    support < 1
                    or not len(pages)
                    or pages[0] < 34
                    or pages[-1] >= n - 2
                    or not np.all(pages[1:] > pages[:-1])
                ):
                    raise ValueError("invalid document offsets")
                pages.flags.writeable = False


class Revisit:
    """Per-trial stack distance in distinct document pages, not elapsed wall time."""

    def __init__(self):
        self.stack = OrderedDict()
        self.visits = Counter()
        self.keys = {}
        self.scores = {}
        self.gap = {}

    def visit(self, doc, keys, n, capacity):
        if doc not in self.stack:
            for i in range(n):
                self.keys.setdefault(keys[i], set()).add(doc)
        else:
            newer = list(self.stack)
            gap = sum(self.stack[k] for k in newer[newer.index(doc) + 1 :])
            self.gap[doc] = (self.gap.get(doc, gap) + gap) / 2
        self.stack[doc] = n
        self.stack.move_to_end(doc)
        self.visits[doc] += 1
        distance = 0
        for age, (name, pages) in enumerate(reversed(self.stack.items())):
            self.scores[name] = min(4, self.visits[name]) / (
                (1 + age) * (1 + (distance + self.gap.get(name, 0)) / capacity)
            )
            distance += pages

    def value(self, key, uses):
        docs = self.keys.get(key, ())
        return max((self.scores[d] for d in docs), default=0) * (1 + min(uses, 3))


class FastRevisit(Revisit):
    """Reuse per-key document weights across layers, never reuse a stale lease."""

    def visit(self, *args):
        super().visit(*args)
        self.weights = {}
        self.hints = {}

    def value(self, key, uses):
        weight = self.weights.get(key)
        if weight is None:
            weight = super().value(key, 0)
            self.weights[key] = weight
        return weight * (1 + min(uses, 3))

    def probe(self, history):
        key = history.victim()
        if key is not None:
            ledger = history.ledger
            page = ledger.pages[key]
            self.hints[history] = (key, ledger.epoch, page.epoch, page.host_slot)
        return key

    def take(self, history):
        from .bounded_cache import safe

        hint = self.hints.pop(history, None)
        if hint is None:
            return None
        key, epoch, generation, slot = hint
        ledger = history.ledger
        page = ledger.pages.get(key)
        if (
            page is not None
            and ledger.epoch == epoch
            and page.epoch == generation
            and page.host_slot == slot
            and ledger.host_slots.get(slot) == key
            and key in history.lru
            and page.host_ready
            and safe(page)
        ):
            history.stats["reused_probes"] += 1
            return key
        return None


def residual_order(groups, status, cost, quota, stats):
    """Return complete affordable sets; unknown completion is never treated as ready."""
    proposals = []
    for pages, support in groups:
        need = []
        for p in pages:
            state = status(p)
            if state == "pending":
                stats["late_groups"] += 1
                break
            if state == "missing":
                need.append(p)
                if len(need) > quota:
                    break
        else:
            if need:
                gain = support * cost.saving(len(need), 0)
                if gain > 0:
                    proposals.append((gain / len(need), need))
    chosen = {}
    for _, need in sorted(proposals, key=lambda x: -x[0]):
        extra = [p for p in need if p not in chosen]
        if extra and len(chosen) + len(extra) <= quota:
            chosen.update(dict.fromkeys(extra))
            stats["proposed_groups"] += 1
    return tuple(chosen)


class ResidualWarmup(Warmup):
    """Keep D4's initial plan, re-evaluate a short list every confirmed period."""

    def __init__(self, plan, budget, period, cost, *, admit, stats, output):
        super().__init__(plan, "D4", budget, period)
        if not isinstance(plan, ResidualPlan):
            raise ValueError("missing shared residual predictions")
        self.cost, self.admit, self.stats = cost, admit, stats
        self.output = output
        self.refresh = set()
        self.clock = None
        self.last_layer = self.layers - 1
        self.layer_us = None
        self.cursor = list(plan.quotas)
        self.ordered = plan.rankings[
            (plan.rankings >= 34) & (plan.rankings < self.n - 2)
        ].reshape(self.layers, -1)
        # The same group IDs are used on both ranks. Only physical availability differs.
        self.groups = [
            [(pages.tolist(), count) for pages, count in row] for row in plan.groups
        ]

    def observed(self, step, layer, selected):
        super().observed(step, layer, selected)
        now = perf_counter_ns()
        if step > 1 and self.clock is not None:
            elapsed = (now - self.clock) / 1000
            self.layer_us = (
                elapsed
                if self.layer_us is None
                else 0.875 * self.layer_us + 0.125 * elapsed
            )
        self.last_layer, self.clock = layer, now

    def confirm(self, steps):
        old = self.due
        super().confirm(steps)
        if self.due != old:
            self.refresh = set(self.queue)

    def propose(self, layer, status, pressure, limit, *, expensive=False):
        # Scan no more than 32 representative groups once per layer per period.
        chosen = {}
        if layer in self.refresh:
            self.refresh.remove(layer)
            chosen.update(
                dict.fromkeys(
                    residual_order(
                        self.groups[layer], status, self.cost, limit, self.stats
                    )
                )
            )
        size = self.ordered.shape[1]
        threshold = size
        if self.admit:
            # Protect space for demand under pressure. Never spend the entire
            # lease just to meet the nominal target, especially near EOS.
            threshold = int(size * (0.125 if expensive else 0.25 if pressure else 0.50))
            if self.output - self.confirmed <= self.period:
                threshold = 0
        # A whole residual may use the full batch. Only single-page fallback
        # is striped across eight layers, as in the original D4 stream.
        limit = min(limit, max(16, len(chosen)))
        start = self.cursor[layer]
        stop = min(size, start + 4 * limit)
        for i in range(start, stop):
            if len(chosen) == limit:
                break
            if i >= threshold:
                self.stats["admission_skipped"] += stop - i
                self.cursor[layer] = stop
                break
            p = int(self.ordered[layer, i])
            self.cursor[layer] = i + 1
            if (layer, p) not in self.budget.reserved and status(p) == "missing":
                chosen[p] = None
        return tuple(chosen)

    def pump(self, producer, channel):
        remaining = (
            self.budget.target - len(self.budget.reserved) - self.budget.submitted
        )
        if not self.confirmed or remaining <= 0 or not channel.progress():
            return
        if producer.manager.pending_windows:
            self.stats["foreground_yields"] += 1
            return
        limit = min(remaining, channel.limit)
        if self.admit and self.output - self.confirmed <= 1:
            return
        advisor = getattr(getattr(producer.manager, "history", None), "revisit", None)
        fast = advisor if isinstance(advisor, FastRevisit) else None
        try:
            self._submit(producer, channel, limit, fast)
        finally:
            if fast is not None:
                fast.hints.clear()

    def _submit(self, producer, channel, limit, fast):
        pairs = []
        for _ in range(min(8, self.layers)):
            layer = self.queue[self.turn % self.layers]
            self.turn += 1
            distance = (layer - self.last_layer) % self.layers or self.layers
            if self.layer_us is not None and distance * self.layer_us < self.cost.wait(
                limit
            ):
                self.stats["deadline_skips"] += 1
                continue
            ledger = producer.lease.ledgers[layer]
            history = ledger.history

            def status(p):
                page = ledger.pages[producer.keys[p]]
                if page.pending or page.reservations or page.readers:
                    return "pending"
                if page.gpu_ready or page.host_ready:
                    return "ready"
                return "missing"

            pressure = len(history.lru) >= history.pool.limit * 0.9
            expensive = False
            if self.admit and len(history.lru) >= history.pool.limit:
                victim = fast.probe(history) if fast else history.victim()
                if victim is None:
                    continue
                expensive = (
                    history.uses.get(victim, 0) > 0
                    and not ledger.pages[victim].gpu_ready
                )
            for p in self.propose(
                layer,
                status,
                pressure,
                limit - len(pairs),
                expensive=expensive,
            ):
                pairs.append((layer, p))
            if len(pairs) == limit:
                break
        if pairs:
            self.budget.submitted += channel.submit(producer, pairs)
