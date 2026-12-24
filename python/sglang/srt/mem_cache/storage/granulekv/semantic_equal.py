"""Causal group ranking and a document-wide, confirmed-step IO allowance."""

from collections import Counter
from time import perf_counter_ns

from .semantic_residual import ResidualWarmup

EQUAL = ("F0", "F1", "F2")


def allowance(initial, first, target, prior, confirmed, output, period=4):
    """The same lease cannot spend the allowance twice, even with concurrent readers."""
    if not (0 <= initial <= first <= target and 0 <= confirmed <= output):
        raise ValueError("invalid shared allowance")
    start, stop = (first, target) if prior else (initial, first)
    cycles = (output + period - 1) // period
    return start + (stop - start) * ((confirmed + period - 1) // period) // cycles


def propose_groups(route, groups, status, cost, limit, counters):
    """F1 ranks by original group size. F2 charges only outstanding unique pages."""
    if route == "F0" or not groups:
        return (), ()
    static = route == "F1"
    proposals = []
    for pages, support in groups:
        need = []
        for p in pages:
            s = status(p)
            if s == "pending":
                counters["pending_groups"] += 1
                break
            if s == "missing":
                need.append(p)
                if len(need) > limit:
                    counters["oversize_groups"] += 1
                    break
        else:
            if not need:
                counters["covered_groups"] += 1
                continue
            size = len(pages) if static else len(need)
            benefit = support * cost.saving(size, 0)
            if benefit > 0:
                proposals.append((benefit / size, pages, need))
            else:
                counters["low_gain_groups"] += 1
    chosen = {}
    accepted = []
    for _, pages, need in sorted(proposals, key=lambda v: -v[0]):
        extra = [p for p in need if p not in chosen]
        if extra and len(chosen) + len(extra) <= limit:
            chosen.update(dict.fromkeys(extra))
            accepted.append((pages, tuple(need)))
        elif extra:
            counters["quota_groups"] += 1
    counters["proposed_groups"] += len(accepted)
    return tuple(chosen), accepted


class EqualWarmup(ResidualWarmup):
    """Per-request cursors, shared per-document initial and submitted page counts."""

    def __init__(
        self, plan, budget, period, cost, *, route, prior, stats, output, record
    ):
        if route not in EQUAL or period != 4:
            raise ValueError("invalid equal route")
        super().__init__(
            plan, budget, period, cost, admit=False, stats=stats, output=output
        )
        self.route, self.prior = route, prior
        self.first = self.layers * ((self.n - 36) // 4)
        self.record = record
        self.counts = Counter()
        self.checks = {}
        self.rows = self.ordered.tolist()
        self.record.update(
            prior=prior,
            start=self.remaining(),
            periods=[],
            counts=self.counts,
            history_groups=sum(map(len, self.groups)),
        )
        self.trace = None

    def remaining(self):
        return self.budget.target - len(self.budget.reserved) - self.budget.submitted

    def confirm(self, steps):
        previous = self.due
        super().confirm(steps)
        if previous != self.due:
            allowed = allowance(
                self.budget.initial,
                self.first,
                self.budget.target,
                self.prior,
                steps,
                self.output,
            )
            self.trace = dict(
                step=steps, ceiling=allowed, before=self.remaining(), batches=[]
            )
            self.record["periods"].append(self.trace)

    def candidates_for(self, layer, producer, limit):
        ledger = producer.lease.ledgers[layer]
        seen = {}

        def status(p):
            if p not in seen:
                page = ledger.pages[producer.keys[p]]
                if page.pending or page.reservations or page.readers:
                    seen[p] = "pending"
                elif page.host_ready or page.gpu_ready:
                    seen[p] = "ready"
                else:
                    seen[p] = "missing"
            return seen[p]

        selected, accepted = (), ()
        if layer in self.refresh:
            self.refresh.remove(layer)
            selected, accepted = propose_groups(
                self.route, self.groups[layer], status, self.cost, limit, self.counts
            )
        picked = dict.fromkeys(selected)
        # Bound scans even on a warm prefix. Retry skipped groups next period.
        rank = self.rows[layer]
        start = self.cursor[layer]
        for i in range(start, min(len(rank), start + 4 * limit)):
            if len(picked) >= limit:
                break
            self.cursor[layer] = i + 1
            p = rank[i]
            if (layer, p) not in self.budget.reserved and status(p) == "missing":
                picked[p] = None
        self.counts["lookups"] += len(seen)
        return picked, accepted

    def pump(self, producer, channel):
        if self.trace is None or self.confirmed >= self.output:
            return
        left = self.trace["ceiling"] - self.budget.initial - self.budget.submitted
        if left <= 0:
            self.counts["budget_yields"] += 1
            return
        if not channel.progress() or producer.manager.pending_windows:
            self.counts["busy_yields"] += 1
            return
        start = perf_counter_ns()
        limit = min(left, channel.limit)
        pairs, proposals = [], []
        # Same eight layer stripe for all routes, including the single-page control.
        for _ in range(min(8, self.layers)):
            layer = self.queue[self.turn % self.layers]
            self.turn += 1
            distance = (layer - self.last_layer) % self.layers or self.layers
            if self.layer_us is not None and distance * self.layer_us < self.cost.wait(
                limit
            ):
                self.counts["deadline_skips"] += 1
                continue
            chosen, accepted = self.candidates_for(
                layer, producer, min(16, limit - len(pairs))
            )
            pairs.extend((layer, p) for p in chosen)
            proposals.extend((layer, pages, need) for pages, need in accepted)
            if len(pairs) == limit:
                break
        self.counts["candidate_ns"] += perf_counter_ns() - start
        if not pairs:
            self.counts["empty"] += 1
            return
        start = perf_counter_ns()
        n = channel.submit(producer, pairs)
        self.counts["submit_ns"] += perf_counter_ns() - start
        self.counts["rejected_pages"] += len(pairs) - n
        if not n:
            return
        self.budget.submitted += n
        self.trace["batches"].append(n)
        self.trace["after"] = self.remaining()
        if proposals:
            submitted = {(layer, t.key) for layer, _, t in channel.current[3]}
            for layer, pages, need in proposals:
                if all((layer, producer.keys[p]) in submitted for p in need):
                    self.counts["submitted_groups"] += 1
                    self.checks.setdefault(layer, []).append((pages, need))

    def before_demand(self, producer, layer, actual):
        """Check at the next consumer boundary, before a blocking join or fix-up."""
        rows = self.checks.pop(layer, None)
        if not rows:
            return
        table = producer.lease.ledgers[layer].pages
        for pages, need in rows:
            if all(
                (page := table[producer.keys[p]]).gpu_ready or page.host_ready
                for p in pages
            ):
                self.counts["timely_groups"] += 1
                if any(p in actual for p in need):
                    self.counts["timely_used_groups"] += 1
