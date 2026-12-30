"""Opt-in single-session W3 lookahead. No ownership or CQ outside the engine."""

from time import perf_counter_ns as clock

import numpy as np

from agent_residual import allowance, past_groups, pick, signals
from agent_signal import heads
from sglang.srt.mem_cache.storage.granulekv.bounded_cache import safe


def merge(x, group):
    import torch

    both = torch.empty((2 * x.shape[0], *x.shape[1:]), device=x.device, dtype=x.dtype)
    torch.distributed.all_gather_into_tensor(both, x.contiguous(), group=group)
    return both.cpu().numpy()


def deadline_room(ledger, limit, urgent):
    # No speculative eviction. Keep the worst-case admitted working set available.
    return max(0, len(ledger.free) - limit) if urgent else 0


class Rolling:
    """One independent participant per rank. Shared scores, local leases."""

    def __init__(self, admission):
        self.a = admission
        self.stats = admission.stats
        self.mode = admission.study.rolling
        self.output = admission.study.output
        self.budgets = {}
        self.tail = {}
        self.head = {}
        self.groups = {}
        self.issued = {}
        self.active = None
        self.reserved = {}
        self.last = None
        self.cost = admission.study.cost
        self.scores = {}
        self.gate = None
        t = clock()
        for layer, order in enumerate(admission.rankings):
            score = np.empty(admission.base, np.float32)
            score[order] = (
                np.arange(admission.base, 0, -1, dtype=np.float32) / admission.base
            )
            self.scores[layer] = score
            self.groups[layer] = past_groups(
                admission.study.past.get((admission.sid, layer), ()), admission.base
            )
        self.stats["setup_ns"] += clock() - t

    def initial(self, layer, available, limit):
        if layer in self.budgets:
            raise RuntimeError("rolling budget allocated twice")
        budget = allowance(available, limit, self.output, "P4")
        self.budgets[layer] = budget
        self.stats["rolling_allowance"] += sum(budget[1:])
        return budget[0]

    def record(self, original, s, layer, query):
        import torch
        from agent_access import tail_queries

        step = s.state.step
        if step > self.output:
            return original(s, layer, query)
        if step > 1 and layer == 0:
            self.issue(s, 0)

        def observer(scores, ranked, start):
            page, score = heads(scores, ranked, start)
            self.gate = torch.stack((page.float(), score), dim=-1)

        if getattr(s.selector, "rank_observer", None) is not None:
            raise RuntimeError("nested rolling selector")
        s.selector.rank_observer = observer
        try:
            result = original(s, layer, query)
        finally:
            del s.selector.rank_observer
        t = clock()
        if self.gate is None or self.gate.shape != (20, 64, 2):
            raise RuntimeError("W3 requires TP2 14B head data")
        group = s.selector.context.group.device_group
        both = merge(self.gate, group)
        self.gate = None
        self.head[step, layer] = (both[..., 0].astype(np.int32), both[..., 1])
        if step == 1:
            mask = tail_queries(
                query, s.summaries[layer, : self.a.base], s.selector.config
            ).to(torch.uint8)
            torch.distributed.all_reduce(
                mask, op=torch.distributed.ReduceOp.MAX, group=group
            )
            self.tail[layer] = mask.sum(dim=0).cpu().numpy()
        self.stats["signal_ns"] += clock() - t
        return result

    def update(self, name, sample):
        self.cost[name] = 0.8 * self.cost.get(name, sample) + 0.2 * sample

    def release(self):
        for ledger, reservation in self.reserved.values():
            ledger.release_working_set(reservation)
        self.reserved.clear()

    def progress(self, wait=False):
        if self.active is None:
            return True
        mixed, group, started = self.active
        t = clock()
        complete = mixed.progress(group, wait=wait)
        if complete:
            self.update("io", getattr(group.future, "w3_end", clock()) - started)
            self.release()
            self.active = None
            self.stats["rolling_completed"] += 1
        self.stats["rolling_progress_ns"] += clock() - t
        return complete

    def consume(self, s, layer, actual):
        step = s.state.step
        if step <= 1 or step > self.output:
            return
        now = clock()
        if layer and self.last is not None:
            self.update("layer", now - self.last)
        self.last = now
        hits = self.issued.get((step, layer), set()).intersection(actual.history)
        self.stats["rolling_hit"] += len(hits)
        if self.progress() or not hits:
            self.stats["rolling_ready"] += len(hits)
            return
        ledger = s.resources.gpu.ledgers[layer]
        pending = [ledger.pages[self.a.lease.keys[p]].pending for p in hits]
        waiting = [ticket for ticket in pending if ticket is not None]
        self.stats["rolling_ready"] += len(hits) - len(waiting)
        if not waiting:
            return
        mixed, group, _ = self.active
        if any(ticket.dependency is not group.dependency for ticket in waiting):
            raise RuntimeError("unexpected rolling transfer owner")
        t = clock()
        if all(ticket.gpu_slot is not None for ticket in waiting):
            mixed.wait_gpu(group)
            self.release()
        else:
            self.progress(wait=True)
        self.stats["rolling_joins"] += 1
        self.stats["rolling_join_ns"] += clock() - t

    def prepared(self, s, layer, row):
        step = s.state.step
        if step < 2 or step > self.output:
            return
        waits = row.get("waits", {})
        if "h2d_wait_ns" in waits:
            self.update("h2d", waits["h2d_wait_ns"])
        if layer == 47:
            self.progress(wait=True)
        elif layer % 2 or self.mode == "serial":
            self.issue(s, layer + 1)

    def candidates(self, s, layer):
        step = s.state.step
        n = self.a.base
        ledger = s.resources.gpu.ledgers[layer]
        anchor = layer // 2 * 2
        source = self.head[step, anchor - 1] if anchor else None
        score = signals(
            self.scores[layer],
            self.tail[layer],
            self.head[step - 1, layer],
            self.head.get((step - 2, layer)),
            source,
        )["P4"]
        mask = np.zeros(n, bool)
        pending = []
        for key, i in self.a.index.items():
            page = ledger.pages[key]
            if page.pending:
                pending.append(i)
            elif page.gpu_slot is None and page.host_slot is None and safe(page):
                mask[i] = True
        return pick(
            score, mask, self.budgets[layer][step - 1], self.groups[layer], pending
        )

    def issue(self, s, start):
        if not self.progress():
            self.stats["rolling_busy"] += 1
            return
        t = clock()
        step = s.state.step
        width = 1 if self.mode == "serial" else 2
        reads = []
        host = []
        for layer in range(start, start + width):
            selected = self.candidates(s, layer)
            ledger = s.resources.gpu.ledgers[layer]
            admission = s.resources.manager.admission
            limit = admission.config.working_set_bound(
                admission.query_heads, admission.max_query_tokens
            )
            deadline = (layer - start + int(start > 0)) * self.cost.get("layer", 0)
            estimate = self.cost.get("io", 0) + self.cost.get("h2d", 0)
            room = deadline_room(
                ledger, limit, self.mode == "deadline" and estimate > deadline
            )
            direct = []
            chosen = set()
            for i in selected:
                key = self.a.lease.keys[i]
                page = ledger.pages[key]
                if (
                    key.private_owner is not None
                    or s.state.owner not in page.owners
                    or page.valid_tokens != 16
                    or not safe(page)
                    or page.host_slot is not None
                    or page.gpu_slot is not None
                ):
                    raise RuntimeError("stale rolling candidate")
                if len(direct) < room:
                    direct.append(key)
                elif ledger.history.bind(key):
                    host.append((layer, key))
                else:
                    continue
                reads.append((layer, key))
                chosen.add(i)
            if direct:
                self.reserved[layer] = (ledger, ledger.reserve_working_set(direct))
            self.issued[step, layer] = chosen
        self.stats["rolling_plan_ns"] += clock() - t
        if not reads:
            return
        if len(reads) > 128 or s.prefetch.partial is not self.a:
            raise RuntimeError("bad rolling window")
        t = clock()
        mixed = s.mixed_transport
        group = mixed.submit(
            reads,
            s.resources.rid,
            speculative=True,
            host_only=host,
            dependency=object(),
        )
        self.active = (mixed, group, t)
        if group.future is None or len(group.io_tickets) != len(reads):
            raise RuntimeError("rolling classification changed")
        group.future.add_done_callback(lambda f: setattr(f, "w3_end", clock()))
        self.stats.update(
            rolling_submissions=1,
            rolling_cpu=len(host),
            rolling_gpu=len(reads) - len(host),
            rolling_submit_ns=clock() - t,
        )

    def finish(self):
        if (
            self.active
            or self.reserved
            or self.stats["rolling_completed"] != self.stats["rolling_submissions"]
        ):
            raise RuntimeError("rolling tickets outlived a forward")
