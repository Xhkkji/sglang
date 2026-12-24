"""Only installed by the standalone TP experiment. No daemon or model changes."""

import json
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from semantic_index import load
from sglang.srt.mem_cache.storage.granulekv.semantic_cost import DemandCost
from sglang.srt.mem_cache.storage.granulekv.semantic_reuse import placement
from sglang.srt.mem_cache.storage.granulekv.semantic_warmup import (
    ROUTES,
    PrefixBudget,
    Warmup,
)
from sglang.srt.mem_cache.storage.granulekv.sparse_background import SparseBackground


def config():
    policy = os.getenv("GKV_DEMAND_POLICY", "")
    if not policy:
        return None
    if policy not in {f"P{i}" for i in range(7)}:
        raise ValueError("invalid frozen policy")
    return {
        "policy": int(policy[1]),
        "cost": DemandCost.calibrated(load(Path(os.environ["GKV_DEMAND_COST"]))),
        "batch": int(os.getenv("GKV_DEMAND_BATCH", "128")),
        "period": int(os.getenv("GKV_DEMAND_PERIOD", "4")),
    }


def proxy_plan(index, ratio, settings, *, residual=False):
    order = np.load(index / "history.npy")
    seed = np.load(index / "semantic.npy")
    _layers, n = order.shape

    def score(rank):
        return (1 - np.argsort(rank, axis=1) / (n - 1)).astype(np.float32)

    # Prompt-only Q as a proxy. No generated trace or held-out labels.
    groups = (
        np.unpackbits(np.load(index / "groups.npy"), axis=2, count=n)
        .transpose(1, 0, 2)
        .astype(bool)
    )
    return placement(
        score(order),
        score(seed),
        [groups],
        ratio,
        settings["policy"],
        settings["cost"],
        residual=residual,
    )


class Experiment:
    def __init__(self, settings, root, stats):
        self.settings = settings
        self.root = root
        self.stats = stats
        self.budgets = {}
        self.channel = None
        self.events = []
        self.serial = 0
        self.active = []
        self.mode = None

    def reset(self, state, rank, *, retained=False):
        if self.channel is not None and self.channel.current is not None:
            raise RuntimeError("warmup still active at reset")
        self.serial += 1
        if not retained:
            self.budgets.clear()
        self.revisit = None
        self.events.clear()
        self.active.clear()
        self.channel = SparseBackground(self.settings["batch"])
        self.state = state
        self.rank = rank
        self.mode = state.get("mode", "32")

    def attach(self, prefetch, plan, lease):
        name = self.state["name"]
        if name not in ("D3", "D4", "D5"):
            prefetch.partial = plan
            return
        layers, n = plan.rankings.shape
        start, end = ROUTES[name]
        budget = self.budgets.setdefault(
            lease,
            PrefixBudget(
                layers * ((n - 36) * start // 100), layers * ((n - 36) * end // 100)
            ),
        )
        prefetch.manager.semantic_background = self.channel
        route = self.state.get("route")
        pool = getattr(prefetch.manager, "history", None)
        if pool is not None:
            pool.revisit = None
        if route in ("E1", "E2", "E3"):
            from sglang.srt.mem_cache.storage.granulekv.semantic_residual import (
                ResidualWarmup,
                Revisit,
            )

            if name != "D4" or pool is None:
                raise ValueError("residual placement needs bounded D4")
            if route == "E3":
                if self.revisit is None:
                    self.revisit = Revisit()
                self.revisit.visit(lease, prefetch.keys, n, pool.limit)
                pool.revisit = self.revisit
            prefetch.partial = ResidualWarmup(
                plan,
                budget,
                self.settings["period"],
                self.settings["cost"],
                admit=route != "E1",
                stats=self.stats,
                output=self.state.get("n", 32),
            )
        else:
            prefetch.partial = Warmup(plan, name, budget, self.settings["period"])

    def record(self, phase, reads, submit, start):
        self.active[:] = [f for f in self.active if not f.done()]
        entry = {
            "sample": self.serial,
            "rank": self.rank,
            "mode": self.mode,
            "tp": 2,
            "phase": phase,
            "pages": len(reads),
            "layer": reads[0].layer,
            "submit_us": submit / 1e3,
            "overlap": bool(self.active),
            "start_ns": start,
            "arm": self.state.get("route", self.state["name"]),
        }
        self.events.append(entry)
        return entry

    def status(self):
        if self.channel.current is not None or self.channel.failed:
            raise RuntimeError("unresolved speculation at idle")
        for k, v in self.channel.stats.items():
            self.stats["background_" + k] = v
        if self.events:
            path = self.root / f"demand-{self.serial}-{self.rank}.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in self.events))

    def install(self):
        from sglang.srt.mem_cache.storage.granulekv.multigpu.tp import TPCoordinator
        from sglang.srt.mem_cache.storage.granulekv.sparse_mix_policy import (
            VllmMixPrefetch,
        )

        prepare = TPCoordinator.prepare_decode
        observe = VllmMixPrefetch.observe
        if os.environ.get("GKV_SERIAL_CHECK") or os.getenv("GKV_LIMIT_DIAG"):
            import semantic_demand_numeric

            semantic_demand_numeric.install(self)
        experiment = self

        def decode(coordinator, batch):
            result = prepare(coordinator, batch)
            for req in batch.reqs:
                session = coordinator.sessions.get(req.rid)
                if session is None or not isinstance(session.prefetch.partial, Warmup):
                    continue
                t = perf_counter_ns()
                # Under overlap the host output list can lag forward by a step.
                session.prefetch.partial.confirm(len(req.output_ids))
                if session.state.step <= experiment.state.get("n", 32):
                    session.prefetch.partial.pump(session.prefetch, experiment.channel)
                experiment.stats["feedback_ns"] += perf_counter_ns() - t
            return result

        def feedback(prefetch, layer, actual):
            observe(prefetch, layer, actual)
            plan = prefetch.partial
            if not isinstance(plan, Warmup):
                return
            step = prefetch.request.step
            if step > experiment.state.get("n", 32):
                return
            start = perf_counter_ns()
            plan.observed(step, layer, actual.history)
            if step > 1 and layer % prefetch.config.window_layers == 0:
                plan.pump(prefetch, experiment.channel)
            experiment.stats["feedback_ns"] += perf_counter_ns() - start

        TPCoordinator.prepare_decode = decode
        VllmMixPrefetch.observe = feedback
