"""Causal serial warm-cache sensitivity study. Timestamps are frozen, not a latency forecast."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from semantic_index import digest, load, write
from semantic_replay import bm, checked, first_use, load_index, positions, seed_score
from sglang.srt.mem_cache.storage.granulekv.semantic_cost import DemandCost
from sglang.srt.mem_cache.storage.granulekv.semantic_policy import distinct, percentile
from sglang.srt.mem_cache.storage.granulekv.semantic_reuse import placement
from sglang.srt.mem_cache.storage.granulekv.semantic_warmup import (
    ROUTES,
    PrefixBudget,
    Warmup,
)


class Channel:
    """One background batch with a hypothetical completion clock."""

    def __init__(self, host, gpu, limit, latency_us):
        self.host, self.gpu = host, gpu
        self.limit = limit
        self.delay = latency_us * 1000
        self.now = 0
        self.pending = None
        self.stats = Counter()

    def progress(self):
        if self.pending is not None:
            if self.now < self.end:
                return False
            self.host[self.pending] = True
            self.pending = None
        return True

    def submit(self, _, candidates):
        pairs = [
            (l, p) for l, p in candidates if not self.gpu[l, p] and not self.host[l, p]
        ]
        if pairs:
            self.stats["background_batches"] += 1
            self.stats["background_pages"] += len(pairs)
            self.pending = tuple(zip(*pairs))
            self.end = self.now + self.delay
        return len(pairs)

    def demand(self, layer, idx, at):
        self.now = at
        if not self.progress():
            layers, pages = self.pending
            if any(l == layer and p in idx for l, p in zip(layers, pages)):
                self.stats["joins"] += 1
                self.stats["join_us"] += (self.end - at) / 1e3
                self.now = self.end
                self.progress()
        return int((~self.host[layer, idx]).sum())


def document(trace, index, doc, cost, winner, limit=128, period=4):
    folder = index / str(doc)
    info = load_index(folder)
    hist = np.stack([percentile(x) for x in np.load(folder / "history.npy")])
    sim = np.stack(
        [percentile(x) for x in np.load(folder / "clusters-32.npz")["similarity"]]
    )
    pieces = load(folder / "pieces.json")
    layers, n = hist.shape
    idx = positions(n)
    # In the original doc-major 96-question capture only unrelated, older
    # documents can be evicted. Verify this reduction against every observed layer.
    if n + 64 > 4096:
        raise ValueError("use LRU replay for larger histories")
    gpu = np.ones_like(hist, bool)
    gpu[:, idx] = False
    host = {name: np.zeros_like(gpu) for name in ROUTES}
    budgets = {
        name: PrefixBudget(len(idx) * a // 100 * layers, len(idx) * b // 100 * layers)
        for name, (a, b) in ROUTES.items()
    }
    states = []
    out = []
    for j, q in enumerate(load(trace / "cohort.json")[doc * 8 : doc * 8 + 8]):
        if q["document"] != info["document"]:
            raise ValueError("stale trace")
        i = 8 * doc + j
        actual, _ = checked(trace, i, n)
        with np.load(trace / f"sem-{i}-0.npz") as z:
            counts = z["counts"].reshape(-1, layers, 8)
            all_steps = (
                np.unpackbits(z["actual"], axis=1)[:, :n]
                .reshape(-1, layers, n)
                .astype(bool)
            )
        fresh = first_use(all_steps) & ~gpu
        if not np.array_equal(fresh.sum(2), counts[:, :, 4]):
            raise ValueError("unmodeled eviction or rolling read")
        seed = seed_score(hist, sim, bm(pieces, q["question"], n))
        plans = {}
        for name, (start, end) in ROUTES.items():
            cache = host[name]
            current = gpu.copy()
            t = Counter()
            dynamic = start != end
            warm = None
            channel = Channel(cache, current, limit, cost.wait(limit))
            if name == "D0":
                t["initial"] = int((~cache & ~current).sum())
                cache[:] = True
            else:
                key = (start, 0 if name == "D1" else winner)
                if key not in plans:
                    plans[key] = placement(
                        hist, seed, states, start / 100, key[1], cost
                    )
                plan = plans[key]
                if dynamic:
                    warm = Warmup(plan, name, budgets[name], period)
                for l in range(layers):
                    pages = list((warm or plan).cpu_pages(l, idx))
                    new = np.asarray(pages, dtype=int)
                    new = new[~cache[l, new] & ~current[l, new]]
                    cache[l, new] = True
                    t["initial"] += len(new)
            for step in range(len(all_steps)):
                if dynamic and step < 32:
                    warm.confirm(max(0, step - 1))
                    channel.now = counts[step, 0, 6]
                    warm.pump(None, channel)
                for l in range(layers):
                    when = counts[step, l, 6]
                    missing = np.flatnonzero(fresh[step, l])
                    misses = channel.demand(l, missing, when)
                    current[l, missing] = True
                    if step >= 32:
                        t["discarded"] += misses
                        continue
                    t["pages"] += misses
                    t["h2d"] += len(missing) - misses
                    t["batches"] += int(misses > 0)
                    t["small"] += int(0 < misses <= 4)
                    t["estimated_us"] += cost.wait(misses)
                    if dynamic:
                        warm.observed(step + 1, l, np.flatnonzero(actual[step, l]))
                        if not l % 4:
                            warm.pump(None, channel)
            channel.now = float("inf")
            channel.progress()
            t.update(channel.stats)
            out.append(dict(group=q["group"], doc=doc, seq=j, route=name, **t))
        gpu |= all_steps.any(0)
        actual[:, :, :2] = False
        actual[0, :, -2:] = False
        states.append(distinct(actual))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("trace", "index", "cost", "replay", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--warm-batch", type=int, choices=(32, 128, 512), default=128)
    p.add_argument("--warm-period", type=int, choices=(1, 4, 8), default=4)
    p.add_argument("--docs", type=int, nargs="+", default=list(range(12)))
    a = p.parse_args()
    protocol = load(a.replay / "protocol.json")
    if (
        digest(a.cost) != protocol["calibration"]
        or digest(a.trace / "cohort.json") != protocol["original"]
    ):
        raise ValueError("mismatched data")
    cost = DemandCost.calibrated(load(a.cost))
    winner = int(load(a.replay / "frozen.json")["winner"][1])
    rows = []
    summary = {}
    for doc in a.docs:
        for r in document(
            a.trace, a.index, doc, cost, winner, a.warm_batch, a.warm_period
        ):
            key = r["group"] + ("/later/" if r["seq"] else "/first/") + r["route"]
            summary.setdefault(key, Counter()).update(
                {
                    k: v
                    for k, v in r.items()
                    if k not in ("group", "doc", "seq", "route")
                }
            )
            rows.append(r)
        write(
            a.out,
            {
                "batch": a.warm_batch,
                "period": a.warm_period,
                "summary": summary,
                "records": rows,
            },
        )
        print(doc, flush=True)
