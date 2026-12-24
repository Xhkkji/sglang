"""Same-byte causal ranking ablation on paired masks. No device timing predictions."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from semantic_demand_oracle import optimum
from semantic_demand_replay import stats
from semantic_index import digest, load, write
from semantic_replay import bm, checked, first_use, load_index, positions, seed_score
from sglang.srt.mem_cache.storage.granulekv.semantic_cost import DemandCost
from sglang.srt.mem_cache.storage.granulekv.semantic_policy import distinct, percentile
from sglang.srt.mem_cache.storage.granulekv.semantic_residual import residual_order
from sglang.srt.mem_cache.storage.granulekv.semantic_reuse import placement


def replay(hist, seed, states, actual, cost):
    # Isolate logical ranking under the same 25% cap (10% before Extend).
    # Every 4 steps all arms skip already served pages. No eviction, queue or timing.
    layers, n = hist.shape
    idx = positions(n)
    fresh = first_use(actual[:, :, idx])
    sizes = fresh.sum(2)
    result = {"oracle": Counter(), "direct": stats(sizes, cost)}
    for row in sizes.T:
        result["oracle"].update(optimum(row, len(idx) // 4, cost))
    for name, policy in (("single", 2), ("static", 4), ("residual", 4)):
        plan = placement(
            hist, seed, states, 0.25, policy, cost, residual=name == "residual"
        )
        order = plan.rankings[(plan.rankings >= 34) & (plan.rankings < n - 2)].reshape(
            layers, -1
        )
        missed = sizes.copy()
        extra = Counter()
        for layer, rank in enumerate(order):
            groups = (
                [(a.tolist(), k) for a, k in plan.groups[layer]]
                if name == "residual"
                else []
            )
            ready = np.zeros(n, bool)
            issued = 0
            for t in range(0, 32, 4):
                target = len(idx) * (28 + 6 * t // 4) // 280
                quota = min(target - issued, int((~ready[idx]).sum()))
                if quota:
                    if groups and t:
                        chosen = residual_order(
                            groups,
                            lambda p: "ready" if ready[p] else "missing",
                            cost,
                            quota,
                            extra,
                        )
                        ready[list(chosen)] = True
                        quota -= len(chosen)
                        issued += len(chosen)
                    rest = rank[~ready[rank]][:quota]
                    ready[rest] = True
                    issued += len(rest)
                used = fresh[t : t + 4, layer]
                missed[t : t + 4, layer] = (used & ~ready[idx]).sum(1)
                ready[idx[used.any(0)]] = True
            extra["issued"] += issued
        extra.update(stats(missed, cost))
        extra["eliminated"] = int(np.count_nonzero(sizes)) - extra["batches"]
        result[name] = extra
    if len({result[k]["issued"] for k in ("single", "static", "residual")}) != 1:
        raise RuntimeError("different physical budgets")
    return result


def run(trace, index, calibration):
    protocol = load(calibration / "replay/protocol.json")
    if protocol["original"] != digest(trace / "cohort.json") or protocol[
        "calibration"
    ] != digest(calibration / "cost.json"):
        raise ValueError("mismatched trace or cost")
    cohort = load(trace / "cohort.json")
    cost = DemandCost.calibrated(load(calibration / "cost.json"))
    totals, rows = {}, []
    for doc in range(12):
        folder = index / str(doc)
        info = load_index(folder)
        hist = np.stack([percentile(x) for x in np.load(folder / "history.npy")])
        sim = np.stack(
            [percentile(x) for x in np.load(folder / "clusters-32.npz")["similarity"]]
        )
        pieces = load(folder / "pieces.json")
        states = []
        for j in range(8):
            i = doc * 8 + j
            q = cohort[i]
            if q["document"] != info["document"]:
                raise ValueError("wrong document")
            actual, _ = checked(trace, i, info["pages"])
            seed = seed_score(hist, sim, bm(pieces, q["question"], info["pages"]))
            result = replay(hist, seed, states, actual, cost)
            for name, report in result.items():
                for part in ("later" if j else "first", "all"):
                    totals.setdefault(part + "/" + name, Counter()).update(report)
            rows.append(dict(doc=doc, seq=j, metrics=result))
            actual[:, :, :2] = False
            actual[0, :, -2:] = False
            states.append(distinct(actual))
        print("finished", doc, flush=True)
    return dict(totals=totals, rows=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("trace", "index", "calibration", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    write(a.output, run(a.trace, a.index, a.calibration))
