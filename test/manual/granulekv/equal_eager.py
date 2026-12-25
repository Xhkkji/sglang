"""Isolation control for E1 background group priority on the same frozen P4 initial set."""

from collections import Counter
from pathlib import Path
import argparse
import numpy as np

from semantic_index import load, write, digest
from semantic_replay import checked, load_index, bm, seed_score
from sglang.srt.mem_cache.storage.granulekv.semantic_cost import DemandCost
from sglang.srt.mem_cache.storage.granulekv.semantic_policy import distinct, percentile
from sglang.srt.mem_cache.storage.granulekv.semantic_reuse import placement
from sglang.srt.mem_cache.storage.granulekv.semantic_residual import residual_order


def compare(plan, actual, cost):
    layers, n = plan.rankings.shape
    rank = plan.rankings
    rank = rank[(rank >= 34) & (rank < n - 2)].reshape(layers, -1).tolist()
    # Interleave layer stripes, one 128-page opportunity per four-layer window.
    totals = {}
    for name in ("E0", "E1"):
        stats = Counter()
        gpu = np.zeros((layers, n), bool)
        gpu[:, :34] = gpu[:, -2:] = True
        ready = gpu.copy()
        cursor = list(plan.quotas)
        for layer, row in enumerate(rank):
            ready[layer, row[: cursor[layer]]] = True
        issued = sum(cursor)
        cap = layers * ((n - 36) // 2)
        groups = [[(p.tolist(), cnt) for p, cnt in layer] for layer in plan.groups]
        queue = list(range(layers))
        pressure = np.zeros(layers, int)
        for step, mask in enumerate(actual):
            if step % 4 == 1:
                queue = sorted(queue, key=lambda k: (-pressure[k], k))
                turn = 0
                fresh = set(queue)
                pressure.fill(0)
            for layer, selected in enumerate(mask):
                if step and not layer % 4 and issued < cap:
                    left = min(128, cap - issued)
                    for _ in range(8):
                        k = queue[turn % layers]
                        turn += 1

                        def status(p):
                            return "ready" if ready[k, p] else "missing"

                        chosen = ()
                        if k in fresh and name == "E1":
                            fresh.remove(k)
                            chosen = residual_order(
                                groups[k], status, cost, left, stats
                            )
                            ready[k, list(chosen)] = True
                        room = min(left, max(16, len(chosen))) - len(chosen)
                        used = len(chosen)
                        stop = min(len(rank[k]), cursor[k] + 4 * room)
                        while room and cursor[k] < stop:
                            p = rank[k][cursor[k]]
                            cursor[k] += 1
                            if not ready[k, p]:
                                ready[k, p] = True
                                room -= 1
                                used += 1
                        issued += used
                        left -= used
                        if not left:
                            break
                misses = int((selected & ~ready[layer]).sum())
                stats["pages"] += misses
                stats["batches"] += int(bool(misses))
                ready[layer] |= selected
                pressure[layer] += int(selected[34:-2].sum())
        stats["issued"] = issued
        totals[name] = stats
    return totals


def run(trace, index, calibration):
    protocol = load(calibration / "replay/protocol.json")
    if protocol["original"] != digest(trace / "cohort.json") or protocol[
        "calibration"
    ] != digest(calibration / "cost.json"):
        raise ValueError("different trace or calibration")
    cohort = load(trace / "cohort.json")
    cost = DemandCost.calibrated(load(calibration / "cost.json"))
    rows = []
    totals = {"E0": Counter(), "E1": Counter()}
    for doc in range(12):
        folder = index / str(doc)
        info = load_index(folder)
        h = np.stack([percentile(x) for x in np.load(folder / "history.npy")])
        sim = np.stack(
            [percentile(x) for x in np.load(folder / "clusters-32.npz")["similarity"]]
        )
        pieces = load(folder / "pieces.json")
        states = []
        for seq in range(8):
            i = doc * 8 + seq
            q = cohort[i]
            if q["document"] != info["document"]:
                raise ValueError("wrong document")
            actual, _ = checked(trace, i, info["pages"])
            p = placement(
                h,
                seed_score(h, sim, bm(pieces, q["question"], info["pages"])),
                states,
                0.1,
                4,
                cost,
                residual=True,
            )
            result = compare(p, actual, cost)
            for name, c in result.items():
                totals[name].update(c)
            rows.append(dict(doc=doc, seq=seq, results=result))
            actual[:, :, :2] = False
            actual[0, :, -2:] = False
            states.append(distinct(actual))
        print(doc, flush=True)
    return dict(rows=rows, totals=totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("trace", "index", "calibration", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    write(a.output, run(a.trace, a.index, a.calibration))
