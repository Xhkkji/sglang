"""Paired ranking and finite-cache replays. Never read by online prediction."""

import argparse
from collections import Counter, OrderedDict
from pathlib import Path
import numpy as np
from semantic_index import digest, load, write
from semantic_replay import bm, checked, load_index, seed_score
from semantic_demand_replay import stats
from sglang.srt.mem_cache.storage.granulekv.semantic_cost import DemandCost
from sglang.srt.mem_cache.storage.granulekv.semantic_equal import (
    EQUAL,
    allowance,
    propose_groups,
)
from sglang.srt.mem_cache.storage.granulekv.semantic_policy import distinct, percentile
from sglang.srt.mem_cache.storage.granulekv.semantic_reuse import placement


def rank_pages(route, row, groups, status, cost, limit, counts):
    chosen = {}
    # Mimic the 16-page stripe. Only use information available at this cycle.
    if groups and limit:
        picked, _ = propose_groups(route, groups, status, cost, min(limit, 16), counts)
        chosen.update(dict.fromkeys(picked))
    if len(chosen) < limit:
        for p in row:
            if status(p) == "missing":
                chosen[p] = None
                if len(chosen) == limit:
                    break
    return tuple(chosen)


def isolated(rank, groups, mask, cap, cost):
    """Each question starts cold. Give each arm identical credits at each step."""
    totals = {r: Counter() for r in EQUAL}
    misses = {r: np.zeros(mask.shape[:2], int) for r in EQUAL}
    for layer, row in enumerate(rank):
        initial = len(row) // 10
        seen = {r: set(row[:initial]) for r in EQUAL}
        issued = initial
        for t in range(32):
            if t % 4 == 1:
                target = allowance(
                    initial, len(row) * cap // 100, len(row) * cap // 100, False, t, 32
                )
                # Shared feasible allowance. No arm may pad its reads with resident pages.
                q = min(target - issued, min(len(row) - len(h) for h in seen.values()))
                for route, ready in seen.items():
                    picked = rank_pages(
                        route,
                        row,
                        groups[layer],
                        lambda p: "ready" if p in ready else "missing",
                        cost,
                        q,
                        totals[route],
                    )
                    if len(picked) != q:
                        raise ValueError("unequal schedule")
                    ready.update(picked)
                issued += q
            used = set(np.flatnonzero(mask[t, layer, 34:-2]) + 34)
            for r, ready in seen.items():
                misses[r][t, layer] = len(used - ready)
                ready.update(used)
        for c in totals.values():
            c["issued"] += issued
    for r, c in totals.items():
        c.update(stats(misses[r], cost))
        c["eliminated_vs_single"] = int(
            np.count_nonzero((misses["F0"] > 0) & (misses[r] == 0))
        )
        c["added_vs_single"] = int(
            np.count_nonzero((misses["F0"] == 0) & (misses[r] > 0))
        )
    return totals


class Layer:
    def __init__(self):
        self.gpu, self.cpu = OrderedDict(), OrderedDict()

    def access(self, keys, c):
        misses = 0
        for k in keys:
            if k in self.cpu:
                self.cpu[k] = True
                self.cpu.move_to_end(k)
            if k in self.gpu:
                self.gpu.move_to_end(k)
            else:
                misses += int(k not in self.cpu)
                self.gpu[k] = None
        # Evict after protecting this entire working set.
        while len(self.gpu) > 4096 - 64:
            self.gpu.popitem(last=False)
            c["gpu_evicted"] += 1
        return misses

    def issue(self, keys, c):
        for k in keys:
            if k in self.gpu or k in self.cpu:
                continue
            if len(self.cpu) >= 2538:
                _, used = self.cpu.popitem(last=False)
                c["cpu_evicted"] += 1
                c["unused_evicted"] += int(not used)
            self.cpu[k] = False
            c["issued"] += 1


def shared(route, layers, keys, rank, groups, mask, prior, cost):
    """Serial round-robin, 6/4 GiB. Synchronous completion, LRU and fixed tail reserve."""
    totals = Counter()
    misses = np.zeros(mask.shape[:2], int)
    for layer, (cache, row) in enumerate(zip(layers, rank, strict=True)):
        n = len(row)
        start = n // 10
        cache.access(keys[:34] + keys[-2:], totals)
        if prior == 0:
            cache.issue([keys[p] for p in row[:start]], totals)
        active = prior in (0, 1) and not (route == "eager" and prior)
        if not active:
            totals["no_allowance_layers"] += 1
        consumed = n // 4 if prior else start
        for t in range(32):
            if active and t % 4 == 1:
                target = allowance(start, n // 4, n // 2, prior, t, 32)
                if route == "eager":
                    target = n // 2

                def status(p):
                    return (
                        "ready"
                        if keys[p] in cache.gpu or keys[p] in cache.cpu
                        else "missing"
                    )

                picked = rank_pages(
                    "F0" if route == "eager" else route,
                    row,
                    groups[layer],
                    status,
                    cost,
                    target - consumed,
                    totals,
                )
                cache.issue([keys[p] for p in picked], totals)
                consumed += len(picked)
            misses[t, layer] = cache.access(
                [keys[i] for i in np.flatnonzero(mask[t, layer])], totals
            )
    totals.update(stats(misses, cost))
    return totals


def run(trace, index, calibration, data):
    protocol = load(calibration / "replay/protocol.json")
    if protocol["original"] != digest(trace / "cohort.json") or protocol[
        "calibration"
    ] != digest(calibration / "cost.json"):
        raise ValueError("unpaired inputs")
    cohort = load(trace / "cohort.json")
    cost = DemandCost.calibrated(load(calibration / "cost.json"))
    docs = load(data / "prefixes.json")
    trie, inputs, totals, rows = {}, {}, {}, []
    for doc in range(12):
        folder = index / str(doc)
        info = load_index(folder)
        if (
            docs[doc]["document"] != info["document"]
            or docs[doc]["sha256"] != info["prefix"]
        ):
            raise ValueError("wrong prefix")
        ids = docs[doc]["ids"]
        keys = []
        parent = -1
        for offset in range(0, len(ids), 16):
            parent = trie.setdefault(
                (parent, tuple(ids[offset : offset + 16])), len(trie)
            )
            keys.append(parent)
        inputs[doc] = (
            info,
            keys,
            np.stack([percentile(x) for x in np.load(folder / "history.npy")]),
            np.stack(
                [
                    percentile(x)
                    for x in np.load(folder / "clusters-32.npz")["similarity"]
                ]
            ),
            load(folder / "pieces.json"),
            [],
        )
    banks = {r: [Layer() for _ in range(48)] for r in (*EQUAL, "eager")}
    for seq in range(8):
        for doc, (info, keys, hist, sim, pieces, states) in inputs.items():
            i = doc * 8 + seq
            q = cohort[i]
            if q["document"] != info["document"]:
                raise ValueError("incorrect order")
            n = info["pages"]
            mask, _ = checked(trace, i, n)
            plan = placement(
                hist,
                seed_score(hist, sim, bm(pieces, q["question"], n)),
                states,
                0.10,
                4,
                cost,
                residual=True,
                common_seed=True,
            )
            r = plan.rankings
            rank = r[(r >= 34) & (r < n - 2)].reshape(len(r), -1).tolist()
            groups = [
                [(pages.tolist(), support) for pages, support in layer]
                for layer in plan.groups
            ]
            results = {
                str(cap): isolated(rank, groups, mask, cap, cost) for cap in (25, 50)
            }
            results["shared"] = {
                a: shared(a, b, keys, rank, groups, mask, seq, cost)
                for a, b in banks.items()
            }
            for exp, samples in results.items():
                for name, values in samples.items():
                    for part in ("first" if not seq else "later", "all"):
                        totals.setdefault(f"{exp}/{part}/{name}", Counter()).update(
                            values
                        )
            rows.append(dict(doc=doc, seq=seq, results=results))
            mask[:, :, :2] = False
            mask[0, :, -2:] = False
            states.append(distinct(mask))
        print("pass", seq, flush=True)
    return dict(rows=rows, totals=totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("trace", "index", "calibration", "data", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    write(a.output, run(a.trace, a.index, a.calibration, a.data))
