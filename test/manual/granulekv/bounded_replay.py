"""Capacity-only serial counterfactuals. Times and prefetch accuracy require hardware."""

import argparse
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np

from semantic_demand_state import validate
from semantic_index import load, write


class DemandCache:
    def __init__(self, gpu, host, stats):
        self.gpu, self.cpu = OrderedDict(), OrderedDict()
        self.evicted = set()
        self.seen = set()
        self.gcap, self.ccap, self.stats = gpu, host, stats

    def access(self, keys, tail, initial=False):
        needed = set(keys)
        if tail + len(needed) > self.gcap:
            raise ValueError("unserviceable working set")
        c = self.stats
        misses = 0
        for key in keys:
            if key in self.gpu:
                self.gpu.move_to_end(key)
                if key in self.cpu:
                    self.cpu.move_to_end(key)
                continue
            while len(self.gpu) + tail >= self.gcap:
                victim = next(k for k in self.gpu if k not in needed)
                del self.gpu[victim]
                c["gpu_evictions"] += 1
            self.gpu[key] = True
            if key in self.cpu:
                c["h2d"] += 1
                self.cpu.move_to_end(key)
                continue
            misses += 1
            c[
                "after_cpu_eviction"
                if key in self.evicted
                else "gpu_only_reload"
                if key in self.seen
                else "first"
            ] += 1
            c["predicted_ssd" if initial else "demand_ssd"] += 1
            self.seen.add(key)
            self.evicted.discard(key)
            if not initial and self.ccap:
                if len(self.cpu) >= self.ccap:
                    k, _ = self.cpu.popitem(last=False)
                    self.evicted.add(k)
                    c["cpu_evictions"] += 1
                self.cpu[key] = True
                c["d2h"] += 1
        if not initial:
            c["nonempty_layers"] += int(misses > 0)


def replay(trace, data):
    result = {"original": validate(trace, data)}
    docs = load(data / "prefixes.json")
    batches = []
    for g, h in ((6, 16), (6, 8), (6, 4), (4, 4), (4, 2)):
        c = Counter()
        result[f"{g}/{h}"] = c
        batches.append(
            [DemandCache(g * 2048 // 3, h * 2048 // 3 - 192, c) for _ in range(48)]
        )
    trie = {}
    for i in range(96):
        doc = i % 12
        seq = i // 12
        ids = docs[doc]["ids"]
        parent = -1
        keys = []
        for start in range(0, len(ids), 16):
            parent = trie.setdefault(
                (parent, tuple(ids[start : start + 16])), len(trie)
            )
            keys.append(parent)
        n = len(keys)
        first = keys[:34] + keys[-2:]
        with np.load(trace / f"sem-{doc * 8 + seq}-0.npz") as z:
            counts = z["counts"]
            masks = np.unpackbits(z["actual"], axis=1)
        for layers in batches:
            for cache in layers:
                cache.access(first, 0, True)
        for row, mask in zip(counts, masks, strict=True):
            l, h, q = map(int, row[:3])
            pages = [keys[x] for x in np.flatnonzero(mask[:n])]
            for layers in batches:
                layers[l].access(pages, (h + q + 15) // 16 - n)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("trace", "data", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    write(a.output, replay(a.trace, a.data))
