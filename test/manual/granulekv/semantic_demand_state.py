"""Per-rank residency replay for serial LooGLE traces and exported predictions."""

import argparse
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np
from semantic_index import load, write


class Residency:
    """Only immutable pages participate. Private tail space is reserved separately."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.gpu = OrderedDict()
        self.host = set()
        self.pending = {}
        self.pins = Counter()
        self.stats = Counter()

    def preheat(self, pages, ready_at):
        for key in pages:
            if key not in self.gpu and key not in self.host and key not in self.pending:
                self.pending[key] = ready_at
                self.stats["background"] += 1

    def progress(self, now):
        for key in [k for k, t in self.pending.items() if t <= now]:
            self.host.add(key)
            del self.pending[key]

    def access(self, keys, now, *, phase="demand", tail=0):
        self.progress(now)
        keys = tuple(dict.fromkeys(keys))
        required = set(keys)
        if len(required) + tail > self.capacity:
            raise ValueError("oversize actual set")
        ssd = cpu = wait = 0
        for key in keys:
            if key in self.gpu:
                self.gpu.move_to_end(key)
                continue
            if phase == "rolling" and (
                key in self.pending or len(self.gpu) + tail >= self.capacity
            ):
                continue
            if key in self.pending:
                wait = max(wait, self.pending[key] - now)
                self.stats["joins"] += 1
                self.host.add(key)
                del self.pending[key]
            while len(self.gpu) + tail >= self.capacity:
                victim = next(
                    (k for k in self.gpu if k not in required and not self.pins[k]),
                    None,
                )
                if victim is None:
                    raise ValueError("all slots pinned")
                del self.gpu[victim]
                self.stats["evictions"] += 1
            self.gpu[key] = True
            if key in self.host:
                cpu += 1
            else:
                ssd += 1
        self.stats[phase + "_ssd"] += ssd
        self.stats[phase + "_nonempty_layers"] += int(ssd > 0)
        self.stats[phase + "_h2d"] += cpu
        self.stats[phase + "_wait"] += wait
        self.progress(now + wait)
        return cpu, ssd


def validate(trace, data, cap=4096):
    docs = load(data / "prefixes.json")
    summary = Counter()
    for i in range(96):
        if i % 32 == 0:
            states = [Residency(cap) for _ in range(48)]
            trie = {}
        doc = docs[i // 8]
        ids = doc["ids"]
        keys = []
        parent = -1
        for start in range(0, len(ids), 16):
            parent = trie.setdefault(
                (parent, tuple(ids[start : start + 16])), len(trie)
            )
            keys.append(parent)
        n = len(keys)
        with np.load(trace / f"sem-{i}-0.npz") as z:
            counts = z["counts"]
            pages = np.unpackbits(z["actual"], axis=1)
            io = z["io"].reshape(-1, 7)
        with np.load(trace / f"sem-{i}-1.npz") as z:
            assert np.array_equal(z["counts"][:, :6], counts[:, :6])
            assert np.array_equal(z["io"].reshape(-1, 7)[:, :3], io[:, :3])
        assert counts[0, 1] == 16 * n and not counts[:, 5].any()
        initial = list(range(34)) + [n - 2, n - 1]
        # Preserve readiness across requests; reset only at a corpus group boundary.
        for l, cache in enumerate(states):
            cache.access((keys[p] for p in initial), 0, phase="initial")
            if i % 8 == 0:
                summary["initial_cpu"] += len(set(keys) - cache.host - cache.gpu.keys())
            cache.host.update(keys)
        summary["initial_windows"] += len(io)
        summary["observed_initial"] += int(io[:, 2].sum()) if io.size else 0
        for j, (row, mask) in enumerate(zip(counts, pages, strict=True)):
            layer, h, q, gpu, cpu, _ssd, t, _end = map(int, row)
            step = j // 48
            cache = states[layer]
            tail = (h + q + 15) // 16 - n
            idx = np.flatnonzero(mask[:n])
            predicted, _ = cache.access(
                (keys[k] for k in idx),
                t,
                phase="discarded" if step >= 32 else "demand",
                tail=tail,
            )
            summary["checks"] += 1
            summary["mismatched_layers"] += int(predicted != cpu)
            summary["absolute_h2d_error"] += abs(predicted - cpu)
            summary["recorded_h2d"] += cpu
            summary["recorded_gpu"] += gpu
            summary["discarded_layers"] += int(step >= 32)
        if i % 32 == 31:
            for cache in states:
                summary.update(cache.stats)
        # Counterfactual: clear GPU after each question, keep the same initial predictions.
        view = pages.reshape(-1, 48, pages.shape[1])[:32, :, 34 : n - 2]
        summary["cold_first_touch"] += int(view.any(0).sum())
    if cap == 4096 and (
        summary["absolute_h2d_error"]
        or summary["initial_cpu"] + summary["initial_ssd"]
        != summary["observed_initial"]
    ):
        raise ValueError("residency replay differs from capture")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("trace", "data", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    write(a.out, validate(a.trace, a.data))
