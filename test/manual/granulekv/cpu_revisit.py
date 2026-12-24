"""Deterministic host-side victim probe comparison. No device or SSD timing."""

from collections import Counter
import json
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace as NS

from sglang.srt.mem_cache.storage.granulekv.bounded_cache import LayerHistory
from sglang.srt.mem_cache.storage.granulekv.semantic_residual import (
    FastRevisit,
    Revisit,
)
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import PageKey


def trial(cls, keys):
    advisor = cls()
    for doc in range(12):
        advisor.visit(doc, keys[doc * 64 :], 64, 256)
    pool = NS(limit=256, policy="lru", revisit=advisor, stats=Counter())
    selected = []
    ns = 0
    for layer in range(48):
        ledger = NS(epoch=0, host_slots={}, pages={})
        history = LayerHistory(pool, ledger)
        for i, k in enumerate(keys[:256]):
            ledger.pages[k] = NS(
                epoch=i,
                host_slot=i,
                host_ready=True,
                dirty=False,
                readers=0,
                pending=None,
                reservations=0,
                ssd_ready=True,
            )
            ledger.host_slots[i] = k
            history.lru[k] = None
            history.uses[k] = (layer + i) % 5
        started = perf_counter_ns()
        for _ in range(12):
            hint = advisor.probe(history) if cls is FastRevisit else history.victim()
            for m in range(16):
                k = (
                    advisor.take(history) if cls is FastRevisit else None
                ) or history.victim()
                if m == 0 and k != hint:
                    raise ValueError("victim changed without an intervening operation")
                selected.append(k.identity)
                history.lru.pop(k)
                ledger.epoch += 1
        ns += perf_counter_ns() - started
    return ns / 1e6, selected


def benchmark():
    keys = [PageKey("bench", str(x)) for x in range(768)]
    measure = {Revisit: [], FastRevisit: []}
    ref = None
    for i in range(4):
        for cls in list(measure)[:: (-1) ** i]:
            t, ids = trial(cls, keys)
            if ref is None:
                ref = ids
            if ids != ref:
                raise ValueError("different victim sequence")
            measure[cls].append(t)
    return {
        "identical": len(ref),
        "ms": {c.__name__: v for c, v in measure.items()},
        "saving": 1 - median(measure[FastRevisit]) / median(measure[Revisit]),
    }


if __name__ == "__main__":
    print(json.dumps(benchmark()))
