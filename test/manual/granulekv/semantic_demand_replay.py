"""Causal fixed-budget replay. Oracle and held-out labels stay offline."""

import argparse
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from semantic_demand_oracle import optimum
from semantic_index import digest, load, write
from semantic_replay import bm, checked, first_use, load_index, positions, seed_score
from sglang.srt.mem_cache.storage.granulekv.semantic_cost import DemandCost
from sglang.srt.mem_cache.storage.granulekv.semantic_policy import distinct, percentile
from sglang.srt.mem_cache.storage.granulekv.semantic_reuse import placement


def freeze(data, trace):
    cohort = load(trace / "cohort.json")
    used = {r["id"] for r in cohort}
    bundle = load(data / "bundle.json")
    source = {r["id"]: r for r in bundle["requests"]}
    if any(source[r["id"]]["token_sha256"] != r["token_sha256"] for r in cohort):
        raise ValueError("mismatched question digest")
    if len(used) != 96:
        raise ValueError("expected 96 original questions")
    unseen = []
    for i, doc in enumerate(bundle["documents"]):
        eligible = [
            r
            for r in bundle["requests"]
            if r["document"] == doc and r["id"] not in used
        ]
        for r in sorted(eligible, key=lambda r: r["token_sha256"])[:4]:
            unseen.append({"doc": i, "id": r["id"], "sha": r["token_sha256"]})
    return {
        "bundle": digest(data / "bundle.json"),
        "original": digest(trace / "cohort.json"),
        "unseen": unseen,
        "selection": "B later: minimize modeled wait, then batches, pages, policy id",
        "caps": [16, 32, 64],
        "budgets": [10, 25, 50, 75, 100],
        "policy": list(range(7)),
    }


def stats(sizes, cost):
    values = np.asarray(sizes)
    table = np.array((0, *cost.waits))
    waits = table[np.searchsorted([0, 1, 4, 16, 64], values)]
    return {
        "pages": int(values.sum()),
        "batches": int(np.count_nonzero(values)),
        "small": int(np.count_nonzero((values > 0) & (values <= 4))),
        "small_us": float(waits[values <= 4].sum()),
        "extend_us": float(waits[0].sum()),
        "estimated_us": float(waits.sum()),
    }


def process(trace, index, doc, cost, limits):
    folder = index / str(doc)
    info = load_index(folder)
    n = info["pages"]
    idx = positions(n)
    hist = np.stack([percentile(x) for x in np.load(folder / "history.npy")])
    sim = np.stack(
        [percentile(x) for x in np.load(folder / "clusters-32.npz")["similarity"]]
    )
    pieces = load(folder / "pieces.json")
    states = []
    records = []
    for j, question in enumerate(load(trace / "cohort.json")[8 * doc : 8 * doc + 8]):
        assert question["document"] == info["document"]
        actual, _ = checked(trace, 8 * doc + j, n)
        first = first_use(actual[:, :, idx])
        sizes = first.sum(2)
        seed = seed_score(hist, sim, bm(pieces, question["question"], n))

        def emit(mode, pct, question=question, j=j, **v):
            records.append(
                dict(
                    group=question["group"],
                    part="later" if j else "first",
                    seq=j,
                    doc=doc,
                    mode=mode,
                    pct=pct,
                    **v,
                )
            )

        for pct in (10, 25, 50, 75, 100):
            quota = len(idx) * pct // 100
            oracle = Counter()
            for row in sizes.T:
                oracle.update(optimum(row, quota, cost))
            emit("oracle", pct, **oracle)
        for policy in range(7):
            for limit in limits if policy >= 4 else (32,):
                t = perf_counter()
                plan = placement(hist, seed, states, 0.25, policy, cost, limit)
                elapsed = 1e6 * (perf_counter() - t)
                mask = np.zeros_like(hist, dtype=bool)
                for l in range(len(hist)):
                    mask[l, list(plan.cpu_pages(l, idx))] = True
                assert mask.sum() == len(hist) * (len(idx) // 4)
                missed = (first & ~mask[:, idx]).sum(2)
                emit(
                    f"P{policy}" + (f"-{limit}" if limit != 32 else ""),
                    25,
                    **stats(missed, cost),
                    policy_us=elapsed,
                    issued=int(mask.sum()),
                    required=int(sizes.sum()),
                )
        actual[:, :, :2] = False
        actual[0, :, -2:] = False
        states.append(distinct(actual))
    return records


def summarize(rows):
    result = {}
    for r in rows:
        key = "/".join(map(str, (r["group"], r["part"], r["pct"], r["mode"])))
        result.setdefault(key, Counter()).update(
            {
                k: v
                for k, v in r.items()
                if k not in ("group", "part", "pct", "mode", "seq", "doc")
            }
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("data", "trace", "index", "cost", "out"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    frozen = freeze(a.data, a.trace)
    frozen["calibration"] = digest(a.cost)
    path = a.out / "protocol.json"
    if path.exists() and load(path) != frozen:
        raise ValueError("changed cohort or calibration")
    write(path, frozen)
    cost = DemandCost.calibrated(load(a.cost))
    all_rows = []
    for i in range(12):
        start = perf_counter()
        file = a.out / f"doc-{i}.json"
        if not file.exists():
            write(
                file,
                process(
                    a.trace, a.index, i, cost, (16, 32, 64) if 4 <= i < 8 else (32,)
                ),
            )
        all_rows.extend(load(file))
        summary = summarize(all_rows)
        write(a.out / "summary.json", summary)
        if i == 7:
            options = {
                k.split("/")[-1]: v
                for k, v in summary.items()
                if k.startswith("B/later/25/P") and "-" not in k
            }
            winner = min(
                options,
                key=lambda k: (
                    options[k]["estimated_us"],
                    options[k]["batches"],
                    options[k]["pages"],
                    k,
                ),
            )
            write(a.out / "frozen.json", {"winner": winner, "metrics": options[winner]})
        print(i, round(perf_counter() - start, 2), flush=True)
