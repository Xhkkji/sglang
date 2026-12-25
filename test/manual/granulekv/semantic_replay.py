"""Causal, cold-residency LooGLE replay. Predicted costs are not device times."""

import argparse
import time
from pathlib import Path

import numpy as np
from semantic_index import digest, load, write
from sglang.srt.mem_cache.storage.granulekv.semantic_policy import (
    bm25,
    complete_groups,
    distinct,
    graph,
    order,
    percentile,
    propagate,
    unit,
)

# Unweighted demand result() fits from gkv_cpu_path_20261214, 25% samples.
FIXED_US = 3580.835
PAGE_US = 134.645


def checked(trace, i, n, layers=48, steps=32, tp=2):
    shards = []
    for rank in range(tp):
        with np.load(trace / f"sem-{i}-{rank}.npz") as z:
            a = z["actual"]
            local = z["local"]
            c = z["counts"]
            assert len(a) in (steps * layers, (steps + 1) * layers)
            assert np.array_equal(c[:, 0], np.arange(len(c)) % layers)
            assert np.all(c[:, 6] <= c[:, 7]) and c[0, 1] == n * 16
            actual = np.unpackbits(a, axis=1)
            assert np.array_equal(actual.sum(1), c[:, 3:6].sum(1))
            shards.append((actual, np.unpackbits(local, axis=1), z["k"]))
    actual = shards[0][0]
    assert all(np.array_equal(s[0], actual) for s in shards)
    assert np.array_equal(
        np.maximum.reduce([s[1] for s in shards])[:, :n], actual[:, :n]
    )

    def view(x):
        return x[: steps * layers].reshape(steps, layers, -1)

    k = np.concatenate([s[2] for s in shards], axis=1).astype(np.float32).mean(1)
    return view(actual[:, :n]).astype(bool), view(k)


def positions(n):
    # First SSD window: 2 initial + 32 positional + 2 recent.
    return np.arange(34, n - 2)


def overlap(x, y):
    return float((x & y).sum() / max(1, (x | y).sum()))


def first_use(actual):
    return np.diff(
        np.maximum.accumulate(actual, axis=0), prepend=np.zeros_like(actual[:1]), axis=0
    )


def evaluate(first, actual, rank, quota):
    # B1, n<=2018, 4096 device slots: all previous demands stay resident.
    # Scores apply only to the common complement. No lookahead across queries.
    taken = rank[:, :quota]
    hit = np.take_along_axis(first, taken[None, :, :], axis=2).sum(2)
    total = first.sum(2)
    miss = total - hit
    used = hit.sum()
    return {
        "required": int(total.sum()),
        "covered": int(used),
        "issued": int(taken.size),
        "accesses": int(actual.sum()),
        "access_hits": int(np.take_along_axis(actual, taken[None, :, :], axis=2).sum()),
        "batches": int((miss > 0).sum()),
        "pages": int(miss.sum()),
        "events": int(miss.size),
        "prefill": int(miss[0].sum()),
        "decode": int(miss[1:].sum()),
        "small": int(((miss > 0) & (miss <= 4)).sum()),
    }


def load_index(folder):
    info = load(folder / "index.json")
    for name, h in info["checksums"].items():
        if digest(folder / name) != h:
            raise ValueError(f"stale {name}")
    return info["identity"]


def bm(pieces, question, n):
    return percentile(bm25(pieces, question, n))


def seed_score(hist, similarity, text):
    return 0.55 * hist + 0.25 * similarity + 0.20 * text


def feedback(seed, prior, edges, weights, k):
    freq = prior.mean(0, dtype=np.float32)
    related = propagate(seed, edges[:, :k], weights[:, :k])
    return 0.30 * seed + 0.50 * percentile(freq) + 0.20 * related


def policy_rows(actual, first, states, query, wrong, hist, kk, idx, rng):
    prior = np.concatenate(states) if states else np.empty((0, *hist.shape), bool)
    touched = first[:, :, idx].copy(order="C")
    demands = actual[:, :, idx].copy(order="C")
    layers, n = hist.shape
    rng = np.random.default_rng(rng)
    base = {
        "history": hist,
        "recency": np.broadcast_to(np.arange(n), (layers, n)),
        "random": rng.random((layers, n)),
        "frequency": prior.mean(0) if len(prior) else hist,
        "bm25": np.broadcast_to(query, (layers, n)),
        "mismatch": np.broadcast_to(wrong, (layers, n)),
    }
    for size, x in kk.items():
        base[f"k{size}"] = x
    base["joint"] = seed = seed_score(hist, kk[32], query)
    if len(prior):
        base["no-edge"] = 0.30 * seed + 0.50 * np.stack(
            [percentile(f) for f in prior.mean(0, dtype=np.float32)]
        )
        # Re-normalize on the same eligible pages as the co-access policy.
        base["no-edge"][:, idx] = 0.30 * seed[:, idx] + 0.50 * np.stack(
            [percentile(f[idx]) for f in prior.mean(0, dtype=np.float32)]
        )
    else:
        base["no-edge"] = seed
    base["wrong-joint"] = seed_score(hist, kk[32], wrong)
    base["oracle"] = np.sum(actual, axis=0) + first.any(0) * 32
    for name, values in base.items():
        rank = order(values[:, idx])
        for pct in (10, 25, 50):
            quota = len(idx) * pct // 100
            yield name, pct, evaluate(touched, demands, rank, quota)
    models = {k: [] for k in (4, 8, 16)}
    costs = {k: [] for k in (10, 25, 50)}
    for layer in range(layers):
        h = prior[:, layer, idx] if len(prior) else np.empty((0, len(idx)), bool)
        if len(h):
            e, w = graph(h, 16)
            groups = np.concatenate([first_use(z[:, layer, idx]) for z in states])
        for width, ranking in models.items():
            score = (
                feedback(seed[layer, idx], h, e, w, width)
                if len(h)
                else seed[layer, idx]
            )
            ranking.append(order(score))
            if width == 8:
                for pct, plans in costs.items():
                    # Use historical first-touch groups, with no current question labels.
                    plans.append(
                        complete_groups(
                            score,
                            groups if len(h) else h,
                            len(idx) * pct // 100,
                            np.ones(len(idx), bool),
                            FIXED_US,
                            PAGE_US,
                        )
                    )
    for pct, plans in costs.items():
        for width, ranks in models.items():
            yield (
                f"assoc{width}",
                pct,
                evaluate(touched, demands, np.stack(ranks), len(idx) * pct // 100),
            )
        yield (
            "cost",
            pct,
            evaluate(touched, demands, np.stack(plans), len(idx) * pct // 100),
        )


def recent_key(k, features, actual, idx):
    """Previous step K vs document page K. No use of the target key or mask."""
    q = unit(k[:-1].transpose(1, 0, 2))
    scores = (q @ features.transpose(0, 2, 1)).transpose(1, 0, 2)
    top = order(scores[:, :, idx])[:, :, : len(idx) // 4]
    wanted = actual[1:, :, idx]
    return [int(np.take_along_axis(wanted, top, axis=2).sum()), int(wanted.sum())]


def document(trace, index, out, doc):
    folder = index / str(doc)
    info = load_index(folder)
    start = time.monotonic()
    n = info["pages"]
    subset = load(trace / "cohort.json")[doc * 8 : doc * 8 + 8]
    assert len(subset) == 8 and all(r["document"] == info["document"] for r in subset)
    pieces = load(folder / "pieces.json")
    hist = np.stack([percentile(x) for x in np.load(folder / "history.npy")])
    kk = {
        size: np.stack(
            [
                percentile(x)
                for x in np.load(folder / f"clusters-{size}.npz")["similarity"]
            ]
        )
        for size in (16, 32, 64)
    }
    features = unit(np.load(folder / "features.npy").astype(np.float32))
    idx = positions(n)
    queries = [bm(pieces, r["question"], n) for r in subset]
    records = []
    states = []
    metrics = []
    for j, row in enumerate(subset):
        actual, k = checked(trace, doc * 8 + j, n)
        actual[:, :, :2] = False
        actual[0, :, -2:] = False
        first = first_use(actual)
        metrics.append(
            {
                "seq": j,
                "question": row["id"],
                "recent_key": recent_key(k, features, actual, idx),
                "steps": overlap(actual[1:], actual[:-1]),
                "layers": overlap(actual[:, 1:], actual[:, :-1]),
                "previous": overlap(actual.any(0), states[-1].any(0))
                if states
                else None,
            }
        )
        for mode, pct, stats in policy_rows(
            actual,
            first,
            states,
            queries[j],
            queries[(j + 1) % 8],
            hist,
            kk,
            idx,
            42 + doc * 8 + j,
        ):
            records.append(
                dict(doc=doc, group=row["group"], seq=j, mode=mode, pct=pct, **stats)
            )
        # Only now is this completed request visible to later predictions.
        states.append(distinct(actual))
    # Export only after evaluation. Serving never reads this final diagnostic.
    merged = np.concatenate(states)
    edges, weights = zip(
        *(graph(merged[:, layer, idx], 8) for layer in range(len(hist)))
    )
    np.savez_compressed(
        out / f"after-{doc}.npz",
        sources=idx,
        neighbors=idx[np.stack(edges)],
        weights=np.stack(weights),
        prefix=info["prefix"],
        generation=info["generation"],
        count=len(states),
    )
    write(
        out / f"doc-{doc}.json",
        {"seconds": time.monotonic() - start, "metrics": metrics, "records": records},
    )
    print("replayed", doc, round(time.monotonic() - start, 1), flush=True)


def summary(out, docs):
    rows = [r for i in docs for r in load(out / f"doc-{i}.json")["records"]]
    result = []
    for group in ("A", "B", "C", "all"):
        for part in ("first", "later", "both"):
            stats = {}
            for x in rows:
                if group not in ("all", x["group"]) or part not in (
                    "both",
                    "first" if not x["seq"] else "later",
                ):
                    continue
                item = stats.setdefault((x["mode"], x["pct"]), {})
                for k in (
                    "required",
                    "covered",
                    "issued",
                    "accesses",
                    "access_hits",
                    "batches",
                    "events",
                    "pages",
                    "small",
                    "prefill",
                    "decode",
                ):
                    item[k] = item.get(k, 0) + x[k]
            for (mode, pct), v in stats.items():
                estimated = FIXED_US * v["batches"] + PAGE_US * v["pages"]
                result.append(
                    dict(
                        group=group,
                        part=part,
                        mode=mode,
                        pct=pct,
                        recall=v["covered"] / v["required"],
                        precision=v["covered"] / v["issued"],
                        event_coverage=1 - v["batches"] / v["events"],
                        estimated_us=estimated,
                        **v,
                    )
                )
    write(out / "summary.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("trace", "index", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--docs", type=int, nargs="+", default=list(range(12)))
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    for doc in a.docs:
        if not (a.out / f"doc-{doc}.json").exists():
            while a.wait and (
                not (a.index / str(doc) / "index.json").exists()
                or not (a.trace / "results.jsonl").exists()
                or len((a.trace / "results.jsonl").read_text().splitlines())
                < (doc + 1) * 8
            ):
                time.sleep(4)
            document(a.trace, a.index, a.out, doc)
        summary(a.out, a.docs[: a.docs.index(doc) + 1])
