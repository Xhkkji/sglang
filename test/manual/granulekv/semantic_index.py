"""Build per-document, immutable sidecars without touching the SSD catalogue."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sglang.srt.mem_cache.storage.granulekv.semantic_policy import (
    affinity,
    cluster,
    order,
    unit,
)


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def historical(q, env, end):
    """Per head and query reciprocal ranks. Aggregate across TP shards."""
    k = env[:end].float().numpy()
    h = k.shape[2]
    q = (
        q.float()
        .numpy()
        .reshape(16, h, -1, 128)
        .transpose(1, 0, 2, 3)
        .reshape(h, -1, 128)
    )
    score = np.maximum(q, 0) @ k[:, 1].transpose(1, 2, 0) + np.minimum(q, 0) @ k[
        :, 0
    ].transpose(1, 2, 0)
    ranks = order(score.reshape(-1, end))
    weights = np.broadcast_to(1.0 / np.arange(1, end + 1), ranks.shape)
    return np.bincount(ranks.ravel(), weights.ravel(), minlength=end)


def features(means):
    return unit(np.concatenate([m.astype(np.float32) for m in means], axis=1).mean(1))


def build_one(dest, mean_paths, envs, queries, n, sizes):
    dest.mkdir(parents=True, exist_ok=True)
    means = [np.load(p, mmap_mode="r") for p in mean_paths]
    layers = len(means[0])
    assert all(len(m) == layers and m.shape[1] >= n for m in means)
    history = np.zeros((layers, n), np.float32)
    feats = []
    for layer in range(layers):
        for env, q in zip(envs, queries, strict=True):
            history[layer, : n - 2] += historical(q[layer], env[layer], n - 2)
        feats.append(features([m[layer, :n] for m in means]))
    np.save(dest / "history.npy", history)
    np.save(dest / "features.npy", np.array(feats, dtype=np.float16))
    for size in sizes:
        labels, centers, reverse, bounds = zip(
            *(cluster(x, size, 42 + i) for i, x in enumerate(feats))
        )
        scores = np.array(
            [
                affinity(x, l, c, x[-2:].mean(0))
                for x, l, c in zip(feats, labels, centers)
            ]
        )
        np.savez(
            dest / f"clusters-{size}.npz",
            labels=labels,
            centers=centers,
            reverse=reverse,
            bounds=bounds,
            similarity=scores,
        )
    return history


def build(data, trace, queries, dest, sizes, ids):
    import torch
    from loogle_data import MODEL
    from sglang.srt.mem_cache.storage.granulekv.multigpu.corpus import BANK
    from transformers import AutoTokenizer

    bank = load(BANK / "index.json")
    assert bank["state"] == "READY"
    assert digest(BANK / "prefixes.json") == bank["prefixes"] and load(
        BANK / "prefixes.json"
    ) == load(data / "prefixes.json")
    assert digest(data / "bundle.json") == bank["bundle"]
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rows = load(data / "prefixes.json")
    for i in ids:
        start = perf_counter()
        d = dest / str(i)
        row = rows[i]
        n = len(row["ids"]) // 16
        identity = {
            "version": 1,
            "model": MODEL,
            "document": row["document"],
            "generation": bank["generation"],
            "bank": digest(BANK / "index.json"),
            "prefix": row["sha256"],
            "pages": n,
            "tp": 2,
            "sizes": sizes,
        }
        if (d / "index.json").exists():
            assert load(d / "index.json")["identity"] == identity
            continue
        envs = [
            torch.load(BANK / f"{r}-{i}.pt", map_location="cpu", weights_only=True)
            for r in range(2)
        ]
        qq = [
            torch.load(
                queries / f"doc{i}-{r}.pt", map_location="cpu", weights_only=True
            )
            for r in range(2)
        ]
        build_one(
            d, [trace / f"mean-{i}-{r}.npy" for r in range(2)], envs, qq, n, sizes
        )
        pieces = [(tok.decode(row["ids"][p : p + 1]), p // 16) for p in range(n * 16)]
        with (d / "pieces.json").open("w") as f:
            json.dump(pieces, f)
        paths = [p for p in d.iterdir() if p.suffix in (".npy", ".npz", ".json")]
        write(
            d / "index.json",
            {
                "identity": identity,
                "checksums": {p.name: digest(p) for p in paths},
                "seconds": perf_counter() - start,
            },
        )
        print("built", i, n, round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ("data", "trace", "queries", "dest"):
        p.add_argument(a, type=Path)
    p.add_argument("--docs", type=int, nargs="+", default=list(range(12)))
    a = p.parse_args()
    build(a.data, a.trace, a.queries, a.dest, [16, 32, 64], a.docs)
