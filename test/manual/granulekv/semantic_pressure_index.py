"""128K immutable priors. No question, generation trace or future labels required."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from semantic_index import digest, features, historical, write
from semantic_replay import FIXED_US, PAGE_US, positions
from sglang.srt.mem_cache.storage.granulekv.semantic_policy import (
    affinity,
    cluster,
    complete_groups,
    graph,
    order,
    percentile,
    propagate,
)


def proxy(q, env, end):
    # Sixteen early observations in the original prompt, not the replayed tail.
    k = env[:end].float().numpy()
    h = k.shape[2]
    q = (
        q.float()
        .numpy()
        .reshape(16, h, -1, 128)
        .transpose(1, 0, 2, 3)
        .reshape(h, -1, 128)
    )
    scores = np.maximum(q, 0) @ k[:, 1].transpose(1, 2, 0) + np.minimum(q, 0) @ k[
        :, 0
    ].transpose(1, 2, 0)
    scores = scores.reshape(h, 16, -1, end).transpose(1, 0, 2, 3).reshape(16, -1, end)
    top = np.argpartition(-scores, 31, axis=2)[:, :, :32]
    result = np.zeros((16, end), bool)
    result[np.arange(16)[:, None], top.reshape(16, -1)] = True
    return result


def build(src, dest):
    import json

    from loogle_data import MODEL

    start = perf_counter()
    dest.mkdir(exist_ok=False, parents=True)
    envs = [
        torch.load(src / f"env-{r}.pt", map_location="cpu", weights_only=True)
        for r in range(2)
    ]
    qq = [
        torch.load(src / f"doc0-{r}.pt", map_location="cpu", weights_only=True)
        for r in range(2)
    ]
    means = [np.load(src / f"mean-0-{r}.npy", mmap_mode="r") for r in range(2)]
    n = 8191
    idx = positions(n)
    quota = len(idx) // 4
    saved = {
        k: []
        for k in (
            "history",
            "random",
            "semantic",
            "assoc",
            "cost",
            "groups",
            "edges",
            "weights",
            "labels",
            "centers",
        )
    }
    for layer in range(48):
        prior = np.zeros(n, np.float32)
        groups = np.zeros((16, n), bool)
        for env, q in zip(envs, qq):
            prior[: n - 1] += historical(q[layer], env[layer], n - 1)
            groups[:, : n - 1] |= proxy(q[layer], env[layer], n - 1)
        x = features([m[layer, :n] for m in means])
        labels, centers, _, _ = cluster(x, 32, 42 + layer)
        kk = affinity(x, labels, centers, x[-1])
        score = 0.85 * percentile(prior) + 0.15 * percentile(kk)
        e, w = graph(groups[:, idx], 8)
        relation = propagate(score[idx], e, w)
        assoc = score.copy()
        assoc[idx] = 0.8 * score[idx] + 0.2 * relation
        # Residual sets proxy the pages consumed together by subsequent attention.
        cost = complete_groups(
            assoc, groups, quota, np.isin(np.arange(n), idx), FIXED_US, PAGE_US
        )
        for name, value in {
            "history": order(prior),
            "random": np.random.default_rng(42).permutation(n),
            "semantic": order(score),
            "assoc": order(assoc),
            "cost": cost,
            "groups": np.packbits(groups, axis=1),
            "edges": idx[e],
            "weights": w.astype("f2"),
            "labels": labels,
            "centers": centers,
        }.items():
            saved[name].append(value)
        if layer % 8 == 7:
            print("layers", layer + 1, round(perf_counter() - start, 1), flush=True)
    for name, pages in saved.items():
        a = np.stack(pages)
        np.save(dest / f"{name}.npy", a.astype(np.uint16) if a.dtype.kind == "i" else a)
    write(
        dest / "index.json",
        {
            "version": 1,
            "input_sha256": (src / "input.sha256").read_text(),
            "tp": 2,
            "layers": 48,
            "pages": n,
            "page_size": 16,
            "model": MODEL,
            "config": digest(Path(MODEL) / "config.json"),
            "tokenizer": digest(Path(MODEL) / "tokenizer.json"),
            "weights": json.loads((src / "weights.json").read_text()),
            "recipe": "16 prompt queries [N-32,N-16), global TP2, independent of restore",
            "checksums": {p.name: digest(p) for p in dest.glob("*.npy")},
            "seconds": perf_counter() - start,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    build(a.source, a.dest)
