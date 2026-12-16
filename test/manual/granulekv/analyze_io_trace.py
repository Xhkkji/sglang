"""Analyze captured 14B TP2 submissions without issuing IO or joining requests."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

UNIT = 16384
SLOT = 96 * UNIT


def runs(a, direct):
    """A chain may never cross a slot, target, priority or logical submit."""
    adjacent = (
        (a["ssd"][1:] == a["ssd"][:-1] + UNIT)
        & (a["ssd"][1:] // SLOT == a["ssd"][:-1] // SLOT)
        & (a["gpu"][1:] == a["gpu"][:-1])
    )
    if direct:
        adjacent &= (a["region"][1:] == a["region"][:-1]) & (
            a["offset"][1:] == a["offset"][:-1] + UNIT
        )
    start = np.r_[0, np.flatnonzero(~adjacent) + 1]
    return start, np.diff(np.r_[start, len(a)])


def evaluate(a, direct, limit):
    start, length = runs(a, direct)
    i = np.arange(len(a))
    boundaries = (i - np.repeat(start, length)) % limit == 0
    base = i[boundaries]
    span = np.diff(np.r_[base, len(a)])
    origin = np.repeat(base, span)
    delta = (i - origin).astype("uint64") * UNIT
    # Re-expand each command. A PRP candidate retains its per-fragment region/offset.
    assert np.array_equal(a["ssd"][origin] + delta, a["ssd"])
    assert np.array_equal(a["gpu"][origin], a["gpu"])
    if direct:
        assert np.array_equal(a["region"][origin], a["region"])
        assert np.array_equal(a["offset"][origin] + delta, a["offset"])
    assert span.max() <= limit and span.sum() == len(a)
    result = {}
    for target in ("all", "cpu", "gpu"):
        if target == "all":
            spans, lengths = span, length
        else:
            gpu = target == "gpu"
            spans, lengths = span[a["gpu"][base] == gpu], length[a["gpu"][start] == gpu]
        if not len(spans):
            continue
        c = Counter(
            commands=len(spans),
            merged=int(spans[spans > 1].sum()),
            submits=1,
            fragments=int(spans.sum()),
        )
        c.update(
            {f"n_{j * 16}KiB": int(n) for j, n in enumerate(np.bincount(spans)) if n}
        )
        c.update(
            {
                f"run_{j * 16}KiB": int(n)
                for j, n in enumerate(np.bincount(lengths))
                if n
            }
        )
        result[target] = c
    return result


def summarize(a, rank_bytes=14 * 1024**3):
    if not (
        len(a)
        and (a["size"] == UNIT).all()
        and (a["ssd"] % UNIT == 0).all()
        and (a["offset"] % 4096 == 0).all()
        and (a["ssd"] <= rank_bytes - UNIT).all()
    ):
        raise ValueError("unexpected TP2 geometry")
    ordered = a[np.argsort(a["ssd"], kind="stable")]
    if (ordered["ssd"][1:] == ordered["ssd"][:-1]).any():
        raise ValueError("ambiguous repeated SSD fragment within a submit")
    # Sort only within one request. Never filter targets before original-order analysis.
    result = {}
    for order, rows in [("original", a), ("slot", ordered)]:
        for mode in ("direct", "prp"):
            direct = mode == "direct"
            for limit in (2, 4, 8):
                k = f"{order}_{mode}_{limit * 16}"
                for target, counters in evaluate(rows, direct, limit).items():
                    result[f"{target}/{k}"] = counters
    return result


def analyze(folder):
    data = json.loads((folder / "model-result.json").read_text())
    assert data["status"] == "PASS" and data["real_ssd"] and data["page_size"] == 16
    # Old traces predate the expansion. Honor the lease captured with each run.
    deployment = folder / "deployment.json"
    sizes = {0: 14 * 1024**3, 1: 14 * 1024**3}
    if deployment.exists():
        sizes = {r["rank"]: r["length"] for r in json.loads(deployment.read_text())["ranks"]}
    totals = defaultdict(Counter)
    for case in data["cases"]:
        n = case["tokens"]
        for rank in (0, 1):
            for label in ("populate", "cold1", "cold2", "hot2"):
                seen = Counter()
                for path in sorted(folder.glob(f"{n}-{label}-r{rank}-*.npy")):
                    kind = path.stem.split("-")[-1]
                    a = np.load(path, allow_pickle=False)
                    if kind == "write":
                        assert not a["gpu"].any()
                        seen["cpu_write_bytes"] += int(a["size"].sum())
                    else:
                        for target, mask in [("gpu", a["gpu"]), ("cpu", ~a["gpu"])]:
                            seen[f"{target}_read_bytes"] += int(a["size"][mask].sum())
                    for key, counters in summarize(a, sizes[rank]).items():
                        totals[f"{n}/{rank}/{label}/{kind}/{key}"].update(counters)
                if label == "populate":
                    assert seen == {"cpu_write_bytes": n // 16 * SLOT}, seen
                else:
                    expected = case["samples"][label]["ranks"][rank]
                    for k in ("cpu_read_bytes", "gpu_read_bytes", "cpu_write_bytes"):
                        assert seen[k] == expected.get(k, 0), (label, k, seen, expected)
    for row in totals.values():
        row["merged_byte_fraction"] = row["merged"] / row["fragments"]
        row["command_reduction"] = 1 - row["commands"] / row["fragments"]
    (folder / "analysis.json").write_text(json.dumps(totals, sort_keys=True, indent=2))
    return totals


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    print("validated groups", len(analyze(parser.parse_args().folder)))
