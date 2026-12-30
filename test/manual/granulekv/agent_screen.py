"""CPU-only W3 prediction screen. Instant service is an upper bound, never latency."""

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

from agent_policy import ranking
from agent_replay import Host, load, ratio, source_rows
from agent_residual import ARMS, allowance, geometry, past_groups, pick, signals
from sglang.srt.mem_cache.storage.granulekv.semantic_policy import (
    affinity,
    bm25,
    cluster,
    percentile,
    unit,
)


def source_index(step, layer, width):
    # Issue at the immediately preceding layer, with no wrap from the next token.
    anchor = layer // width * width
    if step < 1 or width not in (1, 2, 4):
        raise ValueError("Decode only")
    return step * 48 + anchor - 1 if anchor else None


def rank_prior(seed, n):
    idx = ranking("historical", seed, None, n)
    score = np.empty(n, np.float32)
    score[idx] = np.arange(n, 0, -1, dtype=np.float32) / n
    return score


def read_shards(root, row):
    rid = row["rid"]
    fields = []
    for i in range(2):
        with np.load(root / f"{rid}-signals-{i}.npz") as data:
            if data["keys"].tolist() != [[r["step"], r["layer"]] for r in row["rows"]]:
                raise ValueError("missing or reordered head receipt")
            fields.append((data["page"], data["score"], data["start_ns"]))
    p, s, t = zip(*fields)
    return list(zip(np.concatenate(p, axis=1), np.concatenate(s, axis=1))), np.stack(
        t, axis=1
    )


def side_features(root, sid):
    a, b = [np.load(root / f"means-{sid}-{i}.npy", mmap_mode="r") for i in range(2)]
    for layer in range(48):
        x = unit(a[layer].astype(np.float32) + b[layer].astype(np.float32))
        labels, c, _, _ = cluster(x, seed=42 + layer)
        yield labels, percentile(affinity(x, labels, c, x[-2:].mean(0)))


def lexical(tokenizer, tokens, base):
    # No next call or generated response in the query. The visible prompt ends here.
    if base * 16 >= len(tokens):
        raise ValueError("missing question")
    text = tokenizer.convert_ids_to_tokens(tokens)
    # Page chunks decoded independently guarantee no access beyond this prefix.
    terms = [
        (tokenizer.convert_tokens_to_string(text[i : i + 16]), i // 16)
        for i in range(0, base * 16, 16)
    ]
    query = tokenizer.decode(tokens[base * 16 :])
    return percentile(bm25(terms, query, base, width=16, stride=8))


class Metrics:
    def __init__(self):
        self.c = Counter()
        self.hits = np.zeros(40, dtype=np.int64)
        self.wanted = np.zeros_like(self.hits)
        self.phases = defaultdict(Counter)
        self.top_hit = np.zeros_like(self.hits)
        self.top_need = np.zeros_like(self.hits)

    def top(self, scores, quota, head, n):
        # Same forecast budget across policies, before residency filtering.
        eligible = np.ones(n, bool)
        eligible[:2] = eligible[-2:] = False
        candidates = pick(scores, eligible, quota)
        idx = head[:, :32]
        valid = (idx >= 2) & (idx < n - 2)
        selected = np.isin(idx, candidates) & valid
        self.top_hit += selected.sum(axis=1)
        self.top_need += valid.sum(axis=1)
        truth = set(idx[valid].tolist())
        self.c.update(
            top_hits=len(truth.intersection(candidates)),
            top_k=len(candidates),
            top_true=len(truth),
        )

    def record(self, phase, base, miss, before, predicted, actual, head, n):
        for c in (self.c, self.phases[phase]):
            c.update(
                groups=int(bool(miss)),
                missing=len(miss),
                tiny=int(0 < len(miss) <= 4),
                eliminated=int(bool(base) and not miss),
                added=int(not base and bool(miss)),
                tiny_eliminated=int(0 < len(base) <= 4 and not miss),
            )
        if phase != "decode":
            return
        # A hit in the immediate next use, not a claim about completion latency.
        idx = head[:, :32].astype(np.int32)
        valid = (idx < n) & np.isin(idx, list(before))
        self.wanted += valid.sum(axis=1)
        self.hits += (valid & np.isin(idx, list(predicted))).sum(axis=1)
        self.c.update(
            residual=len(before),
            recovered=len(before & predicted),
            residual_groups=int(bool(before)),
            full=int(bool(before) and before <= predicted),
            predicted=len(predicted),
            hit=len(actual & predicted),
            actual=len(actual),
        )

    def result(self):
        c = self.c
        recall = self.hits / np.maximum(1, self.wanted)
        return dict(
            **c,
            phases=self.phases,
            net=c["eliminated"] - c["added"],
            precision=ratio(c["hit"], c["predicted"]),
            recall=ratio(c["hit"], c["actual"]),
            residual_recall=ratio(c["recovered"], c["residual"]),
            full_recall=ratio(c["full"], c["residual_groups"]),
            per_head=recall.tolist(),
            weak_head=float(recall.min()) if c["predicted"] else None,
            rank_recall=ratio(c["top_hits"], c["top_true"]),
            rank_precision=ratio(c["top_hits"], c["top_k"]),
            rank_head_recall=(self.top_hit / np.maximum(self.top_need, 1)).tolist(),
        )


def compare_geometry(stats, steps):
    for pages in steps:
        for w in (1, 2, 4):
            batches, commands = geometry(pages, w)
            stats[f"groups{w}"] += batches
            stats[f"commands{w}"] += commands


def screen(root, width, tokenizer):
    model = load(root / "model-result.json")
    opts = model["options"]
    if not (
        model["status"] == "PASS"
        and load(root / "result.json")["status"] == "PASS"
        and opts.get("trace_semantic")
        and opts["route"] == "mix"
        and opts["sessions"] == 24
        and opts["calls"] == 2
        and opts["output"] == 4
        and opts["budget"] == "16/32"
        and opts.get("ssd_pool") == "ssd49-489"
        and not opts["cancel"]
    ):
        raise ValueError("requires closed W3 24x2x4 semantic diagnostics")
    times = model["timings"]
    if len(times) != 59:
        raise ValueError("unexpected W3 segmentation")
    capacity = (
        load(root / (times[-1]["rid"] + ".json"))["ranks"][0]["history"][
            "historical_limit"
        ]
        // 48
    )
    hosts = {a: [Host(capacity) for _ in range(48)] for a in ARMS}
    results = {
        split: {arm: Metrics() for arm in ARMS} for split in ("train", "holdout")
    }
    traces = load(root / "agent-input.json")
    features = {}
    past = defaultdict(list)
    pending = defaultdict(list)
    ids = {}
    oracle = defaultdict(Counter)
    cluster_stats = Counter()
    for event in times:
        sid = event["session"]
        split = "train" if sid < 16 else "holdout"
        stats = results[split]
        rid = event["rid"]
        row = load(root / f"{rid}-access-0.json")
        if row["session"] != sid or row["valid"] != event["generated"]:
            raise ValueError("invalid segment")
        n = row["base"]
        keys = [ids.setdefault(k, len(ids)) for k in row["identities"]]
        seed = np.load(root / f"seed-rank-{sid}.npy")
        phase = (
            "continuation"
            if row["segment"]
            else ("revisit" if row["turn"] else "initial")
        )
        shards, clock = read_shards(root, row)
        final = row["final"]
        valid = row["valid"]
        if final:
            masks = [np.load(root / f"{rid}-tail-{i}.npy") for i in range(2)]
            tail = np.unpackbits(masks[0] | masks[1], axis=-1, count=n).sum(1)
            if sid not in features:
                features[sid] = list(side_features(root, sid))
            text = lexical(tokenizer, traces[sid][row["turn"]][: event["prompt"]], n)
        forecasts = {a: [[] for _ in range(valid - 1)] for a in ARMS}
        misses = [[] for _ in range(valid)]
        for layer in range(48):
            rows = row["rows"][layer::48]
            start, steps = source_rows(row, layer, rows)
            seed_score = rank_prior(seed[layer], n)
            gpu = set(start["gpu"]) | set(start["pending"])
            if start["pending"] or any(r["pending"] for r in rows[1:]):
                raise ValueError("unmodeled transfer crosses the decision boundary")
            initial = np.zeros(n, bool)
            initial[start["complement"]] = True
            initial[list(gpu)] = False
            quota = int(len(start["complement"]) * 0.25)
            relevant = (sid, layer)
            groups = past_groups(past[relevant], n) if final else ()
            budgets = {}
            for arm in ARMS:
                host = hosts[arm][layer]
                available = initial & np.fromiter(
                    (k not in host.slots for k in keys), bool, n
                )
                budgets[arm] = allowance(int(available.sum()), quota, valid, arm)
                first = pick(seed_score, available, budgets[arm][0])
                for p in first:
                    host.insert(keys[p], stats[arm].c, speculative=True)
            gpu.update(rows[0]["union"])
            for j, (effective, actual, demand) in enumerate(steps):
                actual = set(actual)
                if j and effective:
                    index = source_index(j, layer, width)
                    i = j * 48 + layer
                    if index is not None:
                        cluster_stats["lead_ns"] += int(min(clock[i] - clock[index]))
                        cluster_stats["windows"] += 1
                    scores = signals(
                        seed_score,
                        tail[layer],
                        shards[i - 48],
                        shards[i - 96] if j > 1 else None,
                        shards[index] if index is not None else None,
                    )
                    labels, aff = features[sid][layer]
                    scores["P3-K"] = (
                        scores["P3"] + np.pad(aff[:n], (0, max(0, n - len(aff))))
                    ) * 0.5
                    scores["P3-text"] = (scores["P3"] + text) * 0.5
                    for arm, values in {"P0": seed_score, **scores}.items():
                        stats[arm].top(values, quota, shards[i][0], n)
                    used = [p for p in actual if p < len(labels)]
                    group_hits = np.bincount(labels[used], minlength=labels.max() + 1)
                    cluster_stats["coaccess"] += int(
                        (group_hits * (group_hits - 1)).sum()
                    )
                    sizes = np.bincount(labels)
                    cluster_stats["cluster_pairs"] += int((sizes * (sizes - 1)).sum())
                    cluster_stats["pairs"] += len(used) * (len(used) - 1)
                    mask = np.ones(n, bool)
                    mask[list(gpu)] = False
                    # Fixed-residency snapshot, all ranking arms see the same LRU.
                    ref = hosts["split"][layer]
                    shared = mask & np.fromiter(
                        (k not in ref.slots for k in keys), bool, n
                    )
                    # Only labels consume the current demand. Pages possibly evicted
                    # since the last observation remain in the recall denominator.
                    target = {p for p in demand if keys[p] not in ref.slots}
                    for arm, values in scores.items():
                        p = set(
                            pick(
                                values,
                                shared,
                                budgets["split"][j],
                                groups if arm == "P4" else (),
                            )
                        )
                        stats[arm].c.update(
                            snapshot_pages=len(p),
                            snapshot_residual=len(target),
                            snapshot_hits=len(p & target),
                            snapshot_groups=int(bool(target)),
                            snapshot_full=int(bool(target) and target <= p),
                        )
                for arm in ARMS:
                    host = hosts[arm][layer]
                    c = stats[arm].c
                    before = {p for p in demand if keys[p] not in host.slots}
                    chosen = set()
                    if effective and j and arm != "P0":
                        available = mask & np.fromiter(
                            (k not in host.slots for k in keys), bool, n
                        )
                        chosen = set(
                            pick(
                                scores[arm],
                                available,
                                budgets[arm][j],
                                groups if arm == "P4" else (),
                            )
                        )
                        forecasts[arm][j - 1].append(chosen)
                        if len(chosen) * width > 128:
                            raise ValueError("budget exceeds the background batch cap")
                        c["unfilled"] += budgets[arm][j] - len(chosen)
                        for p in sorted(chosen):
                            host.insert(keys[p], c, speculative=True)
                    miss = {p for p in demand if keys[p] not in host.slots}
                    c["physical_miss"] += len(miss)
                    if effective:
                        if arm == "P0":
                            base = miss
                            misses[j].append(miss)
                        stats[arm].record(
                            "decode" if j else phase,
                            base,
                            miss,
                            before,
                            chosen,
                            actual,
                            shards[j * 48 + layer][0],
                            n,
                        )
                    for p in rows[j]["actual"]:
                        host.touch(keys[p], c)
                gpu.update(actual)
                if effective:
                    pending[relevant].append(sorted(actual))
            if final:
                past[relevant] = pending.pop(relevant)
        compare_geometry(oracle[phase], misses[:1])
        compare_geometry(oracle["decode"], misses[1:])
        for arm, proposed in forecasts.items():
            if arm != "P0":
                compare_geometry(stats[arm].c, proposed)
    if (
        sum(x["P0"].c["groups"] for x in results.values()) != 8502
        or sum(x["P0"].c["missing"] for x in results.values()) != 200061
    ):
        raise ValueError("W3 control not reproduced")
    summary = {s: {a: m.result() for a, m in v.items()} for s, v in results.items()}
    for rows in summary.values():
        ref = rows["P0"]
        for m in rows.values():
            m["projected_submissions"] = m["groups"] + m.get(f"groups{width}", 0)
            m["gap"] = abs(m["prefetch"] / ref["prefetch"] - 1)
            m["equal"] = m["gap"] <= 0.02
            m["total_variable_reads"] = m["prefetch"] + m["physical_miss"]
    for rows in summary.values():
        if len({m["snapshot_pages"] for a, m in rows.items() if a != "P0"}) != 1:
            raise ValueError("snapshot quota drift")
    return dict(width=width, splits=summary, oracle=oracle, diagnostics=cluster_stats)


def decide(runs):
    """Freeze the winner using the first 16 sessions before opening holdout metrics."""
    choices = []
    for run in runs:
        for arm, c in run["splits"]["train"].items():
            if arm not in ("P1", "P2", "P3", "P4") or not c["equal"]:
                continue
            choices.append(
                (
                    (
                        -c["net"],
                        c["missing"],
                        c["total_variable_reads"],
                        arm,
                        -run["width"],
                    ),
                    arm,
                    run,
                )
            )
    if not choices:
        return dict(passed=False, reason="unequal calibration")
    _, arm, run = min(choices, key=lambda c: c[0])
    train = run["splits"]["train"][arm]
    test = run["splits"]["holdout"][arm]
    return dict(
        arm=arm,
        width=run["width"],
        train_net=train["net"],
        holdout_net=test["net"],
        passed=train["net"] > 0 and test["net"] > 0 and test["equal"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument(
        "--model",
        default=os.environ.get(
            "GKV_MODEL_14B", "/data/xhk/models/Qwen2.5-14B-Instruct-1M"
        ),
    )
    args = p.parse_args()
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    runs = [screen(args.run, w, tokenizer) for w in (2, 4)]
    print(json.dumps(dict(choice=decide(runs), runs=runs), indent=2))
