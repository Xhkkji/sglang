"""W3 offline CPU-admission screen with measured GPU accesses held fixed.

Run after agent_access_audit.py. No model or device imports. The dynamic LRU
replay is a screening estimate; only hardware receipts measure stalls or speed.
"""

import argparse
from collections import Counter, OrderedDict, defaultdict
import json
from pathlib import Path

import numpy as np

from agent_policy import Feedback, choose, ranking


ARMS = {
    "B0": ("mix", 1),
    "B1": ("LRU", 0),
    "B2": ("historical", 0.25),
    "B3": ("historical", 0.5),
    "B4-25": ("previous", 0.25),
    "B4-50": ("previous", 0.5),
    "B5-25": ("fusion", 0.25),
    "B5-50": ("fusion", 0.5),
}


def load(path):
    return json.loads(path.read_text())


def ratio(a, b):
    return a / b if b else None


class Host:
    """Independent per-layer LRU with the physical (tail-excluded) slot count."""

    def __init__(self, capacity):
        self.slots = OrderedDict()
        self.capacity = capacity

    def insert(self, key, stats, *, speculative):
        if key in self.slots:
            return
        if len(self.slots) >= self.capacity:
            _, unused = self.slots.popitem(last=False)
            stats["unused_evicted"] += int(unused)
            stats["evictions"] += 1
        self.slots[key] = speculative
        stats["prefetch" if speculative else "backup"] += 1

    def touch(self, k, stats):
        if k in self.slots:
            if self.slots[k]:
                stats["used"] += 1
                self.slots[k] = False
            self.slots.move_to_end(k)


def source_rows(segment, layer, steps):
    base = segment["base"]
    rows = []
    for r in steps:
        demand = set(r["cpu"]) | set(r["ssd"])
        if r["step"] > 1 and r["step"] <= segment["valid"] and not segment["final"]:
            raise ValueError("intermediate decode")
        rows.append((r["step"] <= segment["valid"], r["actual"], demand))
    start = segment["initial"][str(layer)]
    if sorted(steps[0]["union"] + start["complement"]) != list(range(base)):
        raise ValueError("GPU reservation skipped or incomplete")
    return start, rows


def replay_layer(host, keys, start, rows, route, order, frac, stats, phase):
    candidates = start["complement"]
    target = int(len(candidates) * frac)
    # Replay demand with the observed GPU working set. No knowledge of
    # future access is used to admit pages.
    gpu = set(start["gpu"])
    pending = set(start["pending"])
    eligible = [
        p
        for p in candidates
        if p not in gpu and p not in pending and keys[p] not in host.slots
    ]
    selected = choose(order, eligible, min(host.capacity, target)) if target else ()
    stats["quota"] += target
    for p in selected:
        host.insert(keys[p], stats, speculative=True)
    for step, (effective, actual, need) in enumerate(rows):
        miss = [p for p in need if keys[p] not in host.slots]
        if effective:
            label = phase if not step else "decode"
            stats["groups"] += int(bool(miss))
            stats["missing"] += len(miss)
            stats[label + "_groups"] += int(bool(miss))
            stats["opportunities"] += int(bool(need))
        # Executed but discarded steps still change physical residency.
        stats["physical_miss"] += len(miss)
        for p in actual:
            host.touch(keys[p], stats)
        if route == "LRU":
            # Idealized immediate backup. The hardware demand path can defer
            # backup when a transfer is in flight or private pages are pinned.
            for p in sorted(miss)[:128]:
                host.insert(keys[p], stats, speculative=False)


def coverage(stats, actual, chosen):
    if not actual:
        return
    stats["pages"] += len(actual)
    stats["covered"] += len(actual & chosen)
    stats["groups"] += 1
    stats["full"] += int(actual <= chosen)
    stats["proposed"] += len(chosen)


def metrics(c):
    return dict(
        c,
        recall=ratio(c["covered"], c["pages"]),
        whole_group=ratio(c["full"], c["groups"]),
        precision=ratio(c["covered"], c["proposed"]),
    )


def evaluate(root):
    model = load(root / "model-result.json")
    opts = model["options"]
    if (
        model["status"] != "PASS"
        or not opts.get("trace_access")
        or opts["route"] != "mix"
        or opts["cancel"]
        or load(root / "result.json")["status"] != "PASS"
    ):
        raise ValueError("requires closed, uncancelled full Mix diagnostic")
    times = model["timings"]
    last = load(root / (times[-1]["rid"] + ".json"))["ranks"][0]
    cap = last["history"]["historical_limit"] // 48
    # Actual GPU misses are a controlled input, not a CPU admission feature.
    hosts = {k: [Host(cap) for _ in range(48)] for k in ARMS}
    dynamic = defaultdict(Counter)
    snapshot = defaultdict(Counter)
    scores = defaultdict(Counter)
    table = {}
    turns = defaultdict(lambda: Feedback(48))
    root_ids = {}
    seed = {}
    last_call = {}
    last_use = {}
    lag = Counter()
    sequence = 0
    observed = Counter()
    for tick, t in enumerate(times):
        rid = t["rid"]
        sid = t["session"]
        row = load(root / f"{rid}-access-0.json")
        seq = turns[sid]
        if (row["turn"], row["segment"], row["final"]) != (
            seq.turn,
            seq.segment,
            t["final"],
        ):
            raise ValueError("segment boundary differs from replay")
        n = row["base"]
        if sid not in seed:
            seed[sid] = np.load(root / f"seed-rank-{sid}.npy")
        ids = row["identities"]
        old = root_ids.get(sid, [])
        if len(ids) != n or ids[: len(old)] != old:
            raise ValueError("historical page identity changed")
        root_ids[sid] = ids
        keys = [table.setdefault(k, len(table)) for k in ids]
        if row["segment"] == 0:
            if sid in last_call:
                lag["logical_gap_" + str(sequence - last_call[sid])] += 1
            last_call[sid] = sequence
            sequence += 1
        phase = (
            "continuation"
            if row["segment"]
            else "revisit"
            if row["turn"]
            else "initial"
        )
        if row["final"]:
            left, right = (np.load(root / f"{rid}-tail-{i}.npy") for i in range(2))
            tail = np.unpackbits(left | right, axis=-1, count=n)
        per_layer = defaultdict(list)
        for r in row["rows"]:
            per_layer[r["layer"]].append(r)
        selected = []
        for layer in range(48):
            steps = per_layer[layer]
            start, rows = source_rows(row, layer, steps)
            selected.append([pages for valid, pages, _ in rows if valid])
            for p in set().union(*selected[-1]):
                key = (layer, keys[p])
                if key in last_use:
                    lag["reuse_in_segments_" + str(tick - last_use[key])] += 1
                last_use[key] = tick
            ranks = {
                r: ranking(r, seed[sid][layer], seq.previous[layer], n)
                for r in ("historical", "previous", "fusion")
            }
            ranks["frequency"] = ranking(
                "previous", seed[sid][layer], seq.lifetime[layer], n
            )
            fixed = {0, 1, n - 2, n - 1}
            initial = set(rows[0][1])
            if row["final"]:
                votes = tail[layer].sum(0)
                tail_order = np.argsort(-votes.astype(np.int32), kind="stable")
                tail_set = set(np.flatnonzero(votes))
                bounded_tail = set(tail_order[: min(len(initial), len(tail_set))])
            for j, (valid, pages, need) in enumerate(rows):
                if not valid:
                    continue
                kind = phase if not j else "decode"
                actual = set(pages)
                if j:
                    for signal, pred in (
                        ("extend", initial),
                        ("tail_union", tail_set),
                        ("tail_equal", bounded_tail),
                    ):
                        coverage(
                            scores["decode/" + signal], actual - fixed, pred - fixed
                        )
                        coverage(scores["decode/" + signal + "_all"], actual, pred)
                quota = int(len(start["complement"]) * 0.5)
                for signal in ("historical", "previous", "frequency", "fusion"):
                    pred = set(ranks[signal][:quota])
                    coverage(scores[kind + "/" + signal], actual - fixed, pred - fixed)
                    coverage(scores[kind + "/" + signal + "_all"], actual, pred)
                    if kind == "revisit":
                        size = "long" if steps[0]["tokens"] >= 512 else "short"
                        coverage(
                            scores["revisit_" + size + "/" + signal],
                            actual - fixed,
                            pred - fixed,
                        )
                observed["groups"] += int(steps[j]["ssd_n"] > 0)
                observed["missing"] += steps[j]["ssd_n"]
                observed.update(steps[j].get("waits", {}))
            # Equal-byte counterfactual at each recorded layer opening. Hold
            # the initial state fixed, count only the first access to a page.
            eligible = sorted(
                set(start["complement"])
                - set(start["gpu"])
                - set(start["cpu"])
                - set(start["pending"])
            )
            fresh = set(eligible)
            residual = []
            for valid, _, need in rows:
                if valid:
                    residual.append(need & fresh)
                fresh.difference_update(need)
            for arm, (route, frac) in ARMS.items():
                order = ranks.get(route)
                q = min(int(len(start["complement"]) * frac), cap)
                proposed = set(choose(order, eligible, q)) if q else set()
                snap = snapshot[arm]
                snap["sent"] += len(proposed)
                for group in residual:
                    if group:
                        snap["demands"] += len(group)
                        snap["covered"] += len(group & proposed)
                        snap["groups"] += 1
                        snap["eliminated"] += int(group <= proposed)
                replay_layer(
                    hosts[arm][layer],
                    keys,
                    start,
                    rows,
                    route,
                    order,
                    frac,
                    dynamic[arm],
                    phase,
                )
        seq.publish(n, selected, row["final"])
    for arm, c in dynamic.items():
        c["total_cpu_plus_correction"] = c["prefetch"] + c["physical_miss"]
        c["unused_fraction"] = ratio(c["unused_evicted"], c["prefetch"])
        c["used_fraction"] = ratio(c["used"], c["prefetch"])
        c["whole_group"] = 1 - c["groups"] / max(c["opportunities"], 1)
    for arm in list(ARMS)[4:]:
        if snapshot[arm]["sent"] != snapshot[reference(arm)]["sent"]:
            raise ValueError("unequal snapshot budgets")
    b0 = dynamic["B0"]
    return dict(
        sessions=opts["sessions"],
        calls=opts["calls"],
        dynamic=dynamic,
        snapshot=snapshot,
        signals={k: metrics(v) for k, v in scores.items()},
        observed=observed,
        delta_b0=dict(
            groups=b0["groups"] - observed["groups"],
            missing=b0["missing"] - observed["missing"],
            sent=b0["prefetch"] - last["history"]["cpu_prefetched"],
        ),
        reuse=lag,
        rolling_h2d_candidates=last["stats"].get("prefetch_rolling_h2d_candidates", 0),
    )


def reference(arm):
    return "B2" if arm.endswith("25") else "B3"


def pick(report):
    dyn = report["dynamic"]

    def gain(arm):
        c = dyn[arm]
        b = dyn[reference(arm)]
        return (
            b["groups"] - c["groups"],
            b["missing"] - c["missing"],
            b["unused_evicted"] - c["unused_evicted"],
            -c["total_cpu_plus_correction"],
        )

    arm = max(list(ARMS)[4:], key=gain)
    route, ratio = ARMS[arm]
    return dict(
        arm=arm,
        against=reference(arm),
        route=route,
        cpu_ratio=ratio,
        groups_saved=gain(arm)[0],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    args = p.parse_args()
    result = evaluate(args.run)
    print(json.dumps(dict(result, choice=pick(result)), indent=2))
