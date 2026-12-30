"""Offline full-history LRU sensitivity only. No model forward, GPU or SSD operations."""

import argparse
import json
from pathlib import Path

from build_sets import check_call, quantiles, write

GIB = 1 << 30
PAGE = 16 * 98304  # all 48 layers on one TP2 rank
BUDGETS = ((6, 4), (6, 8), (6, 16), (16, 32), (20, 64))


class Reuse:
    """Fenwick tree over latest access times. Distance counts other distinct pages."""

    def __init__(self, events):
        self.tree = [0] * (events + 1)
        self.last = {}
        self.time = 0

    def add(self, i, delta):
        while i < len(self.tree):
            self.tree[i] += delta
            i += i & -i

    def access(self, page):
        self.time += 1
        prior = self.last.get(page)
        distance = None
        if prior is not None:
            i = prior
            distance = len(self.last)
            while i:
                distance -= self.tree[i]
                i -= i & -i
            self.add(prior, -1)
        self.last[page] = self.time
        self.add(self.time, 1)
        return distance


def pages(ids, intern):
    """Exact token-prefix identity, even when page payload repeats."""
    parent = 0
    result = []
    for start in range(0, len(ids) - 15, 16):
        page = (parent, tuple(ids[start : start + 16]))
        parent = intern.setdefault(page, len(intern) + 1)
        result.append(parent)
    return result


def histories(tok, sessions):
    intern = {}
    traces = []
    for row in sessions:
        calls = []
        previous = []
        for call in row["calls"]:
            prompt, ans = check_call(tok, row, call, previous)
            # The response is generated separately, never re-tokenize across its boundary.
            previous = prompt + ans
            read = pages(prompt, intern)
            final = pages(previous, intern)
            calls.append((read, final[len(read) :]))
        traces.append(calls)
    return traces


def replay(traces, width):
    if width < 1:
        raise ValueError("positive interleaving width required")
    visits = sum(len(r) + len(w) for trace in traces for r, w in trace)
    lru = Reuse(visits)
    distances = []
    writes = reads = 0
    schedule = []
    for pos in range(0, len(traces), width):
        group = traces[pos : pos + width]
        for turn in range(max(map(len, group))):
            for idx, trace in enumerate(group):
                if turn >= len(trace):
                    continue
                schedule.append([pos + idx, turn])
                history, new = trace[turn]
                reads += len(history)
                writes += len(new)
                for page in history:
                    distance = lru.access(page)
                    if distance is not None:
                        distances.append(distance)
                for page in new:
                    lru.access(page)
    limits = {}
    for gpu, cpu in BUDGETS:
        ng = gpu * GIB // PAGE
        # Same private tail reservation as the bounded TP2 experiments.
        nc = cpu * GIB // PAGE - 192
        g_hits = sum(d < ng for d in distances)
        misses = sum(d >= ng + nc for d in distances)
        limits[f"{gpu}/{cpu}"] = dict(
            gpu_pages=ng,
            cpu_pages=nc,
            gpu_hits=g_hits,
            cpu_hits=len(distances) - g_hits - misses,
            reloaded_pages=misses,
            reloaded_gib=misses * PAGE / GIB,
            miss_fraction=misses / len(distances) if distances else None,
        )
    return dict(
        width=width,
        schedule=schedule,
        logical_reads=reads,
        generated_pages=writes,
        first_reads=reads - len(distances),
        repeated_reads=len(distances),
        unique_pages=len(lru.last),
        unique_gib=len(lru.last) * PAGE / GIB,
        distance_gib=quantiles([x * PAGE / GIB for x in distances]),
        budgets=limits,
    )


def sensitivity(tok, sets):
    """Keep group size separate from total corpus size, sharing page identities."""
    groups = {}
    if "pressure" in sets and "small" in sets:
        for n in (4, 6, 8):
            if len(sets["small"]) >= n:
                groups[f"pressure+small{n}"] = sets["pressure"] + sets["small"][:n]
    if "long" in sets:
        groups["long-first4"] = sets["long"][:4]
    result = {}
    for name, rows in groups.items():
        if len({x["task"] for x in rows}) != len(rows):
            raise ValueError("repeated task in capacity cohort")
        result[name] = dict(
            sessions=[r["session"] for r in rows],
            **replay(histories(tok, rows), len(rows)),
        )
    return result


def calibrate(path):
    rows = sorted(
        map(json.loads, path.read_text().splitlines()), key=lambda r: r["timestamp"]
    )
    stamps = [x["timestamp"] for x in rows]
    seen = set()
    counts = []
    for row in rows:
        ids = row["hash_ids"][: row["input_length"] // 512]
        counts.append(sum(x in seen for x in ids))
        seen.update(ids)
    return dict(
        requests=len(rows),
        arrival_gap_ms=quantiles([b - a for a, b in zip(stamps, stamps[1:])]),
        seconds=(max(stamps) - min(stamps)) / 1000,
        repeated_blocks=sum(counts),
        inputs=quantiles([r["input_length"] for r in rows]),
        outputs=quantiles([r["output_length"] for r in rows]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("datasets", "model", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    from transformers import AutoTokenizer
    from sglang.benchmark.datasets.agentic_trace import AgenticTraceDataset

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    data, sets = {}, {}
    for path in sorted(args.datasets.glob("*/subsets/*/frozen.jsonl")):
        rows = list(map(json.loads, path.read_text().splitlines()))
        if not rows:
            continue
        raw = AgenticTraceDataset(str(path.with_name("agentic.json")), -1, 32, 0, None)
        loaded = raw.load(tok, str(args.model))
        if [len(x.prompt) for x in loaded] != [len(r["calls"]) for r in rows]:
            raise ValueError("SGLang multi-turn loader dropped calls")
        traces = histories(tok, rows)
        name = path.parent.name
        if name in data:
            raise ValueError("duplicate subset name")
        if path.parents[2].name == "swe-smith":
            sets[name] = rows
        data[name] = {
            str(n): replay(traces, n) for n in (1, 4, 8, 16) if n <= len(traces)
        }
        print("checked", name, len(rows), flush=True)
    if not data:
        raise ValueError("no experiment subsets found")
    production = {
        f.stem: calibrate(f) for f in (args.datasets / "mooncake").glob("*trace.jsonl")
    }
    write(
        args.output,
        dict(
            model="full causal pages, serial exclusive LRU, no sparse prediction or DCA",
            production=production,
            subsets=data,
            sensitivity=sensitivity(tok, sets),
        ),
    )


if __name__ == "__main__":
    main()
