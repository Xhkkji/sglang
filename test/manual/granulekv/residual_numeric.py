"""Reproduce admission order for diagnosis only. Do not use replay times as latency."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path


def records(path):
    with path.open() as stream:
        for line in stream:
            yield json.loads(line)


def question(rid):
    return rid.split("-", 2)[2]


def schedule_of(path, questions=None):
    batches = []
    seen = Counter()
    for item in records(path):
        if "batch" in item:
            batch = tuple(map(question, item["batch"]))
            if not 1 <= len(batch) <= 2 or len(set(batch)) != len(batch):
                raise ValueError("invalid diagnostic batch")
            batches.append(batch)
            seen.update(batch)
    if (
        not seen
        or any(n not in (32, 33) for n in seen.values())
        or (questions is not None and set(seen) != questions)
    ):
        raise ValueError("different questions or incomplete reference")
    return batches


def match_admissions(experiment):
    """Only expose due requests to the original sparse admission. Never fake slots."""
    from sglang.srt.mem_cache.storage.granulekv.multigpu.tp import TPCoordinator

    batches = schedule_of(Path(os.environ["GKV_LIMIT_MATCH"]))
    first = {}
    for i, batch in enumerate(batches):
        for rid in batch:
            first.setdefault(rid, i)
    admit = TPCoordinator.prepare_restore_batch

    def due(self, scheduler, running_batch):
        state = getattr(experiment, "state", {})
        if not state.get("check") or not scheduler.waiting_queue:
            return admit(self, scheduler, running_batch)
        i = state.get("forwards", 0)
        queue = scheduler.waiting_queue
        allowed = [r for r in queue if first[question(r.rid)] <= i]
        allowed.sort(
            key=lambda r: (
                first[question(r.rid)],
                batches[first[question(r.rid)]].index(question(r.rid)),
            )
        )
        # If a referenced request arrived late, resume normal execution. The
        # comparator rejects a divergent batch history for matched attribution.
        if not allowed and not running_batch.reqs and not self.sessions:
            allowed = list(queue)
        visible = {r.rid for r in allowed}
        scheduler.waiting_queue = allowed
        try:
            return admit(self, scheduler, running_batch)
        finally:
            left = {r.rid for r in scheduler.waiting_queue}
            queue[:] = [r for r in queue if r.rid not in visible or r.rid in left]
            scheduler.waiting_queue = queue

    TPCoordinator.prepare_restore_batch = due


def read(path):
    schedule = schedule_of(path)
    steps = Counter()
    logits, masks, sampled = {}, {}, {}
    b = 0
    for row in records(path):
        if "ids" in row:
            for rid, ids, scores in zip(
                schedule[b], row["ids"], row["logits"], strict=True
            ):
                steps[rid] += 1
                if steps[rid] <= 32:
                    logits[rid, steps[rid]] = (ids, scores)
            b += 1
        elif "rid" in row:
            key = question(row["rid"]), row["step"], row["layer"]
            if "mask" in row:
                masks[key] = row["mask"]
            else:
                sampled[key] = (row["kv"], row["attention"])
    if (
        b != len(schedule)
        or len(logits) != 32 * len(steps)
        or len(masks) != 48 * len(logits)
        or len(sampled) != 3 * len(logits)
    ):
        raise ValueError("incomplete dynamic capture")
    return schedule, logits, masks, sampled


def compare(a, b):
    x, y = read(a), read(b)
    if x[1].keys() != y[1].keys():
        raise ValueError("different questions")
    result = {
        "matched_batches": x[0] == y[0],
        "steps": len(x[1]),
        "layers": len(x[2]),
        "samples": len(x[3]),
    }
    for kind, j, col in (
        ("mask", 2, None),
        ("kv", 3, 0),
        ("attention", 3, 1),
        ("top5", 1, None),
    ):
        diff = [
            k
            for k, v in x[j].items()
            if (v != y[j][k] if col is None else v[col] != y[j][k][col])
        ]
        result[kind] = dict(count=len(diff), first=diff[:1])
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("reference", type=Path)
    p.add_argument("trial", type=Path)
    a = p.parse_args()
    print(json.dumps(compare(a.reference, a.trial), indent=2))
