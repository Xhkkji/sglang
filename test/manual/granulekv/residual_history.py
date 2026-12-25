"""Audit archived dynamic outputs, without inferring batch shape from timing."""

import argparse
import json
from pathlib import Path

from residual_numeric import question, records
from semantic_index import load


def audit(root, trace="all", routes=("ssd", "D4")):
    if load(root / "result.json")["status"] != "PASS":
        raise ValueError("incomplete history")
    details = {}
    for route in routes:
        label = trace + "-" + route
        row = load(root / (label + ".json"))
        if not details:
            schedule = [
                (question(q["rid"]), q["planned_s"]) for q in row["requests_detail"]
            ]
        elif schedule != [
            (question(q["rid"]), q["planned_s"]) for q in row["requests_detail"]
        ]:
            raise ValueError("request schedule changed")
        events = [
            {
                question(e["rid"]): e
                for e in records(root / f"events-{rank}.jsonl")
                if e["rid"].startswith(label + "-")
            }
            for rank in (0, 1)
        ]
        if any(set(ev) != set(dict(schedule)) for ev in events):
            raise ValueError("missing scheduled request")
        details[route] = {}
        seen = {}
        requests = {question(q["rid"]): q for q in row["requests_detail"]}
        for i, k in enumerate(sorted(requests, key=lambda k: events[0][k]["admitted"])):
            ev = events[0][k]
            if ev["ids"] != events[1][k]["ids"] or len(ev["ids"]) != 32:
                raise ValueError("different TP output")
            doc = requests[k]["document"]
            overlapping = [
                j
                for j in requests
                if j != k
                and events[0][j]["admitted"] < ev["retired"]
                and events[0][j]["retired"] > ev["admitted"]
            ]
            distance = None
            if doc in seen:
                last, _ = seen[doc]
                distance = {
                    "requests": i - last - 1,
                    "bytes_per_rank": sum(
                        size for pos, size in seen.values() if pos > last
                    ),
                }
            seen[doc] = i, ev["prefix"] * 98304
            details[route][k] = dict(
                distance=distance, overlapping=overlapping, ids=ev["ids"]
            )
    differences = []
    for k, _ in schedule:
        a, b = [details[r][k] for r in routes]
        if a["ids"] != b["ids"]:
            idx = next(i for i, (x, y) in enumerate(zip(a["ids"], b["ids"])) if x != y)
            differences.append(
                dict(
                    question=k,
                    step=idx + 1,
                    tokens=[a["ids"][idx], b["ids"][idx]],
                    different_overlaps=a["overlapping"] != b["overlapping"],
                )
            )
    return dict(differences=differences, requests=details)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    print(json.dumps(audit(p.parse_args().run), indent=2))
