"""Select a bounded, high-reuse LooGLE diagnostic from an accepted frozen bundle.

Distinct real questions, unmodified prompts/answers/output budgets, cold start.
This selected cohort is not the paper's original shuffled full-dataset workload.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics

from prepare_loogle import make_trace


def select(bundle, documents=6, questions=24):
    groups = defaultdict(list)
    for row in bundle["requests"]:
        groups[row["document"]].append(row)
    eligible = [
        (statistics.median(r["input_tokens"] for r in rows), key)
        for key, rows in groups.items()
        if len(rows) >= questions
        and 16000 <= statistics.median(r["input_tokens"] for r in rows) <= 31000
    ]
    chosen = sorted(eligible, key=lambda item: (-item[0], item[1]))[:documents]
    if len(chosen) != documents:
        raise ValueError("not enough eligible long documents")
    rows = [
        r
        for _, key in chosen
        for r in sorted(groups[key], key=lambda r: r["id"])[:questions]
    ]
    return rows, [key for _, key in chosen]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--documents", type=int, default=6)
    p.add_argument("--questions", type=int, default=24)
    args = p.parse_args()
    raw = args.bundle.read_bytes()
    bundle = json.loads(raw)
    if args.documents < 1 or args.questions < 1:
        p.error("documents and questions must be positive")
    rows, documents = select(bundle, args.documents, args.questions)
    trace = make_trace(rows, 42, 1)
    trace.update(
        bundle=str(args.bundle.resolve()),
        bundle_sha256=hashlib.sha256(raw).hexdigest(),
        scope=f"selected high-reuse diagnostic; {args.documents} long documents x {args.questions} distinct questions; cold cache",
        selection=f"longest median input among 16K–31K documents with >={args.questions} questions; first{args.questions} query IDs",
        documents=documents,
        input_tokens=sum(r["input_tokens"] for r in rows),
        output_tokens=sum(r["output_tokens"] for r in rows),
        median_input_tokens=statistics.median(r["input_tokens"] for r in rows),
    )
    with args.output.open("x") as stream:
        stream.write(json.dumps(trace, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in trace.items() if k not in ("requests", "documents")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
