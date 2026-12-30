"""Select natural history snapshots plus consecutive tool returns. CPU only."""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

from build_sets import check_call, write
from capacity import pages, replay
from prepare import digest, load_rows, normalize


def select(index, low, high, count, calls, split):
    """One window per task, no truncation and no padding to a synthetic context."""
    candidates = {}
    with gzip.open(index, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row["split"] != split:
                continue
            seq = row["calls"]
            for start in range(len(seq) - calls + 1):
                segment = seq[start : start + calls]
                if segment[0]["prompt_tokens"] < low:
                    continue
                if any(x["prompt_tokens"] + x["output_tokens"] > high for x in segment):
                    continue
                key = digest("42:agent:" + row["session"])
                task = row["task"]
                if task not in candidates or key < candidates[task][0]:
                    candidates[task] = key, dict(row, calls=segment, start=start)
                break
    return [row for _, row in sorted(candidates.values())[:count]]


def expand(root, rows):
    positions = defaultdict(dict)
    for row in rows:
        positions[row["file"], row["group"]][row["row"]] = row
    for (file, group), wanted in positions.items():
        for idx, (task, session, messages) in enumerate(
            load_rows("swe-smith", root / "raw" / file, group)
        ):
            if idx in wanted:
                row = wanted.pop(idx)
                if (row["task"], row["session"]) != (task, session):
                    raise ValueError("source and index differ")
                row["messages"] = normalize(
                    messages[: row["calls"][-1]["assistant_index"] + 1]
                )
            if not wanted:
                break
        if wanted:
            raise ValueError("source row absent")


def measure(tok, rows):
    intern, traces = {}, []
    for row in rows:
        previous, calls = [], []
        for i, c in enumerate(row["calls"]):
            # First call is a fresh snapshot. Only later calls have a parent in this replay.
            prompt, ans = check_call(
                tok, row, c if i else dict(c, reusable_tokens=0), previous
            )
            previous = prompt + ans
            read = pages(prompt, intern)
            written = pages(previous, intern)
            calls.append((read, written[len(read) :]))
        traces.append(calls)
    return {
        str(n): replay(traces[:n], n)
        for n in (4, 8, 16, 24, 32, 48, 64)
        if n <= len(rows)
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("datasets", "model", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--split", choices=("screen", "validation"), default="screen")
    a = p.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    a.output.mkdir(parents=True, exist_ok=False)
    root = a.datasets / "swe-smith"
    for low, high in ((24, 32), (48, 64)):
        rows = select(
            root / "processed/sessions.jsonl.gz",
            low * 1024,
            high * 1024,
            64,
            4,
            a.split,
        )
        if len(rows) < 64:
            raise ValueError("insufficient distinct tasks")
        expand(root, rows)
        stats = measure(tok, rows)
        name = f"{high}K"
        write(
            a.output / (name + ".json"),
            dict(
                split=a.split,
                template=digest(tok.chat_template),
                sessions=[row["session"] for row in rows],
                full_scan_lru=stats,
            ),
        )
        with (a.output / (name + ".jsonl")).open("x") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        for width, r in stats.items():
            print(
                name,
                width,
                round(r["unique_gib"], 2),
                round(r["distance_gib"]["p50"], 2),
                {k: round(v["miss_fraction"], 4) for k, v in r["budgets"].items()},
                flush=True,
            )


if __name__ == "__main__":
    main()
