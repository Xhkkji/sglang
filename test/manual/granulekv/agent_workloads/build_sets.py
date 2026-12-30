"""Create reusable data views and measure Qwen-14B input boundaries from the recorded history."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from prepare import common, digest, load_rows, normalize

# Target lengths are for the last pre-generation prompt, never a cut through a message.
# Reserve validation tasks for the long-context transfer check.
SPECS = {
    "swe-smith": [
        ("smoke", 4, 4, 16, "screen"),
        ("small", 8, 8, 16, "screen"),
        ("pressure", 4, 16, 32, "screen"),
        ("long", 32, 32, 128, "validation"),
    ],
    "tau-bench": [("tools", 8, 0, 32, "screen")],
    "sharegpt": [("dialogue", 32, 0, 16, "screen")],
}


def write(path, obj):
    with path.open("x") as out:
        json.dump(obj, out, ensure_ascii=False, indent=2)
        out.write("\n")


def quantiles(values):
    if not values:
        return {}
    return dict(
        zip(
            ("p50", "p90", "p99", "max"),
            np.percentile(values, [50, 90, 99, 100]).tolist(),
        )
    )


def profile(index, output, source):
    """Keep offsets into the immutable raw files. Do not copy full prompts per turn."""
    counters = Counter()
    samples = defaultdict(list)
    tasks, keys, candidates = set(), set(), []
    with gzip.open(output / "sessions.jsonl.gz", "xt") as out:
        for file in sorted(index.glob(source + "-*.jsonl")):
            with file.open() as inp:
                for line in inp:
                    row = json.loads(line)
                    if row["session"] in keys:
                        raise ValueError("duplicate session")
                    keys.add(row["session"])
                    tasks.add(row["task"])
                    calls = row["calls"]
                    out.write(line)
                    samples["turns"].append(len(calls))
                    samples["last_prompt"].append(calls[-1]["prompt_tokens"])
                    counters["sessions"] += 1
                    counters[row["split"]] += 1
                    counters["sessions_over_32k"] += any(
                        x["prompt_tokens"] > 32768 for x in calls
                    )
                    counters["sessions_extend_over_1024"] += any(
                        x["extend_tokens"] > 1024 for x in calls[1:]
                    )
                    counters["sessions_multiple_users"] += calls[-1]["user_turn"] >= 2
                    for x in calls:
                        counters["calls"] += 1
                        counters["observations"] += x["observations"]
                        for field in ("prompt_tokens", "output_tokens"):
                            samples[field].append(x[field])
                        if x["observations"]:
                            samples["tool_tokens"].append(x["tool_tokens"])
                        n = x["prompt_tokens"]
                        counters["over_32k"] += n > 32768
                        counters["beyond_server_length"] += (
                            n + x["output_tokens"] > 34816
                        )
                        if x["call"]:
                            counters["returns"] += 1
                            counters["extend_over_1024"] += x["extend_tokens"] > 1024
                            counters["over_32k_or_extend"] += (
                                n > 32768 or x["extend_tokens"] > 1024
                            )
                            counters["extend_only_le_32k"] += (
                                n <= 32768 and x["extend_tokens"] > 1024
                            )
                            counters["raw_delta_over_1024"] += x["delta_tokens"] > 1024
                            samples["delta_tokens"].append(x["delta_tokens"])
                            samples["extend_tokens"].append(x["extend_tokens"])
                            samples["reusable_fraction"].append(
                                x["reusable_tokens"] / n
                            )
                    row["calls"] = calls[:8]
                    candidates.append(row)
    if not keys:
        raise ValueError(f"no valid rows in {source}")
    exclusions = json.loads((index / "excluded.json").read_text())
    counter = Counter()
    for name, errors in exclusions.items():
        if name.startswith(source + "-"):
            counter.update(errors)
    write(
        output / "summary.json",
        dict(
            tasks=len(tasks),
            counts=counters,
            excluded=counter,
            distributions={k: quantiles(v) for k, v in samples.items()},
        ),
    )
    return candidates


def choose(rows, source):
    used = set()
    groups = {}
    for name, target, low, high, split in SPECS[source]:
        ok, reasons = [], Counter()
        for r in rows:
            calls = r["calls"]
            if r["split"] != split:
                reasons["other_split"] += 1
                continue
            if len(calls) < 4:
                reasons["too_short"] += 1
                continue
            if source == "tau-bench" and (
                calls[-1]["user_turn"] < 2 or sum(x["observations"] for x in calls) < 2
            ):
                reasons["not_multiuser_and_tool"] += 1
                continue
            valid = [
                x for x in calls[3:] if low * 1024 <= x["prompt_tokens"] < high * 1024
            ]
            if not valid:
                reasons["length_outside_band"] += 1
                continue
            # Prefer eight calls where possible. Smoke uses the shortest legal prefix.
            end = valid[0 if name == "smoke" else -1]
            row = dict(r, calls=calls[: end["call"] + 1])
            ok.append(row)
        ok.sort(key=lambda r: digest("42:" + name + ":" + r["session"]))
        picked = []
        for r in ok:
            if r["task"] in used:
                reasons["task_already_used"] += 1
            elif len(picked) == target:
                reasons["quota"] += 1
            else:
                picked.append(r)
                used.add(r["task"])
        groups[name] = (
            picked,
            dict(
                target=target,
                actual=len(picked),
                split=split,
                last_prompt_kiband=[low, high],
                exclusions=reasons,
                seed=42,
            ),
        )
    return groups


def check_call(tok, row, call, previous):
    end = call["assistant_index"]
    prefix = row["messages"][:end]
    # Independent check against the actual, unabridged prompt of every chosen turn.
    ids = tok.apply_chat_template(
        prefix, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    if (
        len(ids) != call["prompt_tokens"]
        or min(len(ids) - 1, common(previous, ids)) != call["reusable_tokens"]
    ):
        raise ValueError(f"template mismatch: {row['session']} call {call['call']}")
    full = tok.apply_chat_template(
        row["messages"][: end + 1],
        tokenize=False,
        add_generation_prompt=False,
    )
    prompt = tok.apply_chat_template(prefix, tokenize=False, add_generation_prompt=True)
    if not full.startswith(prompt) or not full.endswith("<|im_end|>\n"):
        raise ValueError("unsupported assistant template")
    ans = tok.encode(full[len(prompt) : -len("<|im_end|>\n")], add_special_tokens=False)
    if len(ans) != call["output_tokens"]:
        raise ValueError("response mismatch")
    return ids, ans


def materialize(dataset, source, groups, tok):
    wanted = defaultdict(dict)
    for rows, _ in groups.values():
        for r in rows:
            wanted[r["file"], r["group"]][r["row"]] = r
    for (file, group), positions in wanted.items():
        for i, (task, key, raw) in enumerate(
            load_rows(source, dataset / source / "raw" / file, group)
        ):
            if i not in positions:
                continue
            r = positions.pop(i)
            if (task, key) != (r["task"], r["session"]):
                raise ValueError("raw data changed")
            r["messages"] = normalize(raw[: r["calls"][-1]["assistant_index"] + 1])
            if not positions:
                break
        if positions:
            raise ValueError("missing raw record")

    for name, (rows, meta) in groups.items():
        sessions, trajectories = [], []
        for row in rows:
            steps = []
            previous = []
            start = 0
            for call in row["calls"]:
                end = call["assistant_index"]
                ids, ans = check_call(tok, row, call, previous)
                previous = ids + ans
                steps.append(
                    dict(messages=row["messages"][start:end], prompt_tokens=len(ids))
                )
                start = end + 1
            sessions.append(row["session"])
            trajectories.append(steps)
        meta.update(
            source=source, sessions=sessions, template_sha256=digest(tok.chat_template)
        )
        yield name, meta, rows, trajectories


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("datasets", "model", "index", "output"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    for source in SPECS:
        folder = args.output / source
        processed = folder / "processed"
        processed.mkdir(parents=True)
        rows = profile(args.index, processed, source)
        groups = choose(rows, source)
        for name, meta, selected, deltas in materialize(
            args.datasets, source, groups, tok
        ):
            dest = folder / "subsets" / name
            dest.mkdir(parents=True)
            write(dest / "manifest.json", meta)
            write(dest / "agentic.json", dict(metadata=meta, conversations=deltas))
            with (dest / "frozen.jsonl").open("x") as out:
                for r in selected:
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(source, name, len(selected), flush=True)


if __name__ == "__main__":
    main()
