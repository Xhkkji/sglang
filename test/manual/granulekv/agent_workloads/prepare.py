"""Index recorded trajectories without executing actions, evaluating patches or using a GPU."""

import argparse
import hashlib
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def split(task):
    # Keep different attempts at the same task on the same side.
    return "validation" if int(digest("42:" + task), 16) % 5 == 0 else "screen"


def normalize(messages):
    out = []
    for src in messages:
        role = src["role"]
        if role not in ("user", "assistant", "tool", "system"):
            raise ValueError("unknown_role")
        content = src.get("content") or ""
        if isinstance(content, list):
            if not all(isinstance(x, dict) and x["type"] == "text" for x in content):
                raise ValueError("non_text")
            content = "\n".join(x["text"] for x in content)
        if not isinstance(content, str):
            raise ValueError("non_text")
        msg = dict(role=role, content=content)
        if src.get("tool_calls"):
            calls = []
            for t in src["tool_calls"]:
                fn = t["function"]
                args = fn["arguments"]
                if isinstance(args, str):
                    args = json.loads(args)
                if not isinstance(args, dict):
                    raise ValueError("non_object_arguments")
                calls.append(dict(t, function=dict(fn, arguments=args)))
            msg["tool_calls"] = calls
        for k in ("tool_call_id", "tool_call_ids", "name"):
            if k in src:
                msg[k] = src[k]
        out.append(msg)
    return out


def is_observation(msg, source, i):
    # SWE-smith also has text-based function calls. A user-formatted command
    # result in that representation is not a second human conversation turn.
    return msg["role"] == "tool" or (
        source == "swe-smith"
        and msg["role"] == "user"
        and i > 1
        and msg["content"].lower().startswith(("observation:", "your command"))
    )


def common(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
    )


def turns(tok, source, messages):
    """Use Qwen's template once. Tokenize only between special-token boundaries."""
    text = tok.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    header, stop = "<|im_start|>assistant\n", "<|im_end|>"
    chunks = text.split(header)
    ids = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
    if (
        not ids
        or len(chunks) != len(ids) + 1
        or any("<|im_start|>" in m["content"] or stop in m["content"] for m in messages)
    ):
        raise ValueError("ambiguous_template_boundary")

    def encode(text):
        return tok.backend_tokenizer.encode(text, add_special_tokens=False).ids

    head = encode(header)
    # A new prompt includes the previous generated answer, but not its stop
    # token in the reusable output. Check BPE joins at the generation boundary.
    prev_prompt = cached = user = start = 0
    prefix = len(encode(chunks[0]))
    rows = []
    for idx, i in enumerate(ids):
        new = messages[start:i]
        if not new:
            raise ValueError("missing_delta")
        obs = [is_observation(m, source, j) for j, m in enumerate(new, start)]
        user += sum(m["role"] == "user" and not o for o, m in zip(obs, new))
        response, end, rest = chunks[idx + 1].partition(stop)
        if not end:
            raise ValueError("missing_stop")
        prompt = prefix + len(head)
        answer = encode(response)
        tool_tokens = sum(len(encode(m["content"])) for o, m in zip(obs, new) if o)
        reusable = min(cached, prompt - 1)
        rows.append(
            dict(
                call=idx,
                parent=idx - 1 if idx else None,
                user_turn=user,
                assistant_index=i,
                observations=sum(obs),
                tool_tokens=tool_tokens,
                prompt_tokens=prompt,
                output_tokens=len(answer),
                previous_prompt_lcp=min(prev_prompt, reusable),
                reusable_tokens=reusable,
                delta_tokens=prompt - reusable,
                extend_tokens=prompt - reusable // 16 * 16,
                pages=prompt // 16,
                tail=prompt % 16,
                kv_bytes_rank=prompt * 98304,
            )
        )
        canonical = encode(header + response)
        cached = prefix + common(head + answer, canonical)
        prev_prompt = prompt
        cursor = prefix + len(canonical)
        prefix = cursor + len(encode(stop + rest))
        start = i + 1
    return rows


def load_rows(source, path, group):
    if source == "swe-smith":
        import pyarrow.parquet as pq

        table = pq.ParquetFile(path).read_row_group(
            group, columns=["messages", "instance_id", "traj_id"], use_threads=False
        )
        for b in table.to_batches(32):
            for row in b.to_pylist():
                yield row["instance_id"], row["traj_id"], json.loads(row["messages"])
    elif source == "tau-bench":
        for i, row in enumerate(json.loads(path.read_bytes())):
            yield (f"{path.stem}:{row['task_id']}", f"{path.stem}:{i}", row["traj"])
    else:
        # Keep a deterministic, fixed-size conversation control, without joining
        # unrelated chunks from the same upstream document.
        rows = json.loads(path.read_bytes())
        rows.sort(key=lambda row: digest("42:" + row["id"]))
        taken = 0
        for row in rows:
            seq = row["conversations"]
            if (
                not 8 <= len(seq) <= 20
                or len(seq) % 2
                or any(
                    x["from"] != ("human" if i % 2 == 0 else "gpt")
                    for i, x in enumerate(seq)
                )
            ):
                continue
            yield (
                row["id"].rsplit("_", 1)[0],
                row["id"],
                [
                    dict(
                        role="user" if x["from"] == "human" else "assistant",
                        content=x["value"],
                    )
                    for x in seq
                ],
            )
            taken += 1
            if taken == 1024:
                return


def init(model):
    global tokenizer
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)


def process(job):
    source, file, group, dest = job
    skipped = Counter()
    with dest.open("x") as out:
        for offset, (task, key, raw) in enumerate(load_rows(source, file, group)):
            try:
                msgs = normalize(raw)
                calls = turns(tokenizer, source, msgs)
            except json.JSONDecodeError:
                skipped["invalid_arguments_json"] += 1
                continue
            except ValueError as exc:
                skipped[str(exc)] += 1
                continue
            record = dict(
                source=source,
                task=task,
                session=key,
                split=split(task),
                file=file.name,
                group=group,
                row=offset,
                calls=calls,
            )
            out.write(json.dumps(record, separators=(",", ":")) + "\n")
    print(dest.name, dict(skipped), flush=True)
    return skipped


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--sources",
        nargs="+",
        default=["swe-smith", "tau-bench", "sharegpt"],
        choices=["swe-smith", "tau-bench", "sharegpt"],
    )
    args = p.parse_args()
    import pyarrow.parquet as pq

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    args.output.mkdir(parents=True, exist_ok=False)
    jobs = []
    for source in args.sources:
        paths = sorted(
            (args.datasets / source / "raw").glob(
                "tool-*.parquet" if source == "swe-smith" else "*.json"
            )
        )
        if not paths:
            raise FileNotFoundError(source)
        for path in paths:
            count = (
                pq.ParquetFile(path).metadata.num_row_groups
                if source == "swe-smith"
                else 1
            )
            for group in range(count):
                jobs.append(
                    (
                        source,
                        path,
                        group,
                        args.output / f"{source}-{path.stem}-{group}.jsonl",
                    )
                )
    with ProcessPoolExecutor(
        args.workers, initializer=init, initargs=(args.model,)
    ) as pool:
        errors = list(pool.map(process, jobs))
    stats = {job[-1].name: dict(e) for job, e in zip(jobs, errors)}
    (args.output / "excluded.json").write_text(json.dumps(stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
