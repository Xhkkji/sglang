"""Frozen TP2 LooGLE cohort. Never truncate an input or tokenize the question separately."""

import os
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "benchmark/hicache/strata"))
from prepare_loogle import (
    TEMPLATE,
    digest,
    make_trace,
    prompt_ids,
    read_rows,
    token_digest,
)

MODEL = os.getenv("GKV_MODEL_14B", "/data/xhk/models/Qwen2.5-14B-Instruct-1M")
GROUPS = "ABC"


def documents():
    return json.loads((HERE / "loogle_documents.json").read_text())


def prefix(rows):
    limit = min(len(x) for x in rows) - 1
    n = next((i for i, col in enumerate(zip(*rows)) if len(set(col)) != 1), limit)
    return rows[0][: min(limit, n) // 16 * 16]


def prepare(folder, out, *, model=MODEL):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    docs = documents()
    by_doc = {key: [] for key in docs}
    sources = {}
    for task in ("shortdep_qa", "longdep_qa"):
        path = folder / (task + ".jsonl")
        sources[task] = hashlib.sha256(path.read_bytes()).hexdigest()
        for row in read_rows(path, task):
            key = digest(row["context"])
            if key in by_doc:
                by_doc[key].append(row)
    bundle = dict(
        schema="strata-loogle-v1",
        template=TEMPLATE,
        sources=sources,
        tokenizer=dict(
            model=model, chat_template_sha256=digest(tok.chat_template or "")
        ),
        context_length=32768,
        output_limit=32,
        documents={},
        requests=[],
    )
    prefixes = []
    for i, (key, expected) in enumerate(docs.items()):
        group = GROUPS[i // 4]
        rows = by_doc[key]
        if len(rows) < 10:
            raise ValueError("incomplete source cohort")
        body = rows[0]["context"]
        bundle["documents"][key] = body
        prompts = [prompt_ids(tok, body, row["question"]) for row in rows]
        ids = prefix(prompts)
        if (model == MODEL and len(ids) != expected) or any(
            len(p) + 128 > 32768 or not 1 <= len(p) - len(ids) <= 1024 for p in prompts
        ):
            raise ValueError(f"tokenizer, DCA or suffix differs at {key}")
        prefixes.append(
            dict(document=key, group=group, ids=ids, sha256=token_digest(ids))
        )
        for row, p in zip(rows, prompts):
            bundle["requests"].append(
                dict(
                    id=f"{row['task']}:{row['id']}",
                    document=key,
                    group=group,
                    question=row["question"],
                    answer=row["answer"],
                    input_tokens=len(p),
                    output_tokens=32,
                    token_sha256=token_digest(p),
                )
            )
    if model != MODEL and (len(prefixes) != 12 or sum(len(d["ids"]) for d in prefixes) != 260080):
        raise ValueError("unexpected TP1 frozen workload")
    out.mkdir(exist_ok=False)
    for name, data in (("bundle", bundle), ("prefixes", prefixes)):
        (out / (name + ".json")).write_text(json.dumps(data, ensure_ascii=False) + "\n")
    for group in GROUPS:
        for n in (8, 16, 32):
            trace(out, group, n)
    print(
        len(prefixes),
        "documents",
        len(bundle["requests"]),
        "queries",
        sum(len(p["ids"]) // 16 for p in prefixes),
        "logical pages",
    )


def trace(folder, group, n):
    raw = (folder / "bundle.json").read_bytes()
    requests = json.loads(raw)["requests"]
    selected = []
    for doc in list(documents())[GROUPS.index(group) * 4 :][:4]:
        selected.extend([x for x in requests if x["document"] == doc][: n // 4])
    if len(selected) != n or len({x["id"] for x in selected}) != n:
        raise ValueError("invalid group")
    data = make_trace(selected, 42, 1.0)
    data.update(bundle="bundle.json", bundle_sha256=hashlib.sha256(raw).hexdigest())
    (folder / f"{group}-{n}.json").write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.source, args.output)
