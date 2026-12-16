"""Freeze a content-addressed LooGLE cohort and Poisson trace for HiCache.

No network access. Source JSONL files and their revision must be supplied.
The short-QA document cohort is joined to long-QA by exact context, never title
or split-local doc_id. Counts alone do not prove the original paper sample IDs.
"""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

TEMPLATE = "Answer the question using the document. Give a concise answer.\n\nDocument:\n{context}\n\nQuestion: {question}\nAnswer:"


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def token_digest(ids):
    return digest(json.dumps(ids, separators=(",", ":")))


def prompt_ids(tokenizer, context, question):
    content = TEMPLATE.format(context=context, question=question)
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=False,
    )


def read_rows(path, task):
    rows = []
    with Path(path).open() as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("id", "context", "question", "answer", "title"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"{path}:{line_no}: invalid {key}")
            if row.get("task") != task:
                raise ValueError(f"{path}:{line_no}: expected {task}")
            rows.append(row)
    return rows


def prepare(short_rows, long_rows, tokenizer, context_length=32768, output_limit=256):
    if context_length <= output_limit or output_limit < 1:
        raise ValueError("invalid context/output budget")
    bodies = {row["context"] for row in short_rows}
    documents = {digest(body): body for body in sorted(bodies)}
    selected = short_rows + [r for r in long_rows if r["context"] in bodies]
    requests, rejected, seen = [], [], set()
    for row in selected:
        key = f"{row['task']}:{row['id']}"
        if key in seen:
            raise ValueError(f"duplicate query identity: {key}")
        seen.add(key)
        ids = prompt_ids(tokenizer, row["context"], row["question"])
        # Reserve the same maximum output budget for every prompt, independent
        # of its reference answer length. Never truncate context or change RoPE.
        if len(ids) + output_limit > context_length:
            rejected.append(dict(id=key, reason="context_limit", input_tokens=len(ids)))
            continue
        length = min(
            output_limit,
            max(1, len(tokenizer.encode(row["answer"], add_special_tokens=False))),
        )
        requests.append(
            dict(
                id=key,
                document=digest(row["context"]),
                question=row["question"],
                answer=row["answer"],
                output_tokens=length,
                input_tokens=len(ids),
                token_sha256=token_digest(ids),
            )
        )
    used = {r["document"] for r in requests}
    return dict(
        schema="strata-loogle-v1",
        template=TEMPLATE,
        context_length=context_length,
        output_limit=output_limit,
        documents={k: v for k, v in documents.items() if k in used},
        requests=requests,
        rejected=rejected,
        source_documents=len(documents),
        source_queries=len(selected),
        cohort="shortdep_qa contexts plus exact-context longdep_qa matches",
        paper_sample_identity_verified=False,
    )


def make_trace(requests, seed, rate):
    if rate <= 0 or not math.isfinite(rate):
        raise ValueError("request rate must be positive and finite")
    rng = random.Random(seed)
    ordered = list(requests)
    rng.shuffle(ordered)
    elapsed = 0.0
    trace = []
    for i, row in enumerate(ordered):
        if i:
            elapsed += rng.expovariate(rate) * 1000
        trace.append(dict(id=row["id"], timestamp_ms=elapsed))
    return dict(seed=seed, request_rate=rate, requests=trace)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--short-qa", type=Path, required=True)
    p.add_argument("--long-qa", type=Path, required=True)
    p.add_argument("--source-revision", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("output must be a new directory")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    bundle = prepare(
        read_rows(args.short_qa, "shortdep_qa"),
        read_rows(args.long_qa, "longdep_qa"),
        tok,
    )
    bundle["tokenizer"] = dict(
        model=args.model, chat_template_sha256=digest(tok.chat_template or "")
    )
    bundle["sources"] = [
        dict(
            file=f.name,
            revision=args.source_revision,
            sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
        )
        for f in (args.short_qa, args.long_qa)
    ]
    if not bundle["requests"]:
        raise ValueError("no requests fit the model")
    args.output.mkdir()
    (args.output / "bundle.json").write_text(
        json.dumps(bundle, ensure_ascii=False) + "\n"
    )
    for seed in (42, 43, 44):
        trace = make_trace(bundle["requests"], seed, 1.0)
        trace.update(
            bundle="bundle.json",
            bundle_sha256=hashlib.sha256(
                (args.output / "bundle.json").read_bytes()
            ).hexdigest(),
        )
        (args.output / f"trace-{seed}.json").write_text(json.dumps(trace) + "\n")
    print(
        json.dumps(
            dict(
                source_documents=bundle["source_documents"],
                source_queries=bundle["source_queries"],
                kept_documents=len(bundle["documents"]),
                kept_queries=len(bundle["requests"]),
                rejected=len(bundle["rejected"]),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
