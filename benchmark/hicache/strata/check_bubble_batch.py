"""Positive Bubble gate with real LooGLE Host hits, no delayed/fake transfers.

Use a dedicated TP1 Qwen7B server with 65536 GPU tokens, 8GB Host, chunk1024,
kernel/page1 and the same Strata switches as check_attribution.py. Two long
contexts fit together. Two other documents naturally evict their GPU KV.
GPU-hot B2 repeats calibrate small-suffix compute independently of loading.
An independent Decode then overlaps a batched B2 restore. Inspect attribution
events for actual retention/resumption; this client alone proves no overlap.
"""

import argparse
import concurrent.futures
import json
import time
from pathlib import Path

import requests
from transformers import AutoTokenizer

from sglang.benchmark.datasets.frozen_prefix import FrozenPrefixDataset


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-url", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--trace", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--cancel-retained",
        type=Path,
        help="Diagnostic event JSONL: cancel one request in the final real retained batch",
    )
    args = p.parse_args()
    if args.output.exists() or args.repeats < 1:
        p.error("output must be new and repeats positive")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rows = FrozenPrefixDataset(str(args.trace), 32).load(tok)
    trace = json.loads(args.trace.read_text())
    bundle = json.loads((args.trace.parent / trace["bundle"]).read_text())
    documents = {r["id"]: r["document"] for r in bundle["requests"]}
    ids = [documents[r["id"]] for r in trace["requests"][: len(rows)]]
    chosen, seen = [], set()
    for i in sorted(range(len(rows)), key=lambda i: rows[i].prompt_len, reverse=True):
        if ids[i] not in seen:
            chosen.append(rows[i].prompt)
            seen.add(ids[i])
        if len(chosen) == 4:
            break
    assert len(chosen) == 4
    sources, pressure = chosen[:2], chosen[2:]

    def post(path, body):
        response = requests.post(args.base_url + path, json=body, timeout=180)
        response.raise_for_status()
        return (
            response.json()
            if "application/json" in response.headers.get("content-type", "")
            else response.text
        )

    def generate(ids, rid=None):
        return post(
            "/generate",
            dict(
                input_ids=ids,
                rid=rid,
                sampling_params=dict(temperature=0, max_new_tokens=8, ignore_eos=True),
            ),
        )

    info = requests.get(args.base_url + "/server_info", timeout=30).json()
    assert info["max_total_tokens"] == 65536 and info["enable_hierarchical_cache"]
    report = dict(server=info, context_lengths=list(map(len, chosen)), cases=[])
    for iteration in range(args.repeats):
        post("/flush_cache", {})
        for prompt in sources:
            generate(prompt)
        # A B2 GPU hit has a different shape from two sequential B1 hits.
        for _ in range(2):
            reference = generate(sources)
            assert all(
                r["meta_info"].get("cached_tokens_details", {}).get("host", 0) == 0
                for r in reference
            )
        for prompt in pressure:
            generate(prompt)
        response = requests.post(
            args.base_url + "/generate",
            json=dict(
                input_ids=tok.encode("Count sequentially from one and keep counting:"),
                sampling_params=dict(temperature=0, max_new_tokens=96, ignore_eos=True),
                stream=True,
            ),
            stream=True,
            timeout=180,
        )
        response.raise_for_status()
        lines = response.iter_lines()
        for line in lines:
            if line.startswith(b"data: ") and line != b"data: [DONE]":
                break
        else:
            raise RuntimeError("independent Decode produced no output")
        cancel = args.cancel_retained is not None and iteration == args.repeats - 1
        retained = False
        if cancel:
            offset = args.cancel_retained.stat().st_size
            ids = [f"graph-held-{iteration}-{i}" for i in range(len(sources))]
            with concurrent.futures.ThreadPoolExecutor(1) as executor:
                future = executor.submit(generate, sources, ids)
                deadline = time.monotonic() + 10
                while not future.done() and time.monotonic() < deadline:
                    with args.cancel_retained.open() as stream:
                        stream.seek(offset)
                        rows = stream.read().splitlines()
                    for row in rows:
                        try:
                            item = json.loads(row)
                        except json.JSONDecodeError:
                            continue
                        if (
                            item["kind"] == "bubble_retain"
                            and ids[0] in item["requests"]
                        ):
                            retained = True
                            break
                    if retained:
                        post("/abort_request", dict(rid=ids[0]))
                        break
                    time.sleep(0.002)  # Observe only; no delayed IO or forced policy.
                result = future.result()
        else:
            result = generate(sources)
        decode_result = None
        for line in lines:
            if line.startswith(b"data: ") and line != b"data: [DONE]":
                decode_result = json.loads(line[6:])
        response.close()
        report["cases"].append(
            dict(
                reference=reference,
                result=result,
                decode=decode_result,
                cancel=cancel,
                observed_retention=retained,
            )
        )
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        assert decode_result["meta_info"]["completion_tokens"] == 96
        if cancel:
            assert retained, "no real retained batch observed; cancellation not covered"
        for i, (original, restored, prompt) in enumerate(
            zip(reference, result, sources)
        ):
            if cancel and i == 0:
                assert restored["meta_info"]["finish_reason"]["type"] == "abort"
                continue
            assert restored["output_ids"] == original["output_ids"]
            assert restored["meta_info"]["num_retractions"] == 0
            assert (
                restored["meta_info"]["cached_tokens_details"]["host"]
                > len(prompt) // 2
            )
        print(
            "case",
            iteration,
            "host",
            [r["meta_info"]["cached_tokens_details"]["host"] for r in result],
            flush=True,
        )
        post("/flush_cache", {})
    generate(tok.encode("What is 2+2?"))
    post("/flush_cache", {})
    report["passed"] = True
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
