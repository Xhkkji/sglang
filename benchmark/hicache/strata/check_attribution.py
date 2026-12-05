"""Small real-host-hit scenario for instrumented and ordinary dedicated servers.

Natural eviction only: warm a complete LooGLE document and run a distinct long
one against a 32768-token GPU pool. Compare solo restore and restore during an
independent 96-token decode. Three repetitions default; flush after each case.
No fixed sleeps create GPU overlap and no SSD or private eviction API is used.
"""

import argparse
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
    p.add_argument("--trace", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--warm-gpu-reference",
        action="store_true",
        help="Repeat the warmed prompt on GPU to calibrate its small Prefill shape before eviction.",
    )
    args = p.parse_args()
    if args.output.exists() or args.repeats < 1:
        p.error("new output and positive repeats required")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rows = FrozenPrefixDataset(args.trace, 5).load(tok)
    a = rows[0].prompt
    pressure = max(rows, key=lambda row: row.prompt_len).prompt
    assert pressure != a

    def post(path, payload):
        response = requests.post(args.base_url + path, json=payload, timeout=180)
        response.raise_for_status()
        return (
            response.json()
            if "application/json" in response.headers.get("content-type", "")
            else response.text
        )

    info = requests.get(args.base_url + "/server_info", timeout=30).json()
    assert info["max_total_tokens"] == 32768 and info["enable_hierarchical_cache"]
    report = dict(
        server=info,
        cases=[],
        scope="controlled attribution, not LooGLE performance curve",
        warm_gpu_reference=args.warm_gpu_reference,
    )

    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    def generate(ids, rid):
        return post(
            "/generate",
            dict(
                input_ids=ids,
                rid=rid,
                sampling_params=dict(temperature=0, max_new_tokens=8, ignore_eos=True),
            ),
        )

    def stream(ids, rid, length):
        response = requests.post(
            args.base_url + "/generate",
            json=dict(
                input_ids=ids,
                rid=rid,
                sampling_params=dict(
                    temperature=0, max_new_tokens=length, ignore_eos=True
                ),
                stream=True,
            ),
            stream=True,
            timeout=180,
        )
        response.raise_for_status()
        return response, response.iter_lines()

    def next_data(lines):
        for line in lines:
            if line.startswith(b"data: ") and line != b"data: [DONE]":
                return json.loads(line[6:])
        raise RuntimeError("stream ended without data")

    for repetition in range(args.repeats):
        for concurrent in (False, True):
            prefix = f"case-{repetition}-" + ("decode" if concurrent else "solo")
            post("/flush_cache", {})
            generate(a, prefix + "-warm")
            if args.warm_gpu_reference:
                reference = generate(a, prefix + "-gpu-reference")
                assert (
                    reference["meta_info"]
                    .get("cached_tokens_details", {})
                    .get("host", 0)
                    == 0
                )
            generate(pressure, prefix + "-pressure")
            decode = None
            decode_result = None
            if concurrent:
                decode, lines = stream(
                    tok.encode("Count sequentially from one and keep counting:"),
                    prefix + "-decode",
                    96,
                )
                decode_result = next_data(lines)
            started = time.perf_counter()
            host_ns = time.monotonic_ns()
            response, restore_lines = stream(a, prefix + "-restore", 8)
            result = next_data(restore_lines)
            ttft = time.perf_counter() - started
            for line in restore_lines:
                if line.startswith(b"data: ") and line != b"data: [DONE]":
                    result = json.loads(line[6:])
            response.close()
            latency = time.perf_counter() - started
            if decode is not None:
                for line in lines:
                    if line.startswith(b"data: ") and line != b"data: [DONE]":
                        decode_result = json.loads(line[6:])
                decode.close()
            report["cases"].append(
                dict(
                    id=prefix,
                    concurrent_decode=concurrent,
                    restore_start_host_ns=host_ns,
                    ttft_s=ttft,
                    latency_s=latency,
                    result=result,
                    decode_result=decode_result,
                )
            )
            save()
            details = result["meta_info"].get("cached_tokens_details") or {}
            assert details.get("host", 0) > len(a) // 2, details
            assert result["meta_info"]["completion_tokens"] == 8
            if concurrent:
                assert decode_result["meta_info"]["completion_tokens"] == 96
            print(prefix, "host", details["host"], "ttft", round(ttft, 4), flush=True)
            post("/flush_cache", {})
    generate(tok.encode("What is 2+2?"), "final-followup")
    post("/flush_cache", {})
    report["passed"] = True
    save()


if __name__ == "__main__":
    main()
