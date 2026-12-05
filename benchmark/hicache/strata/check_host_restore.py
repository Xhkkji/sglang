"""Check real LooGLE host restore after natural GPU KV eviction.

Run against a dedicated, idle benchmark server with cache reporting enabled.
This flushes that server's caches. It uses no private eviction endpoint and
never substitutes a simulated transfer. Raw responses are saved before checks.
"""

import argparse
import json
import time
from pathlib import Path

import requests
import torch
from transformers import AutoTokenizer

from sglang.benchmark.datasets.frozen_prefix import FrozenPrefixDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-token-budget", type=int, required=True)
    parser.add_argument(
        "--reference",
        type=Path,
        help="Compare with a saved direct-IO run at the same page size",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be new")
    trace = json.loads(args.trace.read_text())
    bundle = json.loads((args.trace.parent / trace["bundle"]).read_text())
    lookup = {r["id"]: r for r in bundle["requests"]}
    chosen, documents, pressure = [], set(), 0
    for entry in trace["requests"]:
        row = lookup[entry["id"]]
        if row["document"] in documents:
            continue
        documents.add(row["document"])
        chosen.append(entry)
        if len(chosen) > 1:
            pressure += row["input_tokens"]
        if pressure > 2 * args.gpu_token_budget:
            break
    if pressure <= 2 * args.gpu_token_budget:
        raise ValueError("not enough distinct documents for natural GPU eviction")
    # Keep the original trace/hash validation, filtering its replay rows after
    # token verification. A small prefix avoids tokenizing the full dataset.
    last = trace["requests"].index(chosen[-1]) + 1
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rows = FrozenPrefixDataset(str(args.trace), last).load(tok)
    by_id = dict(zip([r["id"] for r in trace["requests"][:last]], rows))
    server = requests.get(args.base_url + "/server_info", timeout=30)
    server.raise_for_status()
    report = dict(server=server.json(), pressure_tokens=pressure, responses=[])

    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    response = requests.post(args.base_url + "/flush_cache", timeout=30)
    response.raise_for_status()

    def generate(entry, label):
        ids = by_id[entry["id"]].prompt
        start = time.perf_counter()
        response = requests.post(
            args.base_url + "/generate",
            json=dict(
                input_ids=ids,
                sampling_params=dict(temperature=0, max_new_tokens=8, ignore_eos=True),
                return_logprob=True,
                logprob_start_len=len(ids) - 1,
                return_text_in_logprobs=False,
            ),
            timeout=600,
        )
        response.raise_for_status()
        result = response.json()
        report["responses"].append(
            dict(
                label=label,
                query=entry["id"],
                seconds=time.perf_counter() - start,
                input_tokens=len(ids),
                result=result,
            )
        )
        save()
        print(label, result["meta_info"].get("cached_tokens_details"), flush=True)
        return result

    original = generate(chosen[0], "cold")
    device_hit = generate(chosen[0], "device-hit")
    for entry in chosen[1:]:
        generate(entry, "eviction-pressure")
    restored = generate(chosen[0], "host-restore")
    details = restored["meta_info"].get("cached_tokens_details") or {}
    assert details.get("host", 0) > len(by_id[chosen[0]["id"]].prompt) // 2, details
    assert details.get("storage", 0) == 0, details
    cold = original["meta_info"]["output_token_logprobs"]
    device = device_hit["meta_info"]["output_token_logprobs"]
    hit = restored["meta_info"]["output_token_logprobs"]
    report["diagnostic"] = dict(
        cold_to_device_max_abs=max(abs(a[0] - b[0]) for a, b in zip(cold, device)),
        device_to_host_max_abs=max(abs(a[0] - b[0]) for a, b in zip(device, hit)),
    )
    save()
    print(json.dumps(report["diagnostic"]), flush=True)
    assert len(cold) == len(hit) == 8
    assert [r[1] for r in cold] == [r[1] for r in hit], "generated token IDs differ"
    cold_values = torch.tensor([r[0] for r in cold])
    hit_values = torch.tensor([r[0] for r in hit])
    report["diagnostic"]["cold_close_1e_3"] = bool(
        torch.allclose(cold_values, hit_values, rtol=1e-3, atol=1e-3)
    )
    save()
    if args.reference:
        reference = json.loads(args.reference.read_text())
        a, b = report["server"], reference["server"]
        for key in (
            "model_path",
            "dtype",
            "page_size",
            "attention_backend",
            "chunked_prefill_size",
            "max_total_tokens",
            "context_length",
            "disable_overlap_schedule",
            "hicache_write_policy",
        ):
            assert a[key] == b[key], (key, a[key], b[key])
        assert b["hicache_io_backend"] == "direct"
        assert len(report["responses"]) == len(reference["responses"])
        for actual, expected in zip(report["responses"], reference["responses"]):
            assert (actual["label"], actual["query"], actual["input_tokens"]) == (
                expected["label"],
                expected["query"],
                expected["input_tokens"],
            )
            am, bm = actual["result"]["meta_info"], expected["result"]["meta_info"]
            assert am["cached_tokens_details"] == bm["cached_tokens_details"]
            assert am["output_token_logprobs"] == bm["output_token_logprobs"], (
                "same-page direct/kernel output token or logprob differs",
                actual["label"],
            )
        report["validation"] = dict(
            scope="same-page direct IO parity",
            host_tokens=details["host"],
            exact_logprobs=True,
        )
    else:
        torch.testing.assert_close(cold_values, hit_values, rtol=1e-3, atol=1e-3)
        report["validation"] = dict(
            scope="cold versus host restore",
            host_tokens=details["host"],
            token_ids_equal=True,
            logprob_rtol=1e-3,
            logprob_atol=1e-3,
        )
    save()
    print(json.dumps(report["validation"]), flush=True)


if __name__ == "__main__":
    main()
