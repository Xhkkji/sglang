"""Replay an explicitly prepared prefix workload without resampling or truncation."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

from sglang.benchmark.datasets.common import BaseDataset, DatasetRow


@dataclass
class FrozenPrefixDataset(BaseDataset):
    path: str
    num_requests: int

    @classmethod
    def from_args(cls, args):
        if args.backend != "sglang" or not args.use_trace_timestamps:
            raise ValueError(
                "frozen-prefix requires --backend sglang --use-trace-timestamps"
            )
        if args.sharegpt_output_len is not None or args.apply_chat_template:
            raise ValueError(
                "frozen-prefix fixes output lengths and chat template during preparation"
            )
        return cls(args.dataset_path, args.num_prompts)

    def load(self, tokenizer, model_id=None):
        manifest_path = Path(self.path)
        spec = json.loads(manifest_path.read_text())
        bundle_path = manifest_path.parent / spec["bundle"]
        raw = bundle_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != spec["bundle_sha256"]:
            raise ValueError("prepared bundle hash differs")
        bundle = json.loads(raw)
        if bundle["schema"] != "strata-loogle-v1":
            raise ValueError("unsupported frozen prefix schema")
        template_hash = hashlib.sha256(
            (tokenizer.chat_template or "").encode()
        ).hexdigest()
        if template_hash != bundle["tokenizer"]["chat_template_sha256"]:
            raise ValueError("tokenizer chat template differs")
        records = {r["id"]: r for r in bundle["requests"]}
        if len(records) != len(bundle["requests"]):
            raise ValueError("duplicate prepared query")
        result, seen, previous = [], set(), -1.0
        trace = spec["requests"]
        if self.num_requests > 0:
            trace = trace[: self.num_requests]
        for entry in trace:
            identity = entry["id"]
            timestamp = entry["timestamp_ms"]
            if identity in seen or not math.isfinite(timestamp) or timestamp < previous:
                raise ValueError("invalid trace order or duplicate query")
            if timestamp < 0:
                raise ValueError("negative trace timestamp")
            seen.add(identity)
            previous = timestamp
            r = records[identity]
            body = bundle["documents"][r["document"]]
            if hashlib.sha256(body.encode()).hexdigest() != r["document"]:
                raise ValueError("document hash differs")
            prompt = bundle["template"].format(context=body, question=r["question"])
            ids = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=True,
                add_generation_prompt=True,
                return_dict=False,
            )
            hashed = hashlib.sha256(
                json.dumps(ids, separators=(",", ":")).encode()
            ).hexdigest()
            if hashed != r["token_sha256"] or len(ids) != r["input_tokens"]:
                raise ValueError("tokenizer or prepared prompt differs")
            if not 1 <= r["output_tokens"] <= bundle["output_limit"]:
                raise ValueError("invalid output length")
            if len(ids) + bundle["output_limit"] > bundle["context_length"]:
                raise ValueError("prepared prompt exceeds context budget")
            result.append(
                DatasetRow(
                    prompt=ids,
                    prompt_len=len(ids),
                    output_len=r["output_tokens"],
                    timestamp=timestamp,
                    extra_request_body={"rid": identity},
                )
            )
        if not result:
            raise ValueError("empty frozen trace")
        return result
