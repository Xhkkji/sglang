"""Diagnostic greedy margins; does not change logits, sampling or policy."""
import json
import os
from pathlib import Path


def install():
    from sglang.srt.layers.sampler import Sampler
    original = Sampler.forward

    def traced(self, logits_output, *args, **kwargs):
        logits = logits_output.next_token_logits
        values, indices = logits.topk(5, dim=-1)
        record = dict(top_ids=indices.cpu().tolist(), top_logits=values.float().cpu().tolist())
        with Path(os.environ['GRANULEKV_MIX_NUMERIC']).open('a') as handle:
            handle.write(json.dumps(record)+'\n')
        return original(self, logits_output, *args, **kwargs)
    Sampler.forward = traced
