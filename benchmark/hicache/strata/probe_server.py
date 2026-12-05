"""Diagnostic raw-logit/real H2D overlap probe, not a performance server.

Set STRATA_PROBE_OUTPUT to a new JSONL path and pass ordinary launch_server args.
Run TP1 with overlap and CUDA graphs disabled. Each model forward copies its
next-token top16 logits to CPU. The larger set lets validation compare fixed
reference top8 token IDs when a tie changes the top8 boundary. Decode forwards
launched during a real H2D record CUDA intervals; synchronizing them perturbs
serving time, so use run_experiment.py (unpatched) for performance instead.
No artificial transfer delay, private eviction or alternative KV IO is used.
"""

import json, os, runpy
import torch
from sglang.srt.mem_cache.l2_transfer import L2TransferEngine

LAST_LOAD = None
original_load = L2TransferEngine.submit_host_to_device


def load(self, transfers, **kwargs):
    global LAST_LOAD
    result = original_load(self, transfers, **kwargs)
    LAST_LOAD = result
    return result


L2TransferEngine.submit_host_to_device = load
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.model_executor.model_runner import ModelRunner

RUN = []
old_run = Scheduler.run_batch
old_forward = ModelRunner.forward


def run(self, batch, *args, **kwargs):
    global RUN
    RUN = [r.rid for r in batch.reqs]
    return old_run(self, batch, *args, **kwargs)


def forward(self, batch, *args, **kwargs):
    active = (
        LAST_LOAD
        if batch.forward_mode.is_decode()
        and LAST_LOAD is not None
        and not LAST_LOAD.finish_event.query()
        else None
    )
    if active is not None:
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
    out = old_forward(self, batch, *args, **kwargs)
    if active is not None:
        end.record()
        end.synchronize()
        active.finish_event.synchronize()
        load_ms = active.start_event.elapsed_time(active.finish_event)
        ds = active.start_event.elapsed_time(begin)
        de = active.start_event.elapsed_time(end)
        print(
            "BUBBLE_CUDA_OVERLAP "
            + json.dumps(
                dict(
                    requests=RUN,
                    load_ms=load_ms,
                    decode_start_ms=ds,
                    decode_end_ms=de,
                    overlap_ms=max(0.0, min(load_ms, de) - max(0.0, ds)),
                )
            ),
            flush=True,
        )
    logits = getattr(out.logits_output, "next_token_logits", None)
    if logits is not None:
        scores, ids = logits[: batch.batch_size].float().topk(16, dim=-1)
        positions = batch.seq_lens[: batch.batch_size].cpu().tolist()
        with open(os.environ["STRATA_PROBE_OUTPUT"], "a") as f:
            for rid, pos, values, tokens in zip(
                RUN, positions, scores.cpu().tolist(), ids.cpu().tolist()
            ):
                f.write(
                    json.dumps(dict(rid=rid, position=pos, values=values, ids=tokens))
                    + "\n"
                )
    return out


Scheduler.run_batch = run
ModelRunner.forward = forward
if __name__ == "__main__":
    runpy.run_module("sglang.launch_server", run_name="__main__")
