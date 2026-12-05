"""Diagnostic native server for isolated full-model and L2 load CUDA timing.

Pass ordinary sglang.launch_server arguments. This deliberately synchronizes
before and after forward and after H2D; it is NOT a serving performance recipe.
Use only on an idle GPU and with --disable-overlap-schedule. Output rows prefixed
STRATA_CALIBRATION contain actual model work and complete multi-layer transfers.
Installation occurs on module import so multiprocessing spawn inherits it.
"""

import json
import runpy
import torch
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.mem_cache.l2_transfer import L2TransferEngine

original_forward = ModelRunner.forward
original_load = L2TransferEngine.submit_host_to_device


def forward(self, forward_batch, *args, **kwargs):
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    result = original_forward(self, forward_batch, *args, **kwargs)
    end.record()
    end.synchronize()
    print(
        "STRATA_CALIBRATION "
        + json.dumps(
            dict(
                kind="model",
                mode=str(forward_batch.forward_mode),
                tokens=forward_batch.extend_num_tokens,
                batch=forward_batch.batch_size,
                seq_lens=forward_batch.seq_lens_cpu.tolist()
                if forward_batch.seq_lens_cpu is not None
                else None,
                ms=start.elapsed_time(end),
            )
        ),
        flush=True,
    )
    return result


def load(self, transfers, **kwargs):
    result = original_load(self, transfers, **kwargs)
    result.finish_event.synchronize()
    print(
        "STRATA_CALIBRATION "
        + json.dumps(
            dict(
                kind="load",
                tokens=sum(len(t.host_indices) for t in transfers),
                ms=result.start_event.elapsed_time(result.finish_event),
            )
        ),
        flush=True,
    )
    return result


ModelRunner.forward = forward
L2TransferEngine.submit_host_to_device = load
if __name__ == "__main__":
    runpy.run_module("sglang.launch_server", run_name="__main__")
