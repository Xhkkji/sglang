"""Bounded CUDA-event diagnostic, deliberately separate from performance runs."""
import json
import os
from pathlib import Path


def install():
    import torch
    from sglang.srt.mem_cache.storage.granulekv.sparse_engine import SparseEngineCoordinator
    from sglang.srt.mem_cache.storage.granulekv.sparse_execution import SynchronousSparseExecutor
    from sglang.srt.models.qwen2 import Qwen2DecoderLayer

    records = []
    active = False

    def event(stream=None):
        value = torch.cuda.Event(enable_timing=True)
        value.record(stream)
        return value

    backup = SynchronousSparseExecutor.enqueue_backup
    def traced_backup(self, prepared, after_event):
        nonlocal active
        active = True
        if len(records) >= 4000:
            return backup(self, prepared, after_event)
        stream = self.transport.device_to_host_stream
        stream.wait_event(after_event)
        start = event(stream)
        result = backup(self, prepared, after_event)
        records.append(('tail_d2h', prepared.layer, start, event(stream)))
        return result
    SynchronousSparseExecutor.enqueue_backup = traced_backup

    forward = Qwen2DecoderLayer.forward
    def traced_forward(self, *args, **kwargs):
        if not active or len(records) >= 4000:
            return forward(self, *args, **kwargs)
        start = event()
        result = forward(self, *args, **kwargs)
        records.append(('layer', self.self_attn.attn.layer_id, start, event()))
        return result
    Qwen2DecoderLayer.forward = traced_forward

    close = SparseEngineCoordinator.close
    def traced_close(self):
        close(self)
        if not records:
            return
        for _, _, _, end in records:
            end.synchronize()
        origin = records[0][2]
        rows = [dict(kind=kind, layer=layer, start_ms=origin.elapsed_time(start),
                     end_ms=origin.elapsed_time(end)) for kind, layer, start, end in records]
        copies = [r for r in rows if r['kind'] == 'tail_d2h']
        layers = [r for r in rows if r['kind'] == 'layer']
        intersections = [max(0, min(c['end_ms'], l['end_ms'])-max(c['start_ms'], l['start_ms']))
                         for c in copies for l in layers if c['layer'] != l['layer']]
        Path(os.environ['GRANULEKV_MIX_TIMELINE']).write_text(json.dumps(dict(
            diagnostic=True, performance_eligible=False, records=rows,
            tail_d2h_ms=sum(c['end_ms']-c['start_ms'] for c in copies),
            different_layer_interval_overlap_ms=sum(intersections),
            limitation='layer interval includes CPU launch gaps/waits; not proof of simultaneous GPU kernels'),
            indent=2)+'\n')
    SparseEngineCoordinator.close = traced_close
