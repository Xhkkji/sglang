"""Read-only TP2 native Prefill for a corpus that has no historical Q sidecar."""

import json
import os
from pathlib import Path


def install():
    import torch
    from sglang.srt.layers.attention.dual_chunk_flashattention_backend import (
        DualChunkFlashAttentionBackend as Backend,
    )

    forward = Backend.forward_extend
    root = Path(os.environ["GKV_NATIVE_QUERIES"])
    sizes = json.loads((root / "lengths.json").read_text())
    stash = {}
    long = max(sizes.values()) == 131072
    buffers = {}

    def observe(self, q, k, v, layer, forward_batch, *args, **kwargs):
        fb = forward_batch
        if fb.rids and fb.rids[0] in sizes:
            (name,) = fb.rids
            target = sizes[name] - 32
            (first,) = fb.extend_prefix_lens_cpu
            if long:
                if not buffers:
                    buffers["means"] = torch.empty(
                        (48, 8192, 4, 128), dtype=torch.float16
                    )
                    buffers["env"] = torch.empty(
                        (48, 8192, 2, 4, 128), dtype=torch.bfloat16
                    )
                x = k.reshape(-1, 16, 4, 128)
                sl = slice(first // 16, first // 16 + len(x))
                buffers["means"][layer.layer_id, sl].copy_(x.float().mean(1))
                buffers["env"][layer.layer_id, sl].copy_(
                    torch.stack((x.amin(1), x.amax(1)), dim=1)
                )
            if first <= target and target + 16 <= first + q.shape[0]:
                data = stash.setdefault(name, {})
                data[layer.layer_id] = (
                    q[target - first : target - first + 16, : 20 * 128]
                    .reshape(16, 20, 128)
                    .clone()
                )
                if len(data) == 48:
                    torch.save(
                        torch.stack([data[i] for i in range(48)]).cpu(),
                        root / f"{name}-{torch.distributed.get_rank()}.pt",
                    )
                    if long:
                        import numpy as np

                        rank = torch.distributed.get_rank()
                        np.save(root / f"mean-0-{rank}.npy", buffers["means"].numpy())
                        torch.save(buffers["env"], root / f"env-{rank}.pt")
                    stash.pop(name)
        return forward(self, q, k, v, layer, fb, *args, **kwargs)

    Backend.forward_extend = observe


if __name__ == "__mp_main__" and os.getenv("GKV_NATIVE_QUERIES"):
    install()


def main():
    import subprocess
    import sys

    from loogle_data import MODEL

    data, root = map(Path, sys.argv[1:])
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    assert len(set(devices)) == 2
    for uuid in devices:
        assert uuid.startswith("GPU-")
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                uuid,
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        used, util = map(int, out.split(","))
        if used > 100 or util:
            raise RuntimeError("busy GPU")
    long = data.is_file()
    if long:
        from loogle_data import token_digest
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
        source = max(
            (json.loads(x)["input_ids"] for x in data.read_text().splitlines()), key=len
        )
        ids = tok.encode(
            tok.decode(source, skip_special_tokens=True), add_special_tokens=False
        )[:131072]
        assert len(ids) == 131072
        rows = [{"ids": ids}]
    else:
        rows = json.loads((data / "prefixes.json").read_text())
    root.mkdir(parents=True, exist_ok=False)
    if long:
        from sglang.srt.mem_cache.storage.granulekv.persistent_prefix import (
            weight_identity,
        )

        (root / "weights.json").write_text(json.dumps(weight_identity(MODEL)))
        (root / "input.sha256").write_text(token_digest(ids))
    sizes = {f"doc{i}": len(row["ids"]) for i, row in enumerate(rows)}
    (root / "lengths.json").write_text(json.dumps(sizes))
    os.environ["GKV_NATIVE_QUERIES"] = str(root)
    import sglang as sgl

    engine = sgl.Engine(
        model_path=MODEL,
        dtype="bfloat16",
        tp_size=2,
        context_length=133120 if long else 34816,
        max_total_tokens=133120 if long else 65536,
        max_running_requests=1,
        page_size=16,
        mem_fraction_static=0.8,
        random_seed=42,
        attention_backend="dual_chunk_flash_attn",
        port=32387,
        disable_cuda_graph=True,
        disable_overlap_schedule=False,
        enable_mixed_chunk=False,
        chunked_prefill_size=1024,
        skip_server_warmup=True,
    )
    try:
        for i, row in enumerate(rows):
            engine.generate(
                input_ids=row["ids"],
                rid=f"doc{i}",
                sampling_params={
                    "max_new_tokens": 1,
                    "temperature": 0,
                    "ignore_eos": True,
                },
            )
            assert all((root / f"doc{i}-{r}.pt").is_file() for r in range(2))
            print("native", i, flush=True)
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
