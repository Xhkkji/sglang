"""Experiment-only wiring for physical KV pools. Native model configuration stays intact."""

from equal_routes import RESIDUAL
import json
import os
from pathlib import Path


def limits(gpu, host, token_bytes=98304):
    def pages(gib):
        return int(gib * 2**30) // (16 * token_bytes)

    return pages(gpu) * 16, (pages(host) * 16 * token_bytes - 1) / 1e9


def budgets():
    return limits(
        float(os.environ["GKV_LIMIT_GPU"]), float(os.environ["GKV_LIMIT_CPU"])
    )


def enabled():
    return bool(os.getenv("GKV_LIMIT_GPU"))


def policy(name):
    return {"ssd": "direct", "LRU": "demand", "J": "joint", "R": "retain"}.get(
        name, "lru"
    )


def schedule(sample, results):
    rows = json.loads(os.environ["GKV_LIMIT_SAMPLES"])
    for name, batch, n, mode in rows:
        if (
            name not in ("full", "ssd", "D1", "D2", "D3", "D4", *RESIDUAL, "J", "R", "LRU")
            or batch not in (1, 2)
            or n not in (4, 16, 32, 64, 256, 512)
            or mode not in ("32", "auto")
        ):
            raise ValueError("unreviewed bounded case")
        sample(name, batch, n, check=n == 4, mode=mode)
    results["limits"] = budgets()


def control(sparse, root, action):
    import bounded_prefix
    from semantic_index import load

    c = sparse.prefix_catalog
    if action == "snapshot-import":
        ids = load(root / "ids.json")
        bounded_prefix.restore(sparse, Path(os.environ["GKV_SNAPSHOT"]), ids)
        return "status"
    if action == "snapshot-publish":
        bounded_prefix.publish(c, load(root / "ids.json"))
        return "status"
    if action == "cold":
        # Model and all constraints are unchanged. Only this confirmed SSD
        # restore experiment may admit prompts beyond the memory pool length.
        a = sparse.resources.admission
        if os.getenv("GKV_SNAPSHOT") and any(
            r[0] == "full" for r in json.loads(os.environ["GKV_LIMIT_SAMPLES"])
        ):
            if budgets() != limits(6, 16) or any(
                r[0] != "full" for r in json.loads(os.environ["GKV_LIMIT_SAMPLES"])
            ):
                raise ValueError("full reference needs an isolated 6/16 pool")
        else:
            a.bounded_tail = 2 * ((1024 + 512 + 15) // 16)
        a1 = budgets()
        if (
            sparse.pool.size != a1[0]
            or sparse.host.size != (int(a1[1] * 1e9 / 98304) // 16 + 1) * 16
        ):
            raise RuntimeError(
                f"physical budget mismatch {sparse.pool.size} {sparse.host.size} vs {a1}"
            )
        sparse.shared_gpu_pages = sparse.pool.size // 16
        if os.getenv("GKV_SNAPSHOT"):
            c.verify = lambda: bounded_prefix.verify(c)
    return action


def install_lengths():
    """Restore-only test worker. Do not raise native Prefill or KV allocation limits."""
    from sglang.srt.managers.tp_worker import TpModelWorker

    original = TpModelWorker.get_worker_info

    def info(self):
        data = list(original(self))
        logical = min(
            self.model_config.context_len - 1,
            self.model_runner.req_to_token_pool.max_context_len - 1,
        )
        if logical < 131072 + 512:
            raise RuntimeError("request metadata too small for 128K restore")
        data[4:6] = [logical, logical - 5]
        return tuple(data)

    TpModelWorker.get_worker_info = info


def preflight(hf, leases, output):
    from granulekv.multigpu.g202 import write_range
    from sglang.srt.mem_cache.storage.granulekv.multigpu.dca import first_chunk_limit
    from sglang.srt.mem_cache.storage.granulekv.sparse_policy import SparseConfig

    gpu, host = budgets()
    tok = (
        hf.num_hidden_layers
        * 2
        * (hf.num_key_value_heads // 2)
        * (hf.hidden_size // hf.num_attention_heads)
        * 2
    )
    required = (8191 + 2 * (1 + (output + 15) // 16)) * 16 * tok
    limit = first_chunk_limit(hf.dual_chunk_attention_config)
    if (
        tok != 98304
        or output != 512
        or 131072 + output > limit
        or any(required > write_range(lease)[1] for lease in leases)
        or gpu // 16
        < 2 * SparseConfig().working_set_bound(hf.num_attention_heads, 1024)
        or host * 1e9 < 193 * 16 * tok
    ):
        raise ValueError("restore budget insufficient")
    return [
        {
            "kv_bytes_per_token_per_rank": tok,
            "required_bytes": required,
            "first_chunk_limit": limit,
            "restore_gpu_tokens": gpu,
            "host_bytes": int(host * 1e9),
        }
        for _ in leases
    ]


def check_metrics(obs, io):
    m = obs["cache"]
    if (
        m.get("private", 0)
        or m["host_ready"] > m["historical_limit"]
        or m.get("backup_submitted", 0) != m.get("retained", 0)
        or m.get("cpu_prefetched", 0) * m["layer_bytes"] != io["cpu_read_bytes"]
    ):
        raise RuntimeError("history byte or lifetime mismatch")
    for key in ("pages", "batches"):
        actual = sum(
            obs["stats"].get(f"{p}_{key}", 0) for p in ("extend", "decode", "discarded")
        )
        if actual != sum(n for k, n in m.items() if k.endswith("_ssd_" + key)):
            raise RuntimeError("demand attribution disagrees with client")
