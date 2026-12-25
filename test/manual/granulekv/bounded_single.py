"""Opt-in TP1 functional gate. Same checked 256K corpus, only the first 32K are queried."""

import numpy as np

from bounded_trial import install_lengths, limits

GPU, HOST = limits(1, 0.5, 57344)


def install():
    from sglang.srt.mem_cache.storage.granulekv.semantic_policy import PagePlan
    from sglang.srt.mem_cache.storage.granulekv.sparse_session import SparseSession

    install_lengths()
    original = SparseSession.restore_prefix

    def restored(self, record, history_tokens):
        original(self, record, history_tokens)
        n = history_tokens // 16
        if n != 2047 or record.tokens != 262144:
            raise ValueError("unexpected TP1 history")
        pool = self.resources.manager.history
        route = self.resources.manager.admission.bounded_mode
        # This checks placement and replacement, without importing a TP2 predictor.
        pool.configure(route)
        rank = np.broadcast_to(np.arange(n - 1, -1, -1, dtype=np.int32), (28, n))
        self.prefetch.partial = PagePlan(0 if route == "direct" else 0.5, rank)

    SparseSession.restore_prefix = restored


def setup(sparse):
    from bounded_prefix import verify

    if (
        sparse.pool.size != GPU
        or sparse.host.size != int(0.5 * 2**30) // (16 * 57344) * 16
    ):
        raise ValueError("TP1 budget mismatch")
    sparse.resources.admission.bounded_tail = 96
    sparse.shared_gpu_pages = GPU // 16
    sparse.prefix_catalog.verify = lambda: verify(sparse.prefix_catalog)


def run(engine, control, ids, result):
    from mix_performance import measure

    if len(ids) != 262144 or result["import"]["verified_pages"] != 16384:
        raise ValueError("TP1 verification incomplete")
    result.update(tokens=32768, performance_eligible=False)
    reference = None
    for mode in ("direct", "lru", "joint"):
        before = control("cold")
        control("mode-" + mode, True)
        sample = measure(engine, control, ids[:32768], 1, 4)
        after = sample.pop("report")
        cache = control("audit", True)
        output = sample["outputs"][0]["output_ids"]
        if reference is None:
            reference = output
        io = {k: v - before["io"].get(k, 0) for k, v in after["io"].items()}
        if (
            reference != output
            or before["host_size"] != before["host_free"]
            or before["gpu_size"] != before["gpu_free"]
            or after["sparse_reserved_gpu_tokens"] != GPU
            or after["stats"]["released"] - before["stats"].get("released", 0) != 1
            or io["cpu_read_bytes"] != cache.get("cpu_prefetched", 0) * 32768
            or not io["gpu_read_bytes"]
            or (
                mode != "direct"
                and (
                    not cache.get("clipped")
                    or cache["host_ready"] != cache["historical_limit"]
                )
            )
        ):
            raise RuntimeError("bounded TP1 regression")
        result["cases"].append(
            {"mode": mode, "output": output, "cache": cache, "io": io}
        )
    result["status"] = "PASS"
