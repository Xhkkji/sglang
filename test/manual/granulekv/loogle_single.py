"""Single A40, FP16 LooGLE build/import through the normal bounded Mix harness."""

import json
import os
from pathlib import Path
import time

from loogle_data import documents
from sglang.srt.mem_cache.storage.granulekv.loogle_corpus import load, require
from sglang.srt.mem_cache.storage.granulekv.loogle_tp1 import MODEL, activate, pool


def prepare(data):
    from loogle_data import prepare as tokenize

    tokenize(
        Path(os.environ.get("GKV_LOOGLE_SOURCE", Path(__file__).resolve().parents[4] / "datasets/loogle-strata-4b50b4cb")), data, model=MODEL
    )


def preflight(data, task):
    from sglang.srt.mem_cache.storage.granulekv.persistent_prefix import registry
    from sglang.srt.mem_cache.storage.granulekv.ownership import claim_device
    from transformers import AutoTokenizer
    from sglang.benchmark.datasets.frozen_prefix import FrozenPrefixDataset

    bank = pool()
    rows = load(data / "prefixes.json")
    bank.validate_prefixes(rows)
    require([r["document"] for r in rows] == list(documents()), "document order")
    require(sum(len(r["ids"]) for r in rows) == 260080, "TP1 prefix sizes")
    bundle = load(data / "bundle.json")
    require(
        bundle["tokenizer"]["model"] == MODEL and len(bundle["requests"]) == 298,
        "unexpected workload",
    )
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    questions = {r["id"]: r for r in load(data / "bundle.json")["requests"]}
    for group in "ABC":
        allowed = {r["document"]: r["ids"] for r in rows if r["group"] == group}
        for size in (8, 16, 32):
            path = data / f"{group}-{size}.json"
            frozen = FrozenPrefixDataset(str(path), size).load(tok)
            require(len(frozen) == size, "truncated group")
            for item, entry in zip(frozen, load(path)["requests"], strict=True):
                doc = questions[entry["id"]]["document"]
                prefix = allowed[doc]
                require(
                    list(item.prompt[: len(prefix)]) == prefix
                    and 1 <= len(item.prompt) - len(prefix) <= 1024,
                    "wrong document or suffix",
                )
    with claim_device():
        require((registry() or {}).get("state") == "READY", "missing 256K protection")
        if task != "loogle-probe":
            bank.preflight(data, task == "loogle-build")


def install():
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.storage.granulekv.sparse_engine import (
        SparseEngineCoordinator,
    )

    task = os.environ["GKV_TP1_TASK"]
    root = Path(os.environ["GKV_TP1_RUN"])
    original = Scheduler.granulekv_experiment
    bank = pool()
    probe = None
    deliveries = []
    if task == "loogle-serve":
        from loogle_observe import install as observe
        from pipeline_gc import install as gc_probe

        observe(SparseEngineCoordinator, root)
        probe = gc_probe(Scheduler)
        if os.environ["GKV_TP1_DELIVERY"] == "1":
            from pipeline_observe import install_delivery

            install_delivery(Scheduler, single_events=deliveries)
        if os.environ["GKV_TP1_TRAFFIC"] == "terminal":
            import tp1_terminal

            tp1_terminal.install()

    def control(self, action, report_path=None):
        sparse = self.tree_cache.granulekv_sparse
        catalog = sparse.prefix_catalog
        extra = {}
        if action.startswith("corpus-"):
            # Always honor the native idle boundary and drain before changing leases.
            original(self, "status")
            if action == "corpus-import" and task != "loogle-build":
                bank.restore(catalog, 0)
                catalog.active_records = set()
            elif action == "corpus-export" and task == "loogle-build":
                require(
                    sparse.experiment_phase == "cold", "export requires idle cold state"
                )
                extra["manifest"] = bank.export(
                    catalog, 0, os.environ["GKV_TP1_BANK_BUILD"]
                )
            elif action.startswith("corpus-group-") and task != "loogle-build":
                original(self, "cold")
                activate(catalog, action.removeprefix("corpus-group-"))
            else:
                raise ValueError("invalid corpus operation")
            action = "status"
        result = original(self, action, report_path)
        if report_path:
            path = Path(report_path)
            row = load(path)
            if probe is not None:
                probe.report(str(path) + ".rank-0.json")
                row["deliveries"] = deliveries.copy()
                deliveries.clear()
            row.update(extra, read_limit=sparse.runtime.connector.read_limit)
            path.write_text(json.dumps(dict(tp_size=1, ranks=[row]), indent=2))
        return result

    Scheduler.granulekv_experiment = control


def run(root):
    import sglang as sgl

    task = os.environ["GKV_TP1_TASK"]
    building = task in ("loogle-build", "loogle-probe")
    data = Path(os.environ["GKV_TP1_DATA"])
    engine = sgl.Engine(
        model_path=MODEL,
        dtype="float16",
        tp_size=1,
        context_length=32768,
        max_total_tokens=None if building else 40048,
        max_running_requests=2,
        page_size=16,
        mem_fraction_static=0.9 if building else 0.8,
        random_seed=42,
        attention_backend="flashinfer",
        cache_io_backend="granulekv",
        disable_cuda_graph=True,
        disable_overlap_schedule=False,
        enable_mixed_chunk=False,
        chunked_prefill_size=1024,
        enable_hierarchical_cache=True,
        # During native Prefill HiCache may retain previous documents in
        # addition to one full staging allocation. Serving keeps the 8 GiB cap.
        hicache_size=((16 if building else 8) * 1024**3) / 1e9,
        hicache_mem_layout="layer_first",
        hicache_io_backend="kernel",
        hicache_host_memory_mode="cache",
        hicache_write_policy="write_through",
        incremental_streaming_output=False,
        stream_interval=1,
        skip_server_warmup=True,
        host="127.0.0.1",
        port=31872,
    )

    def control(action, label=None):
        path = root / ((label or action) + ".json")
        deadline = time.monotonic() + 180
        while True:
            try:
                engine.collective_rpc(
                    "granulekv_experiment", action=action, report_path=str(path)
                )
                return load(path)
            except AssertionError as exc:
                if "idle engine" not in str(exc) or time.monotonic() > deadline:
                    raise
                time.sleep(0.05)

    try:
        rows = load(data / "prefixes.json")
        if task == "loogle-probe":
            rows = sorted(rows, key=lambda row: len(row["ids"]))[-2:]
        n = sum(len(r["ids"]) // 16 for r in rows)
        if building:
            require(engine.flush_cache(), "prefill requires a clean engine")
            initial = control("populate")["ranks"][0]
            require(
                initial["host_free"]
                >= sum(len(r["ids"]) for r in rows) + max(len(r["ids"]) for r in rows),
                "native HiCache plus staging exceeds builder capacity",
            )
            for i, row in enumerate(rows, 1):
                result = engine.generate(
                    input_ids=row["ids"],
                    sampling_params=dict(
                        max_new_tokens=1, temperature=0, ignore_eos=True
                    ),
                )
                state = control("status", f"doc-{i}")["ranks"][0]
                require(
                    len(result["output_ids"]) == 1
                    and state["catalog"]["prefixes"] == i
                    and not state["sparse_reserved_gpu_tokens"],
                    "invalid Prefill",
                )
                print("completed document", i, flush=True)
        else:
            control("corpus-import")
        before = control("cold")["ranks"][0]
        require(
            before["catalog"]["pages"] == n
            and before["gpu_free"] == before["gpu_size"]
            and before["host_free"] == before["host_size"],
            "cold boundary",
        )
        require(
            control("verify")["ranks"][0]["verified_pages"] == n, "incomplete readback"
        )
        if task == "loogle-build":
            control("corpus-export")
        elif task == "loogle-probe":
            require(2 == before["catalog"]["prefixes"], "scratch probe")
        elif task == "loogle-serve":
            from loogle_single_http import serve

            serve(engine, control, root, data)
        else:
            for group in "ABC":
                control("corpus-group-" + group)
    finally:
        engine.shutdown()
    (root / "model-result.json").write_text(
        json.dumps(dict(status="PASS", pages=n, mode=task))
    )


def finish(root, env):
    from sglang.srt.mem_cache.storage.granulekv.ownership import claim_device

    result = load(root / "model-result.json")
    receipt = load(root / "dma-closed.json")
    require(
        result["status"] == "PASS"
        and receipt["dma_closed"] is True
        and not receipt.get("failed")
        and result["mode"] == env["GKV_TP1_TASK"]
        and load(root / "exit.json")["exit_code"] == 0,
        "incomplete shutdown",
    )
    if env["GKV_TP1_TASK"] == "loogle-build":
        with claim_device():
            pool().publish(
                env["GKV_TP1_BANK_BUILD"],
                [load(root / "corpus-export.json")["ranks"][0]["manifest"]],
            )
    if env["GKV_TP1_TASK"] == "loogle-serve":
        from loogle_single_http import summarize

        summarize(root)
    result.update(dma_closed=True, mps_stopped=True)
    (root / "result.json").write_text(json.dumps(result, indent=2))
