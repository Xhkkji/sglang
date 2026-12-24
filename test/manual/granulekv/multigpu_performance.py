"""TP2 Engine measurements. Never import diagnostic reference hooks here."""
import json
import time
from functools import wraps


def install():
    """Host wall time only. These intervals overlap and must not be summed."""
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.storage.granulekv.multigpu.tp import TPContext, TPSelector
    from sglang.srt.mem_cache.storage.granulekv.sparse_mixed import MixedSparseTransport
    from sglang.srt.mem_cache.storage.granulekv.sparse_execution import SynchronousSparseExecutor
    from collections import Counter
    totals = Counter()

    def observe(cls, method, label):
        original = getattr(cls, method)

        @wraps(original)
        def timed(self, *args, **kwargs):
            start = time.perf_counter_ns()
            result = original(self, *args, **kwargs)
            totals[label] += time.perf_counter_ns() - start
            return result

        setattr(cls, method, timed)

    observe(Scheduler, "get_next_batch_to_run", "schedule_ns")
    observe(TPContext, "gather", "tp_lifecycle_ns")
    observe(TPSelector, "_selected_pages", "tp_selection_and_host_copy_ns")
    observe(MixedSparseTransport, "wait_gpu", "mixed_wait_gpu_ns")
    observe(MixedSparseTransport, "progress", "mixed_progress_ns")
    original_backup = SynchronousSparseExecutor.enqueue_backup

    @wraps(original_backup)
    def backup(self, prepared, after_event):
        event = original_backup(self, prepared, after_event)
        ledger = self.lease.ledgers[prepared.layer]
        totals["tail_d2h_tokens"] += sum(
            ledger.pages[w.key].valid_tokens for w in prepared.writes)
        return event

    SynchronousSparseExecutor.enqueue_backup = backup
    original = Scheduler.granulekv_experiment

    @wraps(original)
    def report(self, action, report_path=None):
        sparse = self.tree_cache.granulekv_sparse
        if sparse.tp_context.in_control:
            sparse.stats.update({k: v - sparse.stats[k] for k, v in totals.items()})
        return original(self, action, report_path)

    Scheduler.granulekv_experiment = report


def delta(after, before):
    return {k: v - before.get(k, 0) for k, v in after.items()}


def check_rank(before, after, batch, output, cache, geometry, *, ssd_only=False,gpu_pages=4096):
    layers, page, token_bytes = geometry
    stats = delta(after["stats"], before["stats"])
    io = delta(after["io"], before["io"])
    discarded = stats.get("discarded_lookahead_request_steps", 0)
    assert 0 <= discarded <= batch * int(after["overlap"])
    assert stats["released"] == stats["restores"] == batch
    assert stats["attention_batch_requests"] == (batch * output + discarded) * layers
    calls = stats["attention_batch_calls"]
    assert stats[f"attention_batch_size_{batch}"] == calls
    assert calls * batch == stats["attention_batch_requests"]
    assert not any(v for k, v in stats.items() if k.startswith("oracle_"))
    assert after["sparse_reserved_gpu_tokens"] == gpu_pages * page
    assert not after["layer_completion"]["pending"] and not after["layer_completion"]["failed"]
    if cache == "cold":
        assert before["host_free"] == before["host_size"]
        assert before["gpu_free"] == before["gpu_size"]
        assert io["gpu_read_bytes"] > 0
        assert (io["cpu_read_bytes"] == 0 if ssd_only else io["cpu_read_bytes"] > 0)
    else:
        assert io["cpu_read_bytes"] == io["gpu_read_bytes"] == 0
        if cache == "hot":
            assert before["host_free"] < before["host_size"]
            assert io["history_h2d_bytes"] > 0
    assert token_bytes % layers == 0
    io["tail_d2h_bytes"] = stats["tail_d2h_tokens"] * (token_bytes // layers)
    io["history_d2h_bytes"] = stats.get("prefetch_history_d2h_pages", 0) * page * (token_bytes // layers)
    return dict(stats=stats, io=io, tail=delta(after["tail_writeback"], before.get("tail_writeback", {})))


def run(engine, control, ids, output, directory, results, native):
    from mix_performance import measure
    from pair_comparison import measure_pair
    from mix_workloads import digest
    from pathlib import Path

    model = json.loads((Path(results["model"]) / "config.json").read_text())
    caps = json.loads((directory / "preflight.json").read_text())
    assert len(caps) == 2 and caps[0] == caps[1]
    geometry = (model["num_hidden_layers"], results["page_size"], caps[0]["kv_bytes_per_token_per_rank"])
    results.update(input_tokens=len(ids), input_sha256=digest(ids), geometry=geometry,
                   seed=42, chunk=1024, cuda_graph=False, stream_interval=1,
                   timing="Engine submission through both ranks drained, including status RPC")
    control("cold")
    for batch in (1, 2):
        engine.generate(input_ids=[ids]*batch, sampling_params=dict(
            temperature=0, max_new_tokens=2, ignore_eos=True))
        control("status")
    reference = None
    for mode in ("sequential", "batched"):
        # The measured cold pair warms the corresponding hot pair independently.
        for cache in ("cold", "hot"):
            before = control(cache)
            assert len(before["ranks"]) == 2 and before["overlap"] == results["overlap"]
            if mode == "sequential":
                pair = measure_pair(engine, control, ids, output, measure)
            else:
                sample = measure(engine, control, ids, 2, output)
                pair = dict(mode=mode, requests=[sample],
                            service_with_drain_seconds=sample["service_with_drain_seconds"],
                            output_tokens_per_second=sample["output_tokens_per_second"])
            pair.update(cache=cache, initial=before)
            results["cases"].append(pair)
            for i, sample in enumerate(pair["requests"]):
                after = sample["report"]
                assert len(after["ranks"]) == 2
                sample["rank_deltas"] = [
                    check_rank(a, b, sample["batch"], output, "retained" if i else cache, geometry)
                    for a, b in zip(before["ranks"], after["ranks"])]
                sample["tpot_seconds"] = [(end-first)/(output-1) for first, end in zip(
                    sample["ttft_seconds"], sample["output_finished_seconds"])]
                for reply in sample["outputs"]:
                    tokens = reply["output_ids"]
                    if reference is None:
                        reference = tokens
                    assert tokens == reference and tokens[:1] == native["output_ids"]
                before = after
            (directory / "partial.json").write_text(json.dumps(results, indent=2)+"\n")
            print(mode, cache, pair["service_with_drain_seconds"], flush=True)
    for rank in range(2):
        def read_bytes(pair):
            io = pair["requests"][0]["rank_deltas"][rank]["io"]
            return io["cpu_read_bytes"] + io["gpu_read_bytes"]
        assert read_bytes(results["cases"][0]) == read_bytes(results["cases"][2])
    results["speedup"] = {cache: results["cases"][i]["service_with_drain_seconds"] /
                          results["cases"][i+2]["service_with_drain_seconds"]
                          for i, cache in enumerate(("cold", "hot"))}
