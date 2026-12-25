"""Layer sources before real Q correction, only for the fixed-shape diagnostic."""

import json
from collections import Counter
from time import perf_counter_ns


def install(experiment):
    from sglang.srt.mem_cache.storage.granulekv.sparse_execution import (
        SynchronousSparseExecutor,
    )
    from sglang.srt.mem_cache.storage.granulekv.sparse_mix_policy import VllmMixPrefetch

    before = VllmMixPrefetch.before_layer
    prepare = SynchronousSparseExecutor.prepare_layer

    def observe(producer, layer, actual):
        start = perf_counter_ns()
        ledger = producer.lease.ledgers[layer]
        pending = [p for p in actual.history if ledger.pages[producer.keys[p]].pending]
        before(producer, layer, actual)
        k = layer // producer.config.window_layers * producer.config.window_layers
        plan = producer.windows[k].plan
        producer.request.diagnostic = (
            start,
            perf_counter_ns(),
            pending,
            plan.predicted[layer - k],
        )

    def capture(executor, request, layer, selection, page_keys, *args, **kwargs):
        start, ready, pending, predicted = request.diagnostic
        ledger = executor.lease.ledgers[layer]
        chosen = [p for p in selection.history if page_keys[p].private_owner is None]
        gpu = []
        cpu = []
        ssd = []
        for p in chosen:
            page = ledger.pages[page_keys[p]]
            if page.pending or request.owner not in page.owners:
                raise RuntimeError("unresolved demand at reservation")
            if page.gpu_ready:
                gpu.append(p)
            elif page.host_ready:
                cpu.append(p)
            elif page.ssd_ready:
                ssd.append(p)
            else:
                raise RuntimeError("no committed source")
        row = prepare(executor, request, layer, selection, page_keys, *args, **kwargs)
        if (len(cpu), len(ssd), len(gpu) + len(selection.history) - len(chosen)) != (
            row.cpu_reads,
            row.ssd_reads,
            row.gpu_hits,
        ):
            raise RuntimeError("immutable source counts differ from execution")
        path = (
            experiment.root
            / f"sources-{experiment.state['name']}-{experiment.rank}.jsonl"
        )
        with path.open("a") as f:
            print(
                json.dumps(
                    {
                        "rid": request.owner.request,
                        "step": request.step,
                        "layer": layer,
                        "discarded": request.step > 32,
                        "prediction": predicted,
                        "pending": pending,
                        "gpu": gpu,
                        "cpu": cpu,
                        "ssd": ssd,
                        "before_ns": start,
                        "ready_ns": ready,
                        "prepared_ns": perf_counter_ns(),
                    }
                ),
                file=f,
            )
        return row

    VllmMixPrefetch.before_layer = observe
    SynchronousSparseExecutor.prepare_layer = capture


def verify(directory, arms, count):
    results = {}
    for arm in arms:
        for rank in range(2):
            path = directory / f"sources-{arm}-{rank}.jsonl"
            summary = Counter()
            for line in path.read_text().splitlines():
                row = json.loads(line)
                prefix = "discarded_" if row["discarded"] else ""
                summary[prefix + "layers"] += 1
                for key in ("gpu", "cpu", "ssd", "pending", "prediction"):
                    summary[prefix + key] += len(row[key])
                summary[prefix + "batches"] += int(bool(row["ssd"]))
            metrics = (
                directory / f"{arm}-serial-{count - 1}.json.rank-{rank}.json.metrics"
            )
            stats = json.loads(metrics.read_text())["stats"]
            for src, tgt in (("ssd", "pages"), ("batches", "batches")):
                if summary[src] != sum(
                    stats.get(f"{p}_{tgt}", 0) for p in ("extend", "decode")
                ):
                    raise ValueError("client and layer demand disagree")
            if summary["layers"] != count * 32 * 48:
                raise ValueError("incomplete diagnostics")
            results[f"{arm}-{rank}"] = summary
    return results
