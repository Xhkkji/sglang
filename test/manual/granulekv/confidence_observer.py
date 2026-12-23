"""Instrumentation installed only in spawned TP1 cold-placement experiment processes."""

from array import array
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
from time import perf_counter, perf_counter_ns


class Trace:
    def __init__(self, output):
        self.output = output
        self.digest = sha256()
        self.phase = "extend"
        self.counts = defaultdict(Counter)
        self.batches = defaultdict(list)
        self.unused = {}
        self.total = 0

    def selected(self, step, layer, selection, *, count_use=True):
        self.phase = (
            "extend" if step == 1 else "decode" if step <= self.output else "discarded"
        )
        c = self.counts[self.phase]
        c["layers"] += 1
        c["history_pages"] += len(selection.history)
        self.digest.update(array("I", (step, layer, len(selection.attention))))
        self.digest.update(array("I", selection.attention))
        if count_use:
            self.unused[layer].difference_update(selection.history)

    def summary(self):
        result = {}
        for phase, counts in self.counts.items():
            batches = self.batches[phase]
            waits = sorted(t for n, t in batches)
            result[phase] = dict(
                counts,
                demand_batches=len(batches),
                demand_pages=sum(n for n, t in batches),
                demand_wait_s=sum(waits) / 1e9,
                wait_p95_ms=waits[(95 * len(waits) - 1) // 100] / 1e6
                if waits
                else None,
                batch_pages=dict(Counter(n for n, t in batches)),
                small_wait_s=sum(t for n, t in batches if n <= 4) / 1e9,
            )
        return dict(
            stages=result,
            selection_sha256=self.digest.hexdigest(),
            cpu_complement_pages=self.total,
            cpu_complement_used=self.total - sum(map(len, self.unused.values())),
        )


def install():
    import torch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.storage.granulekv.runtime import GranuleKVRuntime
    from sglang.srt.mem_cache.storage.granulekv.sparse_confidence_policy import (
        PartialBacking,
        rank_history,
    )
    from sglang.srt.mem_cache.storage.granulekv.sparse_engine import (
        SparseDispatchBackend,
    )
    from sglang.srt.mem_cache.storage.granulekv.sparse_mixed import MixedSparseTransport
    from sglang.srt.mem_cache.storage.granulekv.sparse_policy import SparseConfig
    from sglang.srt.mem_cache.storage.granulekv.sparse_prefix import SparsePrefixCatalog
    from sglang.srt.mem_cache.storage.granulekv.sparse_residency import LayerResidency
    from sglang.srt.mem_cache.storage.granulekv.sparse_session import SparseSession

    directory = Path(os.environ["GKV_TP1_CONFIDENCE"])
    spec = json.loads((directory / "trials.json").read_text())
    sample = spec["tokens"] - 32
    queries, build = {}, dict(sample_positions=[sample, sample + 16])
    trace = rankings = semantic = None
    batched = spec.get("layout")
    if batched:
        from confidence_batch import BatchTrace
    prefixes = {}
    builds = []
    restore = SparseSession.restore_prefix
    forward = SparseDispatchBackend.forward
    populate = SparsePrefixCatalog.populate
    write = GranuleKVRuntime.write_async
    control = Scheduler.granulekv_experiment
    prepare = SparseSession.prepare_layer
    submit = MixedSparseTransport.submit
    allocate = LayerResidency._allocate_gpu

    def capture(self, q, k, v, layer, fb, *args, **kwargs):
        if (
            self.coordinator.experiment_phase == "populate"
            and fb.forward_mode.is_extend()
        ):
            (start,) = fb.extend_prefix_lens_cpu
            (length,) = fb.extend_seq_lens_cpu
            if start <= sample and sample + 16 <= start + length:
                assert layer.layer_id not in queries and fb.batch_size == 1
                queries[layer.layer_id] = (
                    q.detach()
                    .reshape(length, 28, 128)[sample - start : sample - start + 16]
                    .clone()
                )
        return forward(self, q, k, v, layer, fb, *args, **kwargs)

    def writing(self, keys, host_indices):
        if "catalog_start" in build and "write_start" not in build:
            build["write_start"] = perf_counter()
        return write(self, keys, host_indices)

    def commit(self, req, pool, native_indices):
        nonlocal rankings, build, semantic
        if batched:
            build = dict(sample_positions=[sample, sample + 16])
        # Only population is synchronized. Timed serving retains native overlap.
        torch.cuda.synchronize(pool.k_buffer[0].device)
        build["catalog_start"] = perf_counter()
        record = populate(self, req, pool, native_indices)
        ranked = perf_counter()
        build["staging_and_summaries_s"] = build["write_start"] - build["catalog_start"]
        build["write_drain_publish_s"] = ranked - build["write_start"]
        try:
            assert record.tokens == spec["tokens"] and len(queries) == 28
            rankings = tuple(
                rank_history(queries[lid], record.summaries[lid], sample)
                for lid in range(28)
            )
            build["ranking_sha256"] = sha256(
                b"".join(array("I", r).tobytes() for r in rankings)
            ).hexdigest()
            if not batched and any(t.endswith("-semantic25") for t in spec["trials"]):
                from semantic_tp1 import build as build_semantic

                semantic = build_semantic(queries, record.summaries, pool, native_indices, sample)
                build["semantic_sha256"] = sha256(semantic.rankings.tobytes()).hexdigest()
            build["ranked_pages_per_layer"] = len(rankings[0])
        except (AssertionError, ValueError, KeyError) as exc:
            build["ranking_error"] = repr(exc)
        finally:
            queries.clear()
        build["ranking_s"] = perf_counter() - ranked
        if batched:
            if "ranking_error" in build:
                raise RuntimeError(build["ranking_error"])
            prefixes[record.lease] = rankings
            builds.append(build)
        (directory / "build.json").write_text(json.dumps(builds if batched else build))
        return record

    def boundary(self, action, report_path=None):
        nonlocal trace
        outcome = control(self, action, report_path)
        if action == "cold":
            trace = None
            path = directory / "current.json"
            if not path.exists():
                return outcome  # Initial verification of the committed SSD payload
            case = json.loads(path.read_text())
            sparse = self.tree_cache.granulekv_sparse
            sparse.enable_shared()
            m = sparse.resources
            assert not m.active and not m.host_indices and m.gpu is None
            capacity = spec["batch"] if batched else 1
            assert sparse.shared_request_capacity == capacity and sparse.overlap_enabled
            assert (
                sparse.config == SparseConfig()
                and sparse.runtime.connector.read_limit == 32
            )
            working = sparse.config.working_set_bound(
                m.admission.query_heads, m.admission.max_query_tokens
            )
            assert working * capacity <= case["pages"] <= sparse.pool.size // 16
            m.gpu_pages = case["pages"]
            m.partial_backing = None
            if batched:
                assert not getattr(m, "pending_windows", {})
                trace = BatchTrace(case, spec["tokens"], prefixes, sparse.config)
                return outcome
            if case["mode"] == "solid":
                m.partial_backing = PartialBacking(0)
            elif case["mode"] == "semantic25":
                assert semantic is not None
                m.partial_backing = semantic
            elif case["mode"] == "confidence":
                m.partial_backing = PartialBacking(case["ratio"], rankings)
            else:
                assert case["mode"] == "full"
            trace = Trace(case["output"])
            # Accounting sets are prepared outside the timed interval. No KV loaded here.
            from sglang.srt.mem_cache.storage.granulekv.sparse_mix_policy import (
                initial_prediction,
            )

            pages = spec["tokens"] // 16 - 1
            selected = set(initial_prediction(pages, sparse.config))
            other = tuple(i for i in range(pages) if i not in selected)
            for lid in range(28):
                cpu = (
                    other
                    if m.partial_backing is None
                    else m.partial_backing.cpu_pages(lid, other)
                )
                trace.unused[lid] = set(cpu)
                trace.total += len(cpu)
        elif action == "status" and trace is not None:
            (directory / "trace.json").write_text(json.dumps(trace.summary()))
            trace = None
        return outcome

    def restored(self, record, history_tokens):
        restore(self, record, history_tokens)
        if batched and trace is not None:
            assert history_tokens == spec["tokens"] - 16
            self.prefetch.partial = trace.bind(self.state.owner, record.lease)

    def prepared(self, request, layer, selection, keys, *args, **kwargs):
        if batched:
            trace.observe(request.owner, request.step, layer, selection)
        else:
            trace.selected(request.step, layer, selection)
        result = prepare(self, request, layer, selection, keys, *args, **kwargs)
        trace.counts[trace.phase].update(
            gpu_hits=result.gpu_hits,
            h2d_pages=result.cpu_reads,
            ssd_pages=result.ssd_reads,
        )
        return result

    def allocated(self, *args, **kwargs):
        victim = allocate(self, *args, **kwargs)
        if victim is not None and trace is not None:
            trace.counts[trace.phase]["evictions"] += 1
        return victim

    def submitted(self, *args, **kwargs):
        group = submit(self, *args, **kwargs)
        if group.future is not None and not kwargs.get("speculative", False):
            wait = group.future.result
            batches = trace.batches[trace.phase]
            n = len(group.io_tickets)

            def timed(*a, **kw):
                # Remove the one-shot observer before blocking or propagating errors.
                del wait.__self__.result
                start = perf_counter_ns()
                value = wait(*a, **kw)
                batches.append((n, perf_counter_ns() - start))
                return value

            group.future.result = timed
        return group

    SparseDispatchBackend.forward = capture
    SparsePrefixCatalog.populate = commit
    GranuleKVRuntime.write_async = writing
    Scheduler.granulekv_experiment = boundary
    if batched:
        SparseSession.restore_prefix = restored
    SparseSession.prepare_layer = prepared
    MixedSparseTransport.submit = submitted
    LayerResidency._allocate_gpu = allocated
