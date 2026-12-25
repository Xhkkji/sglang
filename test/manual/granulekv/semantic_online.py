"""TP2 experiment hooks. Install only inside the dedicated experiment subprocess."""

from equal_routes import RESIDUAL, EQUAL
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sglang.srt.mem_cache.storage.granulekv.semantic_policy import PagePlan


def install():
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.storage.granulekv.runtime import GranuleKVRuntime
    from sglang.srt.mem_cache.storage.granulekv.sparse_mix_policy import VllmMixPrefetch
    from sglang.srt.mem_cache.storage.granulekv.sparse_session import SparseSession

    root = Path(os.environ["GRANULEKV_TP_GATE_RUN"])
    index = Path(os.environ["GKV_SEMANTIC_INDEX"])
    http = os.environ.get("GKV_SEMANTIC") == "http"
    scope = None
    cache = {}
    state = {}
    if http:
        from semantic_http import Online

        scope = Online(index, root)
        from sglang.srt.mem_cache.storage.granulekv.multigpu.tp import TPCoordinator

        release = TPCoordinator.release

        def finish_request(self, req):
            value = release(self, req)
            scope.complete(req)
            if experiment:
                experiment.retire(req.rid)
            return value

        TPCoordinator.release = finish_request
    boundary = Scheduler.granulekv_experiment
    restore = SparseSession.restore_prefix
    prepare = SparseSession.prepare_layer
    read = GranuleKVRuntime.read_sparse_async
    before = VllmMixPrefetch.before_layer
    arm = VllmMixPrefetch._arm
    finish = VllmMixPrefetch.finish_step
    stats = Counter()
    experiment = None
    if os.getenv("GKV_DEMAND_POLICY"):
        from semantic_warmup_online import Experiment, config, proxy_plan

        experiment = Experiment(config(), root, stats)
        experiment.install()
        if scope is not None:
            scope.settings = experiment.settings

    def control(self, action, report_path=None):
        sparse = self.tree_cache.granulekv_sparse
        local = sparse.tp_context.in_control
        if local and os.getenv("GKV_BOUNDED_BUILD") == "1" and action == "snapshot-export":
            from bounded_prefix import export
            sparse.runtime.drain()
            export(sparse, root)
            return boundary(self, "status", report_path)
        audit = local and action=="bounded-audit" and os.getenv("GKV_LIMIT_GPU")
        if audit:
            action="status"
        if local and os.getenv("GKV_LIMIT_GPU"):
            from bounded_trial import control as bounded_control
            action = bounded_control(sparse,root,action)
        result = boundary(self, action, report_path)
        retained = (
            experiment
            and http
            and action == "status"
            and os.getenv("GKV_WORKLOAD") == "cached"
            and "-before.json.rank-" in str(report_path)
            and json.loads((root / "trial.json").read_text()).get("retain_history")
        )
        if local and (
            retained
            or action == "cold"
            or (http and action.startswith("corpus-group-"))
        ):
            trial = json.loads((root / "trial.json").read_text())
            state.clear()
            stats.clear()
            state.update(trial, digests=[], selection=hashlib.sha256())
            if os.getenv("GKV_LIMIT_GPU"):
                state["demand_map"] = {}
            if experiment:
                experiment.reset(state, sparse.tp_context.rank, retained=retained)
            if scope is not None:
                scope.reset(trial)
            elif trial["name"] != "full":
                name = trial["rank"]
                if name == "demand":
                    residual = trial.get("route") in RESIDUAL
                    common = trial.get("route") in EQUAL
                    key = (name, trial["ratio"], residual, common)
                    if key not in cache:
                        cache[key] = proxy_plan(
                            index, trial["ratio"], experiment.settings, residual=residual, common_seed=common
                        )
                    state["plan"] = cache[key]
                    return result
                if name not in cache:
                    cache[name] = np.load(index / f"{name}.npy").astype(np.int32)
                state["plan"] = PagePlan(trial["ratio"], cache[name])
        if local and action == "status" and state:
            if experiment:
                experiment.status()
            Path(str(report_path) + ".metrics").write_text(
                json.dumps(
                    {
                        "name": state["name"],
                        "route": state.get("route",state["name"]),
                        "plans": state["digests"],
                        "decisions": scope.decisions if http else {},
                        "selection": state["selection"].hexdigest(),
                        "stats": dict(stats),
                        "periods": experiment.records if experiment else {},
                        "profile_cache": bool(os.getenv("GKV_LIMIT_PROFILE")),
                        "demand_map": {
                            request: np.packbits(np.frombuffer(flags, dtype=np.uint8)).tobytes().hex()
                            for request, flags in state.get("demand_map", {}).values()
                        },
                        "cache": (sparse.resources.history.snapshot() if audit else sparse.resources.history.counters())
                        if getattr(sparse.resources, "history", None) else None,
                    }
                )
            )
        return result

    def restored(self, record, history_tokens):
        restore(self, record, history_tokens)
        start = perf_counter_ns()
        if scope is None:
            plan = state.get("plan")
        else:
            plan = scope.shared(
                self.resources.manager.tp_context,
                self.resources.owner.request,
                record,
                history_tokens,
            )
        if "demand_map" in state:
            rid = self.resources.owner.request
            mapping = state["demand_map"]
            key = rid.removeprefix(state["label"] + "-") if http else str(len(mapping))
            if rid in mapping:
                raise ValueError("duplicate restored request")
            mapping[rid] = (key, bytearray(self.pool.layer_num * state.get("n", 32)))
        if plan is not None:
            if plan.rankings.shape != (self.pool.layer_num, history_tokens // 16):
                raise ValueError("plan length differs from history")
            signature = hashlib.sha256(plan.rankings.tobytes())
            if hasattr(plan, "groups"):
                for groups in plan.groups:
                    signature.update(len(groups).to_bytes(4, "little"))
                    for pages, support in groups:
                        signature.update(len(pages).to_bytes(4, "little"))
                        signature.update(support.to_bytes(4, "little"))
                        signature.update(pages.tobytes())
            bounded = getattr(self.resources.manager,"history",None)
            if bounded:
                from bounded_trial import policy
                bounded.configure(policy(state.get("route",state["name"])),state.get("max_reads"))
            if experiment:
                experiment.attach(self.prefetch, plan, record.lease,
                                  prior=scope.decisions[self.resources.owner.request] if scope else 0)
                signature.update(str(getattr(plan, "quotas", ())).encode())
            else:
                self.prefetch.partial = plan
            state["digests"].append(signature.hexdigest())
        else:
            state["digests"].append("full")
        stats["policy_ns"] += perf_counter_ns() - start

    def prepared(self, request, layer, selection, keys, *args, **kwargs):
        # The mask is already materialized by SGLang. No extra CUDA sync.
        if state.get("check"):
            state["selection"].update(
                np.asarray(selection.attention, dtype="<u4").tobytes()
            )
            state["selection"].update(b"\xff" * 4)
        if scope is not None:
            scope.observed(request, layer, selection)
        state["phase"] = (
            "discarded"
            if request.step > state.get("n", 32)
            else ("extend" if request.step == 1 else "decode")
        )
        if state.get("route") in EQUAL and state["phase"] != "discarded":
            self.prefetch.partial.before_demand(self.prefetch, layer, selection.history)
        result = prepare(self, request, layer, selection, keys, *args, **kwargs)
        stats["layers"] += 1
        stats["gpu_hits"] += result.gpu_hits
        stats["cpu_hits"] += result.cpu_reads
        stats["demand_layers"] += int(result.ssd_reads > 0)
        if "demand_map" in state and state["phase"] != "discarded" and result.ssd_reads:
            flags = state["demand_map"][request.owner.request][1]
            flags[(request.step - 1) * self.pool.layer_num + layer] = 1
        return result

    def observed_read(self, rid, reads, ready, *, speculative=False):
        start = perf_counter_ns()
        f = read(self, rid, reads, ready, speculative=speculative)
        elapsed = perf_counter_ns() - start
        if speculative:
            if experiment:
                experiment.active[:] = [v for v in experiment.active if not v.done()]
                experiment.active.append(f)
                cpu_pages = sum(r.host_page is not None for r in reads)
                stats["spec_host_pages"] += cpu_pages
                if cpu_pages and rid in experiment.owners:
                    experiment.records[experiment.owners[rid]]["cpu_batches"].append(cpu_pages)
            stats["prefetch_batches"] += 1
            stats["prefetch_pages"] += len(reads)
            return f
        phase = state["phase"]
        entry = experiment.record(phase, reads, elapsed, start) if experiment else None
        stats[phase + "_submit_ns"] += elapsed
        stats[phase + "_batches"] += 1
        stats[phase + "_pages"] += len(reads)
        result = f.result

        def wait(*a, **kw):
            start = perf_counter_ns()
            try:
                return result(*a, **kw)
            finally:
                duration = perf_counter_ns() - start
                if entry is not None:
                    entry["wait_us"] = duration / 1e3
                stats[phase + "_wait_ns"] += duration
                if len(reads) <= 4:
                    stats[phase + "_small_ns"] += duration

        f.result = wait
        return f

    def schedule(self, start):
        t = perf_counter_ns()
        arm(self, start)
        stats["arm_ns"] += perf_counter_ns() - t

    def advance(self, layer, actual):
        t = perf_counter_ns()
        prior = stats["arm_ns"]
        before(self, layer, actual)
        stats["window_ready_ns"] += perf_counter_ns() - t - (stats["arm_ns"] - prior)

    def drain(self):
        t = perf_counter_ns()
        finish(self)
        stats["finish_ns"] += perf_counter_ns() - t

    Scheduler.granulekv_experiment = control
    SparseSession.restore_prefix = restored
    SparseSession.prepare_layer = prepared
    GranuleKVRuntime.read_sparse_async = observed_read
    VllmMixPrefetch._arm = schedule
    VllmMixPrefetch.before_layer = advance
    VllmMixPrefetch.finish_step = drain
    if experiment and os.environ.get("GKV_SERIAL_CHECK"):
        import semantic_demand_capture

        semantic_demand_capture.install(experiment)
