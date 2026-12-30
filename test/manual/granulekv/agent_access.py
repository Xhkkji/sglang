"""W3 observations and placement scoped to one Agent worker, never product paths."""

import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from time import perf_counter_ns as clock

import numpy as np

from agent_policy import Feedback, RANKED, choose, ranking


class Admission:
    """Only CPU supplement changes. Never enable speculative rolling SSD reads."""

    def __init__(self, study, lease, base, prompt):
        self.study, self.base, self.lease = study, base, lease
        self.rid = lease.owner.request
        _, sid, version, _ = self.rid.split("-")
        self.sid, self.version = int(sid), int(version)
        self.feedback = study.feedback[self.sid]
        self.final = prompt == study.lengths[self.sid][self.feedback.turn]
        self.detail = study.detail
        if getattr(study, "signals", False):
            from agent_signal import Capture

            self.capture = Capture()
        self.initial = {}
        self.rows = {}
        self.read_clocks = []
        self.tails = {}
        self.evictions = []
        self.gpu_evictions = []
        self.stats = Counter()
        self.index = {lease.keys[p]: p for p in range(base)}
        self.layer = {id(layer.history): i for i, layer in enumerate(lease.gpu.ledgers)}
        if self.detail:
            study.identities.update(
                {k: (self.sid, p, k.storage_key) for k, p in self.index.items()}
            )
        start = clock()
        self.rankings = []
        if study.route in RANKED:
            for layer, scores in enumerate(study.semantic[self.sid]):
                self.rankings.append(
                    ranking(study.route, scores, self.feedback.previous[layer], base)
                )
        self.stats["rank_ns"] = clock() - start
        self.rolling = None
        if self.final and getattr(study, "rolling", None):
            from agent_rolling import Rolling

            self.rolling = Rolling(self)

    def cpu_pages(self, layer, complement):
        start = clock()
        ledger = self.lease.gpu.ledgers[layer]
        pages = ledger.pages
        keys = self.lease.keys
        route = self.study.route
        if self.detail:
            self.initial[layer] = dict(
                gpu=[p for p in range(self.base) if pages[keys[p]].gpu_ready],
                cpu=[p for p in range(self.base) if pages[keys[p]].host_ready],
                pending=[p for p in range(self.base) if pages[keys[p]].pending],
                complement=list(complement),
                sent=[],
            )
        if route not in RANKED:
            return () if route == "LRU" else tuple(complement)
        eligible = []
        for p in complement:
            key = keys[p]
            page = pages[key]
            if not (page.gpu_ready or page.host_ready or page.pending):
                if key.private_owner is not None or not page.ssd_ready:
                    raise RuntimeError("uncommitted supplement")
                eligible.append(p)
        quota = int(len(complement) * self.study.ratio)
        limit = min(quota, ledger.history.pool.limit)
        quota_now = (
            self.rolling.initial(layer, len(eligible), limit) if self.rolling else limit
        )
        chosen = choose(self.rankings[layer], eligible, quota_now)
        self.stats.update(
            quota=quota,
            capacity_clip=quota - limit,
            unavailable=limit - len(chosen),
            chosen=len(chosen),
            admission_ns=clock() - start,
        )
        return chosen

    @staticmethod
    def may_read_ssd(key, page):
        return False

    def observe(self, session, request, layer, selection, query):
        k = (request.step, layer)
        ledger = self.lease.gpu.ledgers[layer]
        actual = tuple(p for p in selection.history if p < self.base)
        row = dict(
            actual=actual,
            step=k[0],
            layer=layer,
            private=selection.history[len(actual) :],
        )
        self.rows[k] = row
        if self.detail:
            row["pending"] = [
                p for p in actual if ledger.pages[self.lease.keys[p]].pending
            ]
            row["tokens"] = selection.query_tokens
            row["complete"] = selection.history_tokens // 16
            if request.step == 1 and self.final:
                self.tails[layer] = tail_queries(
                    query,
                    session.summaries[layer, : self.base],
                    session.selector.config,
                )

    def finish(self, req, ctx):
        n = len(req.output_ids)
        layers = len(self.feedback.previous)
        selected = [[] for _ in range(layers)]
        h = hashlib.sha256()
        phases = {
            phase: Counter()
            for phase in ("initial", "revisit", "continuation", "decode")
        }
        for (step, layer), row in sorted(self.rows.items()):
            if step <= n:
                selected[layer].append(row["actual"])
                phase = (
                    "decode"
                    if step > 1
                    else "continuation"
                    if self.feedback.segment
                    else "revisit"
                    if self.feedback.turn
                    else "initial"
                )
                phases[phase].update(
                    layers=1,
                    groups=int(row["ssd_n"] > 0),
                    missing=row["ssd_n"],
                    h2d=row["cpu_n"],
                    **row.get("waits", {}),
                )
                full = (*row["actual"], *row.get("private", ()))
                h.update(
                    np.asarray([step, layer, len(full), *full], dtype="<u2").tobytes()
                )
                self.stats.update(
                    groups=int(row["ssd_n"] > 0),
                    missing=row["ssd_n"],
                    h2d=row["cpu_n"],
                    **row.get("waits", {}),
                )
            else:
                self.stats["extra_layer_steps"] += 1
        if not n or any(len(x) != n for x in selected):
            raise RuntimeError("incomplete confirmed Agent selection")
        # Lifecycle times can overlap. Retain one aggregate per service class.
        for kind, begin, timer in getattr(self, "read_clocks", ()):
            if timer.sent is None or timer.complete is None:
                raise RuntimeError("unretired Agent sparse read")
            self.stats[kind + "_batches"] += 1
            self.stats[kind + "_build_ns"] += round((timer.enqueued - begin) * 1e9)
            self.stats[kind + "_queue_ns"] += round((timer.sent - timer.enqueued) * 1e9)
            self.stats[kind + "_service_ns"] += round(
                (timer.complete - timer.sent) * 1e9
            )
        meta = dict(
            rid=self.rid,
            session=self.sid,
            version=self.version,
            base=self.base,
            turn=self.feedback.turn,
            segment=self.feedback.segment,
            final=self.final,
            valid=n,
            selection=h.hexdigest(),
            stats=self.stats,
            phases=phases,
        )
        if getattr(self.study, "signals", False):
            self.capture.save(
                self.study.root / f"{self.rid}-signals-{ctx.rank}.npz", self.rows
            )
        if self.detail:
            meta.update(
                initial=self.initial,
                rows=list(self.rows.values()),
                evicted=self.evictions,
                gpu_evicted=self.gpu_evictions,
                identities=[k.storage_key for k in self.index],
            )
            if self.tails:
                import torch

                mask = (
                    torch.stack([self.tails[layer] for layer in range(layers)])
                    .cpu()
                    .numpy()
                )
                np.save(
                    self.study.root / f"{self.rid}-tail-{ctx.rank}.npy",
                    np.packbits(mask, axis=-1),
                )
        (self.study.root / f"{self.rid}-access-{ctx.rank}.json").write_text(
            json.dumps(meta, separators=(",", ":"))
        )
        if getattr(self, "rolling", None):
            self.rolling.finish()
        if getattr(self.study, "rolling", None):
            for layer, steps in enumerate(selected):
                key = (self.sid, layer)
                self.study.staged.setdefault(key, []).extend(steps)
                if self.final:
                    self.study.past[key] = self.study.staged.pop(key)
        self.feedback.publish(self.base, selected, self.final)
        return h.hexdigest()


def tail_queries(q, env, config):
    """Per-token top-k on the historical segment prefix, local heads only."""
    import torch

    n = len(env)
    q = q[-16:]
    result = torch.zeros((len(q), n), device=q.device, dtype=torch.bool)
    start, end = config.initial_pages, n - config.recent_pages
    result[:, :start] = True
    result[:, max(start, end) :] = True
    if end > start:
        q = q.reshape(len(q), env.shape[2], -1, q.shape[-1])
        pages = env[start:end]
        score = torch.einsum("tkhd,pkd->tkhp", q.clamp_min(0), pages[:, 1])
        score += torch.einsum("tkhd,pkd->tkhp", q.clamp_max(0), pages[:, 0])
        idx = score.argsort(dim=-1, descending=True, stable=True)[..., : config.budget]
        result.scatter_(1, idx.reshape(len(q), -1) + start, True)
    return result


class Study:
    def __init__(self, opts):
        self.root = Path(os.environ["GRANULEKV_TP_GATE_RUN"])
        self.lengths = json.loads((self.root / "agent-lengths.json").read_text())
        self.route = opts["route"]
        self.ratio = opts.get("cpu_ratio")
        self.detail = opts.get("trace_access", False)
        self.signals = opts.get("trace_semantic", False)
        self.means = {}
        self.time_reads = opts.get("time_reads", False)
        self.rolling = opts.get("residual")
        self.output = opts.get("output")
        self.cost, self.past, self.staged = {}, {}, {}
        self.score = self.detail or self.route in RANKED
        self.current = None
        self.semantic, self.feedback, self.identities, self.queries = {}, {}, {}, {}
        self.install()

    def seed(self, req, version, ctx):
        sid = int(req.rid.split("-")[1])
        self.feedback[sid] = Feedback(len(version.summaries))
        if not self.score:
            return
        from semantic_index import historical
        import torch

        def local():
            if self.signals:
                from agent_signal import save_means

                save_means(
                    self.root / f"means-{sid}-{ctx.rank}.npy",
                    self.means,
                    len(version.summaries),
                    len(version.keys),
                )
            q = self.queries.pop(req.rid)
            queries = torch.stack([q[i] for i in range(len(version.summaries))]).cpu()
            end = sample_start(len(req.origin_input_ids)) // 16
            a = np.stack(
                [
                    historical(query, env, end)
                    for query, env in zip(queries, version.summaries, strict=True)
                ]
            )
            if not np.isfinite(a).all():
                raise ValueError("nonfinite seed confidence")
            return a

        partial = ctx.stage("agent-local-query", local)
        x, y = ctx.gather("agent-query-votes", partial)
        order = np.argsort(-(x + y), axis=1, kind="stable").astype(np.int32)
        self.semantic[sid] = order
        if ctx.rank == 0 and self.detail:
            np.save(self.root / f"seed-rank-{sid}.npy", order)

    def install(self):
        from sglang.srt.layers.attention.dual_chunk_flashattention_backend import (
            DualChunkFlashAttentionBackend as DCA,
        )
        from sglang.srt.mem_cache.storage.granulekv import (
            sparse_session,
            sparse_mixed,
            sparse_mix_policy,
            bounded_cache,
        )

        session = sparse_session.SparseSession
        transport = sparse_mixed.MixedSparseTransport
        prefetch = sparse_mix_policy.VllmMixPrefetch
        forward = DCA.forward_extend
        prepare = session.prepare_layer
        submit, progress = transport.submit, transport.progress
        complete = prefetch._complete
        victim = bounded_cache.LayerHistory.victim
        gpu_evicted = bounded_cache.LayerHistory.gpu_evicted

        def gpu_event(history, key):
            if key.private_owner is None:
                a = self.current
                sid, page, _ = self.identities[key]
                a.gpu_evictions.append((a.layer[id(history)], sid, page))
            return gpu_evicted(history, key)

        def native(backend, q, k, v, layer, forward_batch, *a, **kw):
            fb = forward_batch
            if fb.rids and fb.rids[0].startswith("ag-") and fb.rids[0].endswith("-0-0"):
                (rid,) = fb.rids
                (first,) = fb.extend_prefix_lens_cpu
                if self.signals:
                    from agent_signal import collect_means

                    collect_means(self.means, layer.layer_id, first, k, backend)
                start = sample_start(self.lengths[int(rid.split("-")[1])][0]) - first
                if 0 <= start and start + 16 <= len(q):
                    self.queries.setdefault(rid, {})[layer.layer_id] = (
                        q[start : start + 16, : q.shape[-1] // 5]
                        .reshape(16, backend.num_heads, backend.head_size)
                        .detach()
                        .clone()
                    )
            return forward(backend, q, k, v, layer, fb, *a, **kw)

        def observe(s, request, layer, selection, keys, query, new_k, new_v, *, rid):
            state = s.prefetch.partial
            if state is not self.current or state.rid != request.owner.request:
                raise RuntimeError("Agent capture requires one live request")
            if state.rolling:
                state.rolling.consume(s, layer, selection)
            state.observe(s, request, layer, selection, query)
            row = state.rows[request.step, layer]
            result = prepare(
                s, request, layer, selection, keys, query, new_k, new_v, rid=rid
            )
            row.update(ssd_n=result.ssd_reads, cpu_n=result.cpu_reads)
            if state.rolling:
                state.rolling.prepared(s, layer, row)
            if self.detail:
                start = (
                    layer
                    // s.prefetch.config.window_layers
                    * s.prefetch.config.window_layers
                )
                plan = s.prefetch.windows[start].plan
                row.update(
                    predicted=plan.predicted[layer - start], union=plan.gpu_pages
                )
            return result

        def submitted(
            t, pages, rid, *, speculative=False, host_only=(), dependency=None
        ):
            if self.time_reads:
                from time import monotonic
                from sglang.srt.mem_cache.storage.granulekv.multigpu.read_clock import (
                    ReadClock,
                )

                t.runtime.read_clock_factory = ReadClock
                begin = monotonic()
            group = submit(
                t,
                pages,
                rid,
                speculative=speculative,
                host_only=host_only,
                dependency=dependency,
            )
            state = self.current
            if self.time_reads and group.future is not None:
                kind = (
                    ("rolling" if t.request.step > 1 else "window")
                    if speculative
                    else "demand"
                )
                state.read_clocks.append((kind, begin, group.future.read_clock))
            if speculative:
                state.stats["sent"] += len(group.host_only)
                state.stats["gpu_prefetch"] += len(group.io_tickets) - len(
                    group.host_only
                )
                if self.detail:
                    for layer, key in group.host_only:
                        state.initial[layer]["sent"].append(state.index[key])
            elif pages:
                layer = pages[0][0]
                group.agent_row = state.rows[t.request.step, layer]
                if self.detail:
                    row = group.agent_row
                    row["ssd"] = [
                        state.index[ticket.key]
                        for _, ticket in group.io_tickets
                        if ticket.key in state.index
                    ]
                    row["cpu"] = [
                        state.index[ticket.key]
                        for _, ticket in group.h2d_tickets
                        if ticket.key in state.index
                    ]
                    if len(row["ssd"]) != len(group.io_tickets):
                        raise RuntimeError("unexpected SSD access to private tail")
            return group

        def waited(t, group, *, wait=False):
            row = getattr(group, "agent_row", None)
            if (
                not wait
                or row is None
                or group.done
                or not (group.io_tickets or group.h2d_tickets)
            ):
                return progress(t, group, wait=wait)
            kind = (
                ("mixed" if group.h2d_tickets else "ssd") if group.io_tickets else "h2d"
            )
            start = clock()
            result = progress(t, group, wait=wait)
            row["waits"] = {kind + "_wait_ns": clock() - start}
            return result

        def completed(p, window, *, gpu_only=False):
            if (
                window.completed
                or (gpu_only and window.gpu_completed)
                or window.mixed is None
            ):
                return complete(p, window, gpu_only=gpu_only)
            start = clock()
            result = complete(p, window, gpu_only=gpu_only)
            p.partial.stats["prefetch_completion_ns"] += clock() - start
            return result

        def evict(history):
            key = victim(history)
            if key is not None:
                a = self.current
                sid, p, _ = self.identities[key]
                a.evictions.append(
                    (a.layer[id(history)], sid, p, key in history.unused)
                )
            return key

        if self.score:
            DCA.forward_extend = native
        if self.detail:
            bounded_cache.LayerHistory.victim = evict
            bounded_cache.LayerHistory.gpu_evicted = gpu_event
        if self.signals:
            plan = session.plan_layer

            def recorded(s, layer, query):
                return self.current.capture.plan(plan, s, layer, query)

            session.plan_layer = recorded
        if self.rolling:
            plan = session.plan_layer

            def forecast(s, layer, query):
                active = self.current.rolling
                return (
                    active.record(plan, s, layer, query)
                    if active
                    else plan(s, layer, query)
                )

            session.plan_layer = forecast
        session.prepare_layer = observe
        transport.submit, transport.progress = submitted, waited
        prefetch._complete = completed


def sample_start(length):
    # Last complete query page strictly inside the reusable, aligned prefix.
    return ((length - 1) // 16 - 1) * 16
