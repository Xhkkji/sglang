"""Explicit TP2 experiment: causal 32K sessions on the existing Sparse store.

The native Prefill catalog stays intact. A growing version holds independent
pins on immutable pages. It is never a donor to native (dense) radix.
"""

from dataclasses import dataclass
import hashlib
import re

from sglang.srt.mem_cache.storage.granulekv.sparse_residency import PageKey


def history(tokens, prompt):
    """The emitted last token has no KV. Leave the next query nonempty."""
    n = min(len(tokens), len(prompt) - 1)
    if n < 16:
        return 0
    for i in range(n):
        if tokens[i] != prompt[i]:
            return i // 16 * 16
    return n // 16 * 16


def segments(tokens, prompt, output):
    """Only the final segment produces visible output. Never add intermediate samples."""
    if not 1 <= output <= 512 or len(prompt) + output > 32768:
        raise ValueError("outside the reviewed Agent window")
    start = history(tokens, prompt)
    if not start:
        raise ValueError("missing verified parent")
    while len(prompt) - start > 1024:
        start += 1024
        yield prompt[:start], 1, False
    yield prompt, output, True


def identity(req):
    m = re.fullmatch(r"ag-(\d+)-(\d+)-(\d+)", req.rid)
    if not m or req.cache_salt != "ag-" + m[1] or req.extra_key:
        raise ValueError("unscoped Agent request")
    return req.cache_salt, int(m[2])


class CommittedTail(PageKey):
    """Use the already verified tail alias without allocating a second SSD slot."""

    @property
    def storage_key(self):
        return self.identity


@dataclass(frozen=True)
class Version:
    number: int
    ids: tuple
    keys: tuple
    summaries: object
    hashes: tuple
    lease: str
    prompt: tuple

    @property
    def tokens(self):
        return len(self.ids)


def checksum(host, index):
    from sglang.srt.mem_cache.storage.granulekv.precision import tensor_bytes

    h = hashlib.sha256()
    for k, v in zip(host.k_buffer, host.v_buffer, strict=True):
        for buf in (k, v):
            h.update(tensor_bytes(buf[index]))
    return h.hexdigest()


class Versions:
    def __init__(self, store):
        self.store = store
        self.heads = {}
        self.events = []

    def seed(self, req, record):
        sid, number = identity(req)
        if number or sid in self.heads or not 0 < record.tokens <= 32768:
            raise ValueError("invalid initial history")
        ids = tuple(req.origin_input_ids[: record.tokens])
        if len(ids) != len(record.keys) * 16:
            raise ValueError("invalid seed alignment")
        self.heads[sid] = Version(
            0,
            ids,
            record.keys,
            record.summaries,
            (None,) * len(record.keys),
            record.lease,
            tuple(req.origin_input_ids),
        )

    def match(self, req):
        sid, number = identity(req)
        version = self.heads.get(sid)
        if version is None or version.number != number:
            return None
        if len(req.origin_input_ids) + req.sampling_params.max_new_tokens > 32768:
            return None
        # Extend selects one historical set using all Q in the segment.
        # Never reuse even its first page for a different tool observation.
        if tuple(req.origin_input_ids[: len(version.prompt)]) != version.prompt:
            return None
        prefix = history(version.ids, req.origin_input_ids)
        return (version, prefix) if prefix else None

    def stage(self, req, session):
        """Called before private tail retirement, after the confirmed forward."""
        from sglang.srt.mem_cache.storage.granulekv.sparse_tail import full_host_page

        sid, number = identity(req)
        prior = self.heads[sid]
        base = req.granulekv_sparse_prefix_len // 16
        confirmed = tuple(req.origin_input_ids) + tuple(req.output_ids[:-1])
        n = len(confirmed) // 16
        if (
            prior.number != number
            or tuple(req.origin_input_ids[: len(prior.prompt)]) != prior.prompt
            or base != history(prior.ids, req.origin_input_ids) // 16
        ):
            raise RuntimeError("parent changed before publication")
        session._persist_new_full_pages(len(confirmed))
        if n != session.persisted_pages or n < base:
            raise RuntimeError("incomplete Agent write")
        keys = list(prior.keys[:base])
        hashes = list(prior.hashes[:base])
        if n > base:
            if tuple(session.tail_tokens.tokens[: n * 16]) != confirmed[: n * 16]:
                raise RuntimeError("resolved input differs from confirmed history")
            aliases = self.store.shared_aliases[session.resources.rid]
            for p in range(base, n):
                private = session.resources.keys[p]
                canonical = aliases[private.storage_key]
                if not canonical.startswith("granulekv-tail:"):
                    raise RuntimeError("missing committed tail")
                slot = full_host_page(session, private)
                keys.append(CommittedTail(sid, canonical))
                hashes.append(checksum(session.host, slice(slot * 16, slot * 16 + 16)))
        # A version owns its own lease before the private aliases disappear.
        lease = f"agent-version:{req.rid}"
        if lease in self.store.leases:
            raise RuntimeError("duplicate version lease")
        summary = session.summaries[:, :n].detach().cpu()
        if len(self.store.lookup(lease, [k.storage_key for k in keys])) != n:
            self.store.release(lease)
            raise RuntimeError("failed to pin complete version")
        return Version(
            number + 1,
            confirmed[: 16 * n],
            tuple(keys),
            summary,
            tuple(hashes),
            lease,
            tuple(req.origin_input_ids),
        )

    def publish(self, req, version):
        sid, number = identity(req)
        old = self.heads[sid]
        if old.number != number or version.number != number + 1:
            raise RuntimeError("stale version")
        self.heads[sid] = version
        # The original native seed is pinned separately by its catalog.
        if old.number:
            self.store.release(old.lease)
        self.events.append(
            dict(
                rid=req.rid,
                version=version.number,
                history=req.granulekv_sparse_prefix_len,
                tokens=version.tokens,
                prompt=len(req.origin_input_ids),
                output=list(req.output_ids),
            )
        )

    def verify(self, sparse):
        """Read every live incremental page from SSD after a cold reset."""
        from sglang.srt.mem_cache.storage.granulekv.host_resources import host_resources

        pool = host_resources(sparse.tree)
        count = 0
        for version in self.heads.values():
            pages = [
                (k.storage_key, h)
                for k, h in zip(version.keys, version.hashes, strict=True)
                if h
            ]
            for start in range(0, len(pages), 128):
                group = pages[start : start + 128]
                indices = pool.alloc(len(group) * 16)
                if indices is None:
                    raise RuntimeError("insufficient readback space")
                catalog = sparse.prefix_catalog
                catalog.failed_staging.append(indices)
                for buf in (*sparse.host.k_buffer, *sparse.host.v_buffer):
                    buf[indices] = float("nan")
                if not all(sparse.runtime.read_host([k for k, _ in group], indices)):
                    raise RuntimeError("missing Agent page")
                sparse.runtime.drain()
                for i, (_, expected) in enumerate(group):
                    if checksum(sparse.host, indices[i * 16 : i * 16 + 16]) != expected:
                        raise RuntimeError("Agent KV byte mismatch")
                    count += 1
                pool.free(indices)
                catalog.failed_staging.pop()
        return count

    def close(self):
        for version in self.heads.values():
            if version.number:
                self.store.release(version.lease)
        self.heads.clear()


class Placement:
    def __init__(self, route):
        self.route = route

    def cpu_pages(self, layer, complement):
        return () if self.route == "LRU" else tuple(complement)

    def may_read_ssd(self, key, page):
        return False


def install(route, opts=None):
    """Opt in only in the dedicated spawned Agent experiment process."""
    import json
    from pathlib import Path

    import torch
    from sglang.srt.managers.schedule_batch import FINISH_LENGTH
    from sglang.srt.managers.scheduler import Scheduler
    from functools import partial
    from sglang.srt.mem_cache.storage.granulekv import sparse_execution
    from sglang.srt.mem_cache.storage.granulekv.multigpu import tp

    # A long GQA Extend can exceed the 128 MiB decode workspace. Keep FA2's
    # fixed 256-page split and charge the extra scratch to Agent admission.
    workspace = 512 * 1024**2
    sparse_execution.CompactAttention = partial(
        sparse_execution.CompactAttention, workspace_bytes=workspace
    )

    from agent_policy import RANKED

    study = None
    if route in RANKED or (
        opts and (opts.get("trace_access") or opts.get("measure_access"))
    ):
        from agent_access import Admission, Study

        study = Study(opts)

    class AgentResources(tp.TPSharedResources):
        def try_acquire(self, owner, **kwargs):
            lease = super().try_acquire(owner, **kwargs)
            if lease is not None and study is not None:

                def setup():
                    if study.current is not None:
                        raise RuntimeError("overlapping Agent requests")
                    study.current = Admission(
                        study,
                        lease,
                        kwargs["history_tokens"] // 16,
                        kwargs["prompt_tokens"],
                    )
                    self.partial_backing = study.current

                self.tp_context.stage("agent-admission", setup)
            return lease

        def ensure_pool(self):
            # The scheduler also polls with an empty waiting queue after reset.
            if self.gpu is None:
                super().ensure_pool()
                self.history.configure("demand" if route == "LRU" else "lru")

    # TP lifecycle callbacks use super(TPCoordinator, self) inside stage().
    # Keep that module binding intact so those callbacks reach the base class.
    cls = tp.TPCoordinator
    initialize = cls.__init__
    enable = cls.enable_shared
    capture = cls.capture_populate
    release = cls.release

    class AgentHooks:
        shared_resource_type = AgentResources

        def __init__(self, *args, **kwargs):
            initialize(self, *args, **kwargs)
            self.versions = Versions(self.runtime.store)

        def enable_shared(self):
            if hasattr(self.resources, "gpu"):
                return
            self.resources.admission.bounded_tail = 192
            self.shared_gpu_pages = self.pool.size // 16
            enable(self)
            self.resources.admission.workspace_bytes_per_request += (
                workspace - 128 * 1024**2
            )
            self.resources.partial_backing = Placement(route)

        def capture_populate(self, req):
            capture(self, req)
            if self.experiment_phase == "populate" and req.to_finish is None:

                def seed():
                    record, _ = self.prefix_catalog.logical.match(req, strict=True)
                    self.versions.seed(req, record)

                self.tp_context.stage("agent-seed", seed)
                if study is not None:
                    study.seed(
                        req, self.versions.heads[req.cache_salt], self.tp_context
                    )

        def match_request(self, req):
            return self.versions.match(req)

        def release(self, req):
            session = self.sessions.get(req.rid)
            success = (
                session is not None
                and isinstance(req.finished_reason, FINISH_LENGTH)
                and req.to_finish is None
            )
            ctx = self.tp_context
            ctx.agree("agent-finish", (req.rid, success))
            if not success:
                released = release(self, req)
                if study is not None and session is not None:
                    study.current = None
                return released
            pending = ctx.stage(
                "agent-stage", lambda: self.versions.stage(req, session)
            )
            try:
                ctx.agree(
                    "agent-commit",
                    (
                        pending.number,
                        hashlib.sha256(json.dumps(pending.ids).encode()).hexdigest(),
                        list(req.output_ids),
                    ),
                )
                released = release(self, req)
            except Exception:
                self.runtime.store.release(pending.lease)
                raise
            ctx.stage("agent-publish", lambda: self.versions.publish(req, pending))
            if study is not None:
                digest = ctx.stage(
                    "agent-feedback", lambda: study.current.finish(req, ctx)
                )
                ctx.agree("agent-selected-pages", digest)
                study.current = None
                self.resources.partial_backing = Placement(route)
            return released

    original = Scheduler.granulekv_experiment

    def control(self, action, report_path=None):
        sparse = self.tree_cache.granulekv_sparse
        if not sparse.tp_context.in_control or not report_path:
            return original(self, action, report_path)
        verify = action == "agent-verify"
        original(self, "status" if verify else action, report_path)
        path = Path(report_path)
        row = json.loads(path.read_text())
        if verify:
            if row["phase"] != "cold" or any(
                row[k + "_size"] != row[k + "_free"] for k in ("gpu", "host")
            ):
                raise RuntimeError("increment verification requires an empty cache")
            row["increment_pages"] = sparse.versions.verify(sparse)
            sparse.versions.close()
        free, total = torch.cuda.mem_get_info()
        row["cuda"] = dict(
            free=free,
            total=total,
            allocated=torch.cuda.memory_allocated(),
            reserved=torch.cuda.memory_reserved(),
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
        )
        row["versions"] = sparse.versions.events
        if getattr(sparse.resources, "history", None):
            row["history"] = sparse.resources.history.snapshot()
        path.write_text(json.dumps(row, indent=2))

    for method in (
        "__init__",
        "shared_resource_type",
        "enable_shared",
        "capture_populate",
        "match_request",
        "release",
    ):
        setattr(cls, method, getattr(AgentHooks, method))
    Scheduler.granulekv_experiment = control
