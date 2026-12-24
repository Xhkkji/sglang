"""Fixed-shape and dynamic HTTP diagnostics. Never enable for timing."""

import hashlib
import json
import os


def install(experiment):
    import torch
    from sglang.srt.layers.sampler import Sampler
    from sglang.srt.mem_cache.storage.granulekv.sparse_session import SparseSession

    dynamic = bool(os.getenv("GKV_LIMIT_DIAG"))
    if dynamic:
        from sglang.srt.managers.scheduler import Scheduler

        run = Scheduler.run_batch
        if os.getenv("GKV_LIMIT_MATCH"):
            from residual_numeric import match_admissions

            match_admissions(experiment)

        def batch_run(self, batch, *args, **kwargs):
            if getattr(experiment, "state", {}).get("check"):
                experiment.state["forwards"] = experiment.state.get("forwards", 0) + 1
                record(
                    {
                        "batch": [r.rid for r in batch.reqs],
                        "mode": str(batch.forward_mode),
                    }
                )
            return run(self, batch, *args, **kwargs)

        Scheduler.run_batch = batch_run
    finish = SparseSession.finish_layer
    sample = Sampler.forward

    def record(event):
        name = experiment.state["label" if dynamic else "name"]
        path = experiment.root / f"numeric-{name}-{experiment.rank}.jsonl"
        with path.open("a") as f:
            print(json.dumps(event), file=f)

    def layer(session, prepared, output):
        view = prepared.view
        l = prepared.layer
        step = prepared.step
        if dynamic and step <= 32:
            pages = session.resources.gpu.ledgers[l].pages
            record(
                dict(
                    rid=prepared.request.owner.request,
                    step=step,
                    layer=l,
                    generation=prepared.request.owner.generation,
                    epochs=hashlib.sha256(
                        str(
                            [
                                pages[prepared.page_keys[p]].epoch
                                for p in view.logical_pages
                            ]
                        ).encode()
                    ).hexdigest(),
                    mask=hashlib.sha256(str(view.logical_pages).encode()).hexdigest(),
                    sources=[prepared.gpu_hits, prepared.cpu_reads, prepared.ssd_reads],
                )
            )
        if step <= 32 and l in (0, session.state.layers // 2, session.state.layers - 1):
            # Read the logical order before finish_layer releases the reservation.
            k, v = session.pool.get_kv_buffer(l)
            slots = torch.tensor(view.physical_pages, device=k.device)
            positions = (
                slots[:, None] * 16 + torch.arange(16, device=k.device)
            ).flatten()
            block = positions[: (len(slots) - 1) * 16 + view.last_page_len]
            digest = hashlib.sha256()
            for buf in (k, v):
                digest.update(
                    buf[block].contiguous().view(torch.uint8).cpu().numpy().tobytes()
                )
            record(
                {
                    **({"rid": prepared.request.owner.request} if dynamic else {}),
                    "step": step,
                    "attention": hashlib.sha256(
                        output.contiguous().view(torch.uint8).cpu().numpy().tobytes()
                    ).hexdigest()
                    if dynamic or os.getenv("GKV_FIXED_PAIR") == "1"
                    else None,
                    "layer": l,
                    "kv": digest.hexdigest(),
                    "selection": hashlib.sha256(
                        str(view.logical_pages).encode()
                    ).hexdigest(),
                }
            )
        return finish(session, prepared, output)

    def logits(sampler, logits_output, *args, **kwargs):
        if getattr(experiment, "state", {}).get("check"):
            scores, ids = logits_output.next_token_logits.topk(5, dim=-1)
            record({"ids": ids.cpu().tolist(), "logits": scores.float().cpu().tolist()})
        return sample(sampler, logits_output, *args, **kwargs)

    SparseSession.finish_layer = layer
    Sampler.forward = logits


def compare(directory, arms, count=2):
    def events(name, rank):
        path = directory / f"numeric-{name}-{rank}.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        kv = [r for r in rows if "kv" in r]
        top = [r for r in rows if "logits" in r]
        if len(kv) != count * 32 * 3 or sum(len(r["ids"]) for r in top) < count * 32:
            raise ValueError("incomplete diagnostics")
        return kv, top

    result = {}
    for rank in range(2):
        base = events("full", rank)
        for arm in arms:
            trial = events(arm, rank)
            for kind, a, b in zip(("kv", "logits"), base, trial, strict=True):
                first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
                if first is None and len(a) != len(b):
                    first = min(len(a), len(b))
                result[f"{arm}-{rank}-{kind}"] = {
                    "count": len(b),
                    "first_difference": first,
                }
    return result
