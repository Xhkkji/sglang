"""Temporary scratch snapshot for paired model gates. Never use as a persistent bank."""

import hashlib
from types import SimpleNamespace

from semantic_index import digest, load, write


def export(sparse, root):
    import torch

    c = sparse.prefix_catalog
    rank = sparse.tp_context.rank
    ((keys, r),) = c.records.items()
    if r.tokens != 131072 or c.failed_staging or len(keys) != 8192:
        raise ValueError("incomplete pressure prefix")
    slots = c.runtime.store.locations(r.lease, keys)
    summary = root / f"summary-{rank}.pt"
    torch.save(r.summaries.cpu(), summary)
    write(
        root / f"prefix-{rank}.json",
        {
            "generation": c.runtime.connector.identity["deployment_id"],
            "rank": rank,
            "namespace": c.namespace,
            "slots": list(slots),
            "keys": keys,
            "payload": r.payload_sha256,
            "summary": digest(summary),
        },
    )


def seal(root, ids, model, native):
    from sglang.srt.mem_cache.storage.granulekv.persistent_prefix import weight_identity

    from loogle_data import token_digest

    write(
        root / "snapshot.json",
        {
            "input": token_digest(ids),
            "weights": weight_identity(model),
            "native": native["output_ids"],
            "manifests": [digest(root / f"prefix-{r}.json") for r in range(2)],
        },
    )


def check(root, ids, model):
    from sglang.srt.mem_cache.storage.granulekv.persistent_prefix import weight_identity

    from loogle_data import token_digest

    receipt = load(root / "result.json")
    snapshot = load(root / "snapshot.json")
    if not (
        receipt["status"] == "PASS"
        and receipt["dma_closed"]
        and receipt["mps_stopped"]
        and receipt["protected_prefix_untouched"]
        and snapshot["input"] == token_digest(ids)
        and snapshot["weights"] == weight_identity(model)
    ):
        raise ValueError("unsealed or mismatched build")
    return {"output_ids": snapshot["native"]}


def restore(sparse, root, ids):
    import torch
    from sglang.srt.mem_cache.storage.granulekv.sparse_prefix import CommittedPrefix
    from sglang.srt.mem_cache.storage.granulekv.store import Entry

    c = sparse.prefix_catalog
    rank = sparse.tp_context.rank
    store = c.runtime.store
    path = root / f"prefix-{rank}.json"
    summary = root / f"summary-{rank}.pt"
    desc = load(path)
    keys = c.keys(ids)
    names = tuple(k.storage_key for k in keys)
    slots = desc["slots"]
    markers = set(slots)
    if not (
        len(keys) == 8192
        and len(names) == len(markers) == len(slots)
        and tuple(desc["keys"]) == names
        and c.namespace == desc["namespace"]
        and desc["rank"] == rank
        and digest(path) == load(root / "snapshot.json")["manifests"][rank]
        and desc["generation"] == load(root / "deployment.json")["deployment_id"]
        and digest(summary) == desc["summary"]
        and len(desc["payload"]) == 48
    ):
        raise ValueError("invalid scratch identity")
    env = torch.load(summary, map_location="cpu", weights_only=True)
    if env.dtype != torch.bfloat16 or env.shape != (48, 8192, 2, 4, 128):
        raise ValueError("invalid summary geometry")
    r = CommittedPrefix(
        keys, len(ids), env, tuple(desc["payload"]), "snapshot:" + desc["generation"]
    )
    with store.lock:
        if (
            store.entries
            or store.leases
            or c.records
            or not markers.issubset(store.free)
        ):
            raise ValueError("scratch layout has changed")
        store.free[:] = [i for i in store.free if i not in markers]
        for k, slot in zip(names, slots, strict=True):
            store.entries[k] = Entry(slot, valid=True)
        if len(store.lookup(r.lease, names)) != len(names):
            raise ValueError("incomplete scratch lease")
        c.records[names] = r
    # Publication to the matcher is delayed until both ranks verify the SSD.
    return r


def publish(c, ids):
    (record,) = c.records.values()
    c.logical.publish(
        SimpleNamespace(origin_input_ids=ids, extra_key=None, cache_salt=None), record
    )


def verify(c):
    """Preserve SHA256(all K || all V), using bounded staging in two passes."""
    from sglang.srt.mem_cache.storage.granulekv.host_resources import host_resources
    from sglang.srt.mem_cache.storage.granulekv.precision import tensor_bytes

    if c.failed_staging:
        raise RuntimeError("outstanding staging")
    h = host_resources(c.cache)
    checked = 0
    for keys, record in c.records.items():
        size = min(1024, h.available_size() // 16, len(keys))
        if not size:
            raise RuntimeError("no readback staging")
        indices = h.alloc(size * 16)
        c.failed_staging.append(indices)
        digests = [hashlib.sha256() for _ in record.payload_sha256]
        for buffers in (h.pool.k_buffer, h.pool.v_buffer):
            for start in range(0, len(keys), size):
                batch = keys[start : start + size]
                idx = indices[: len(batch) * 16]
                found = c.runtime.read_host(batch, idx)
                if len(found) != len(batch) or not all(found):
                    raise RuntimeError("incomplete scratch readback")
                for l, d in enumerate(digests):
                    d.update(tensor_bytes(buffers[l][idx]))
        if tuple(d.hexdigest() for d in digests) != record.payload_sha256:
            raise RuntimeError("scratch payload changed; rebuild before use")
        c.runtime.drain()
        h.free(indices)
        c.failed_staging.pop()
        checked += len(keys)
    return checked
