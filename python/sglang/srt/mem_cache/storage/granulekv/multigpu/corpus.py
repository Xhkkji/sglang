"""One immutable g202 TP2 corpus. The shared owner holds the device lock."""

import hashlib
import json
import os
from types import SimpleNamespace

import torch

from ..config import TARGET, SERIAL
from ..persistent_prefix import LOCAL, atomic_json, sha256_file, weight_identity
from ..sparse_prefix import CommittedPrefix
from ..store import Entry

BANK = LOCAL / "qwen25-14b-tp2-loogle-v1"
INDEX = BANK / "index.json"
MODEL = "/data/xhk/models/Qwen2.5-14B-Instruct-1M"


def require(ok, message):
    if not ok:
        raise ValueError("TP2 corpus: " + message)


def load(path):
    return json.loads(path.read_text())


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":")).encode()).hexdigest()


def geometry():
    from granulekv.multigpu.g202 import PAGE_BYTES, POOL_END, POOL_FIRST, STARTS

    return dict(
        version=1,
        bdf=TARGET,
        serial=SERIAL,
        starts=list(STARTS),
        first=POOL_FIRST,
        end=POOL_END,
        page_bytes=PAGE_BYTES,
        tp=2,
        dtype="bfloat16",
        page=16,
        model=MODEL,
    )


def check_index(state, generation=None):
    record = load(INDEX)
    require(
        record["layout"] == geometry() and record["state"] == state,
        "wrong generation state or SSD geometry",
    )
    if generation is not None:
        require(record["generation"] == generation, "stale builder")
    return record


def validate_prefixes(rows):
    from granulekv.multigpu.g202 import POOL_FIRST, POOL_END

    require(len(rows) == 12 and len({x["document"] for x in rows}) == 12, "documents")
    require(sum(len(x["ids"]) // 16 for x in rows) <= POOL_END - POOL_FIRST, "capacity")
    for i, row in enumerate(rows):
        ids = row["ids"]
        require(
            row["group"] == "ABC"[i // 4]
            and 0 < len(ids) <= 32768
            and len(ids) % 16 == 0
            and all(type(t) is int and t >= 0 for t in ids)
            and row["sha256"] == fingerprint(ids),
            "token identity or group",
        )


def begin(generation, folder):
    """Called only by the exclusive owner of an explicit new build."""
    rows = load(folder / "prefixes.json")
    validate_prefixes(rows)
    BANK.mkdir(mode=0o700, exist_ok=False)
    atomic_json(BANK / "prefixes.json", rows)
    atomic_json(
        INDEX,
        dict(
            layout=geometry(),
            state="BUILDING",
            generation=generation,
            bundle=sha256_file(folder / "bundle.json"),
            prefixes=sha256_file(BANK / "prefixes.json"),
            weights=load(folder / "weights.json"),
        ),
    )


def bank_rows(index):
    require(sha256_file(BANK / "prefixes.json") == index["prefixes"], "modified tokens")
    rows = load(BANK / "prefixes.json")
    validate_prefixes(rows)
    return rows


def preflight(folder, building):
    rows = load(folder / "prefixes.json")
    validate_prefixes(rows)
    if building:
        require(not BANK.exists(), "existing corpus, never rebuild implicitly")
        weights = weight_identity(MODEL)
        atomic_json(folder / "weights.json", weights)
    else:
        index = check_index("READY")
        require(index["weights"] == weight_identity(MODEL), "weight fingerprint")
        require(
            sha256_file(folder / "bundle.json") == index["bundle"]
            and rows == bank_rows(index),
            "different workload",
        )
        for rank in range(2):
            read_manifest(index, rank)


def manifest_path(rank):
    return BANK / f"rank-{rank}.json"


def read_manifest(index, rank):
    path = manifest_path(rank)
    require(index["manifests"][rank] == sha256_file(path), "rank manifest checksum")
    info = load(path)
    require(
        info["rank"] == rank
        and info["generation"] == index["generation"]
        and len(info["documents"]) == 12,
        "rank or generation",
    )
    return info


def check_mapping(keys, slots, mapping, reverse):
    from granulekv.multigpu.g202 import POOL_FIRST, POOL_END

    for key, slot in zip(keys, slots, strict=True):
        require(
            type(slot) is int
            and POOL_FIRST <= slot < POOL_END
            and mapping.setdefault(key, slot) == slot
            and reverse.setdefault(slot, key) == key,
            "conflicting slot identity",
        )


def export(catalog, rank, generation):
    index = check_index("BUILDING", generation)
    rows = bank_rows(index)
    store = catalog.runtime.store
    require(len(catalog.records) == len(rows), "missing populated records")
    docs, mapping, reverse = [], {}, {}
    for i, row in enumerate(rows):
        identity = tuple(k.storage_key for k in catalog.keys(row["ids"]))
        record = catalog.records[identity]
        slots = store.locations(record.lease, identity)
        check_mapping(identity, slots, mapping, reverse)
        path = BANK / f"{rank}-{i}.pt"
        with path.open("xb") as stream:
            torch.save(record.summaries.cpu(), stream)
            stream.flush()
            os.fsync(stream.fileno())
        docs.append(
            dict(
                keys=list(identity),
                slots=slots,
                document=row["document"],
                payload=list(record.payload_sha256),
                summary=sha256_file(path),
            )
        )
    atomic_json(
        manifest_path(rank),
        dict(
            rank=rank,
            generation=generation,
            namespace=catalog.namespace,
            documents=docs,
        ),
    )
    return sha256_file(manifest_path(rank))


def publish(generation, checksums):
    """Publish only after both ranks verified and the builder closed both queues."""
    index = check_index("BUILDING", generation)
    index["manifests"] = checksums
    rows = bank_rows(index)
    for rank in (0, 1):
        info = read_manifest(index, rank)
        require(
            [d["document"] for d in info["documents"]] == [x["document"] for x in rows],
            "different rank documents",
        )
    index["state"] = "READY"
    atomic_json(INDEX, index)


def restore(catalog, rank):
    """Reconstruct canonical entries once. Each document pins its own reference."""
    index = check_index("READY")
    rows = bank_rows(index)
    info = read_manifest(index, rank)
    require(info["namespace"] == catalog.namespace, "model/config mismatch")
    store = catalog.runtime.store
    require(
        not store.entries and not store.leases and not catalog.records,
        "import requires an empty directory",
    )
    mapping, reverse, prepared = {}, {}, []
    for i, (row, doc) in enumerate(zip(rows, info["documents"], strict=True)):
        keys = catalog.keys(row["ids"])
        identity = tuple(k.storage_key for k in keys)
        require(
            row["document"] == doc["document"]
            and list(identity) == doc["keys"]
            and len(doc["payload"]) == 48,
            "prefix identity",
        )
        check_mapping(identity, doc["slots"], mapping, reverse)
        path = BANK / f"{rank}-{i}.pt"
        require(sha256_file(path) == doc["summary"], "summary checksum")
        summary = torch.load(path, map_location="cpu", weights_only=True)
        require(
            summary.shape == (48, len(keys), 2, 4, 128)
            and summary.dtype == torch.bfloat16,
            "summary layout",
        )
        record = CommittedPrefix(
            keys,
            len(row["ids"]),
            summary,
            tuple(doc["payload"]),
            f"corpus:{index['generation']}:{i}",
        )
        prepared.append((row, identity, record))
    with store.lock:
        require(set(reverse) <= store.excluded, "unprotected corpus slots")
        for key, slot in mapping.items():
            store.entries[key] = Entry(slot, valid=True)
        for row, identity, record in prepared:
            require(
                len(store.lookup(record.lease, identity)) == len(identity),
                "partial pin",
            )
            catalog.records[identity] = record
    return prepared


def activate(catalog, group):
    require(group in ("A", "B", "C"), "invalid group")
    rows = bank_rows(check_index("READY"))
    catalog.logical.clear()
    for row in rows:
        if row["group"] == group:
            keys = tuple(k.storage_key for k in catalog.keys(row["ids"]))
            req = SimpleNamespace(
                origin_input_ids=row["ids"], extra_key=None, cache_salt=None
            )
            catalog.logical.publish(req, catalog.records[keys])
    require(len(catalog.logical.records) == 4, "incomplete group")


def finish_build(run):
    from ..ownership import claim_device

    with claim_device():
        generation = load(run / "deployment.json")["deployment_id"]
        for name in ("owner-closed", "rank-0-closed", "rank-1-closed"):
            receipt = load(run / (name + ".json"))
            require(
                receipt["deployment_id"] == generation
                and receipt["dma_closed"]
                and not receipt.get("errors")
                and not receipt.get("failed"),
                "incomplete close",
            )
        require(load(run / "result.json")["status"] == "PASS", "failed build")
        publish(
            generation,
            [r["manifest"] for r in load(run / "corpus-export.json")["ranks"]],
        )
