"""TP2 layout and DCA activation for the immutable g202 corpus."""

import os
from types import SimpleNamespace
import torch
from ..config import TARGET, SERIAL
from ..persistent_prefix import LOCAL
from ..loogle_corpus import (
    Corpus,
    fingerprint as fingerprint,
    load as load,
    require as require,
)

BANK = LOCAL / "qwen25-14b-tp2-loogle-v1"
INDEX = BANK / "index.json"
MODEL = os.getenv("GKV_MODEL_14B", "/data/xhk/models/Qwen2.5-14B-Instruct-1M")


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


def _pool():
    return Corpus(BANK, geometry(), 48, torch.bfloat16)


def check_index(state, generation=None):
    return _pool().check_index(state, generation)


def validate_prefixes(rows):
    return _pool().validate_prefixes(rows)


def begin(generation, folder):
    return _pool().begin(generation, folder)


def bank_rows(index):
    return _pool().bank_rows(index)


def preflight(folder, building):
    return _pool().preflight(folder, building)


def manifest_path(rank):
    return _pool().manifest_path(rank)


def read_manifest(index, rank):
    return _pool().read_manifest(index, rank)


def check_mapping(keys, slots, mapping, reverse):
    return _pool().check_mapping(keys, slots, mapping, reverse)


def export(catalog, rank, generation):
    return _pool().export(catalog, rank, generation)


def publish(generation, checksums):
    return _pool().publish(generation, checksums)


def restore(catalog, rank):
    return _pool().restore(catalog, rank)


def activate(catalog, group):
    entire = group == "all" and bool(os.getenv("GKV_LIMIT_HTTP")) and os.getenv("GKV_SEMANTIC") == "http"
    require(entire or group in ("A", "B", "C"), "invalid group")
    rows = bank_rows(check_index("READY"))
    catalog.logical.clear()
    for row in rows:
        if entire or row["group"] == group:
            keys = tuple(k.storage_key for k in catalog.keys(row["ids"]))
            req = SimpleNamespace(
                origin_input_ids=row["ids"], extra_key=None, cache_salt=None
            )
            catalog.logical.publish(req, catalog.records[keys])
    require(len(catalog.logical.records) == (12 if entire else 4), "incomplete group")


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
