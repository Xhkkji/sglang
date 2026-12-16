"""g202 TP1 LooGLE pool. The connector holds the same lock as the TP2 owner."""

import os
from pathlib import Path

import torch

from .config import TARGET, SERIAL
from .loogle_corpus import Corpus, require
from .persistent_prefix import LOCAL

MODEL = os.environ.get("GKV_MODEL_7B", str(Path(__file__).resolve().parents[7] / "models/Qwen2.5-7B-Instruct"))
PAGE_BYTES = 28 * 2 * 16384


def pool():
    from granulekv.multigpu.g202 import TP1_BANK, TP1_RANGE

    first, rem = divmod(TP1_BANK[0] - TP1_RANGE[0], PAGE_BYTES)
    count, tail = divmod(TP1_BANK[1], PAGE_BYTES)
    require(rem == tail == 0 and count == 16384, "invalid TP1 bank geometry")
    layout = dict(
        version=1,
        bdf=TARGET,
        serial=SERIAL,
        starts=[TP1_RANGE[0]],
        first=first,
        end=first + count,
        page_bytes=PAGE_BYTES,
        tp=1,
        dtype="float16",
        page=16,
        model=MODEL,
        attention="flashinfer",
    )
    return Corpus(LOCAL / "qwen25-7b-tp1-loogle-v1", layout, 28, torch.float16)


def begin_build():
    require(os.environ.get("GKV_TP1_TASK") == "loogle-build", "not a dedicated builder")
    pool().begin(os.environ["GKV_TP1_BANK_BUILD"], Path(os.environ["GKV_TP1_DATA"]))


def activate(catalog, group):
    """Keep all leases, but expose only the current group's committed records."""
    require(group in ("A", "B", "C"), "unrecognized TP1 group")
    bank = pool()
    rows = bank.bank_rows(bank.check_index("READY"))
    keys = {
        tuple(k.storage_key for k in catalog.keys(row["ids"]))
        for row in rows
        if row["group"] == group
    }
    require(len(keys) == 4 and keys <= catalog.records.keys(), "unavailable TP1 group")
    catalog.active_records = keys
