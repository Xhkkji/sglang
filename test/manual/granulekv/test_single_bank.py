import json
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
import torch

from sglang.srt.mem_cache.storage.granulekv import loogle_tp1
from sglang.srt.mem_cache.storage.granulekv.loogle_corpus import fingerprint
from sglang.srt.mem_cache.storage.granulekv.sparse_store import SparseBlockStore
from sglang.srt.mem_cache.storage.granulekv.sparse_prefix import (
    CommittedPrefix,
    SparsePrefixCatalog,
)


def test_tp1_bank(monkeypatch, tmp_path):
    bank = replace(loogle_tp1.pool(), bank=tmp_path / "bank")
    monkeypatch.setattr(loogle_tp1, "pool", lambda: bank)
    rows = []
    for i in range(12):
        ids = [1] * 16 + [i + 3] * 16
        rows.append(
            dict(ids=ids, document=str(i), group="ABC"[i // 4], sha256=fingerprint(ids))
        )
    for name, obj in (("prefixes", rows), ("bundle", {}), ("weights", {})):
        (tmp_path / (name + ".json")).write_text(json.dumps(obj))
    bank.begin("gen", tmp_path)
    with pytest.raises(FileExistsError):
        bank.begin("gen", tmp_path)
    with pytest.raises(ValueError):
        bank.check_index("READY")

    def catalog(building):
        store = SparseBlockStore(49152)
        store.exclude(
            set(range(16384)) | set(range(32768, 49152)) if building else range(32768)
        )
        return SparsePrefixCatalog(None, NS(store=store, drain=lambda: None), "model")

    cat = catalog(True)
    store = cat.runtime.store
    for i, row in enumerate(rows):
        keys = cat.keys(row["ids"])
        ids = tuple(k.storage_key for k in keys)
        store.commit(store.reserve(ids), True)
        store.lookup(str(i), ids)
        cat.records[ids] = CommittedPrefix(
            keys,
            32,
            torch.zeros((28, 2, 2, 4, 128), dtype=torch.float16),
            ("h",) * 28,
            str(i),
        )
    digest = bank.export(cat, 0, "gen")
    with pytest.raises(ValueError):
        bank.publish("gen", [])
    bank.publish("gen", [digest])
    cat = catalog(False)
    bank.restore(cat, 0)
    assert len(cat.runtime.store.entries) == 13
    assert min(cat.runtime.store.free) == 32768
    for group in "ABC":
        loogle_tp1.activate(cat, group)
        assert len(cat.active_records) == 4 and len(cat.records) == 12
    cat.reset()
    cat.runtime.store.reset()
    assert min(cat.runtime.store.free) == 32768
    (bank.bank / "0-0.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="checksum"):
        bank.restore(catalog(False), 0)
