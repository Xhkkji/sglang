import json
from types import SimpleNamespace as NS
import pytest
import torch
from granulekv.multigpu.g202 import POOL_END, POOL_FIRST
from sglang.srt.mem_cache.storage.granulekv.multigpu import corpus
from sglang.srt.mem_cache.storage.granulekv.multigpu.radix import TPPrefixCatalog
from sglang.srt.mem_cache.storage.granulekv.sparse_store import SparseBlockStore
from sglang.srt.mem_cache.storage.granulekv.sparse_prefix import CommittedPrefix
from loogle_data import prefix


def test_mapping():
    assert prefix([[1] * 48, [1] * 48]) == [1] * 32
    assert prefix([[1] * 48, [1] * 17 + [2]]) == [1] * 16
    for address in [POOL_FIRST - 1, POOL_END]:
        with pytest.raises(ValueError):
            corpus.check_mapping(["key"], [address], {}, {})
    with pytest.raises(ValueError):
        corpus.check_mapping(["a", "b"], [POOL_FIRST] * 2, {}, {})


def test_roundtrip(monkeypatch, tmp_path):
    bank = tmp_path / "test"
    monkeypatch.setattr(corpus, "BANK", bank)
    monkeypatch.setattr(corpus, "INDEX", bank / "index.json")
    rows = []
    for i in range(12):
        ids = [1] * 16 + [i + 3] * 16
        rows.append(
            dict(
                ids=ids,
                document=str(i),
                group="ABC"[i // 4],
                sha256=corpus.fingerprint(ids),
            )
        )
    for name, obj in (("prefixes", rows), ("bundle", {}), ("weights", {})):
        (tmp_path / (name + ".json")).write_text(json.dumps(obj))
    corpus.begin("gen", tmp_path)
    with pytest.raises(FileExistsError):
        corpus.begin("gen", tmp_path)
    with pytest.raises(ValueError):
        corpus.check_index("READY")

    def catalog(building):
        store = SparseBlockStore(POOL_END)
        store.exclude(range(POOL_FIRST) if building else range(POOL_FIRST, POOL_END))
        return TPPrefixCatalog(None, NS(store=store, drain=lambda: None), "model")

    digests = []
    for rank in (0, 1):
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
                torch.zeros((48, 2, 2, 4, 128), dtype=torch.bfloat16),
                ("h",) * 48,
                str(i),
            )
        digests.append(corpus.export(cat, rank, "gen"))
    with pytest.raises(ValueError):
        corpus.publish("gen", digests[::-1])
    corpus.publish("gen", digests)
    cat = catalog(False)
    corpus.restore(cat, 0)
    assert len(cat.runtime.store.entries) == 13
    assert len(cat.runtime.store.free) == POOL_FIRST
    for group in "ABC":
        corpus.activate(cat, group)
        assert len(cat.logical.records) == 4
    cat.reset()
    cat.runtime.store.reset()
    assert max(cat.runtime.store.free) < POOL_FIRST
    (bank / "0-0.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        corpus.restore(catalog(False), 0)
