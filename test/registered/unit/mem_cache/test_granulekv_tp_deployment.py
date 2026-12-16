"""CPU only. Validate TP2 expansion without reading or writing an SSD."""
from dataclasses import asdict
import json
import pytest

from sglang.srt.mem_cache.storage.granulekv.multigpu import deployment
from sglang.srt.mem_cache.storage.granulekv.persistent_prefix import excluded_slots
from sglang.srt.mem_cache.storage.granulekv.sparse_store import SparseBlockStore


def test_tp2_protected_expansion(tmp_path, monkeypatch):
    from granulekv.multigpu.g202 import g202_leases

    gpu = ("GPU-a", "GPU-b")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(gpu))
    cfg = dict(bdf=deployment.TARGET, serial=deployment.SERIAL,
               ssd_offset=4096, ssd_bytes=42 * 1024**3)
    monkeypatch.setattr(deployment, "load_config", lambda: cfg)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    record = dict(state="READY", start=4096, end=15032389632, config=cfg,
                  directory=str(tmp_path), manifest_sha256=deployment.sha256_file(manifest))
    monkeypatch.setattr(deployment, "registry", lambda: record)
    data = dict(version=1, tp_size=2, deployment_id="a"*32,
                bdf=cfg["bdf"], serial=cfg["serial"],
                ranks=[asdict(x) for x in g202_leases(gpu)])
    path = tmp_path / "deployment.json"
    path.write_text(json.dumps(data))
    _, leases = deployment.read_deployment(path)
    page = 48 * 2 * 16384
    for lease in leases:
        store = SparseBlockStore(lease.length // page)
        store.exclude(excluded_slots(dict(ssd_offset=lease.offset), page, store.capacity, record))
        assert store.capacity == 38229 and not store.excluded
        assert store.claim("full", range(store.capacity))
        assert not store.claim("overflow", [store.capacity])
        assert store.claims["full"][store.capacity-1] == store.capacity-1
        store.retire("full", quiescent=True)
        assert len(store.free) == store.capacity
    for changes in (dict(state="BUILDING"), dict(end=record["end"]+4096),
                    dict(config={}), dict(manifest_sha256="invalid")):
        monkeypatch.setattr(deployment, "registry", lambda: dict(record, **changes))
        with pytest.raises(ValueError, match="protected prefix"):
            deployment.read_deployment(path)
    monkeypatch.setattr(deployment, "registry", lambda: record)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(reversed(gpu)))
    with pytest.raises(ValueError, match="UUID"):
        deployment.read_deployment(path)
    path.write_text(json.dumps(dict(data, serial="unknown")))
    with pytest.raises(ValueError, match="deployment"):
        deployment.read_deployment(path)
