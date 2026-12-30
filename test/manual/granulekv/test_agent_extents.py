"""TP2 Agent pool selection and virtual capacity, no GPU or real SSD needed."""

from dataclasses import asdict
import hashlib
import json

import pytest

from granulekv.multigpu import g202_extents as ext
from granulekv.multigpu.g202 import PAGE_BYTES, PREFIX, g202_leases, write_range
from sglang.srt.mem_cache.storage.granulekv.multigpu import deployment
from sglang.srt.mem_cache.storage.granulekv.runtime import outside_writable_slots
from agent_run import bound


def test_agent_capacity_and_identity(monkeypatch, tmp_path):
    ids = ("GPU-a", "GPU-b")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", ",".join(ids))
    monkeypatch.setattr(deployment, "registry", lambda: dict(
        state="READY", start=PREFIX[0], end=PREFIX[1], config={}, directory=str(tmp_path),
        manifest_sha256="test"))
    monkeypatch.setattr(deployment, "load_config", dict)
    monkeypatch.setattr(deployment, "sha256_file", lambda _: "test")
    table = tmp_path / "table"
    table.write_text(json.dumps([(1026 << 30) + i * ext.EXTENT for i in range(326)]))
    monkeypatch.setattr(ext, "MANIFEST", table)
    monkeypatch.setattr(ext, "DIGEST", hashlib.sha256(table.read_bytes()).hexdigest())
    path = tmp_path / "deployment"
    data = dict(version=2, bdf=deployment.TARGET, serial=deployment.SERIAL,
                tp_size=2, deployment_id="1"*32, map_sha256=ext.DIGEST,
                ssd_pool=ext.POOL, ranks=list(map(asdict, ext.mapped_leases(ids))))
    path.write_text(json.dumps(data))
    _, leases = deployment.read_deployment(path)
    traces = [[[42]*30000]*2]*48
    for lease in leases:
        assert deployment.identity(data, lease)["map_sha256"] == ext.DIGEST
        cfg = dict(ssd_offset=lease.offset, ssd_bytes=lease.length)
        assert not outside_writable_slots(cfg, PAGE_BYTES, 166912, write_range(lease))
        assert bound(traces, 32, lease.length) == 192 + 48 * 1877
    with pytest.raises(ValueError, match="scratch"):
        bound(traces, 32, write_range(g202_leases(ids)[0])[1])
    table.write_text("[]")
    with pytest.raises(ValueError, match="extent table"):
        deployment.read_deployment(path)
    path.write_text(json.dumps(dict(data, version=1)))
    with pytest.raises(ValueError):
        deployment.read_deployment(path)
