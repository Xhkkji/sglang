"""The Dense oracle must catch corruption without comparing different forwards."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

spec = importlib.util.spec_from_file_location(
    "granulekv_write_audit",
    Path(__file__).resolve().parents[3] / "manual/granulekv/write_audit.py",
)
audit_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_module)
WriteAudit = audit_module.WriteAudit


def test_old_version_uses_original_source_but_still_rejects_disk_corruption():
    audit = WriteAudit()
    audit.publish(0, ["prefix"], [3], ["original"])
    assert audit.verify(0, ["prefix"], [3], ["original"], ["original"]) == 1
    assert audit.verify(0, ["prefix"], [3], ["original"], ["recomputed"]) == 0
    with pytest.raises(AssertionError, match="SSD differs"):
        audit.verify(0, ["prefix"], [3], ["corrupt"], ["recomputed"])


def test_first_write_rejects_stale_d2h_and_does_not_accept_failed_validation():
    audit = WriteAudit()
    audit.publish(0, ["prefix"], [3], ["stale"])
    for _ in range(2):
        with pytest.raises(AssertionError, match="D2H source"):
            audit.verify(0, ["prefix"], [3], ["stale"], ["finished-forward"])
    assert not audit.gpu_checked


def test_new_generation_slot_and_rewrite_need_fresh_evidence():
    audit = WriteAudit()
    audit.publish(0, ["prefix"], [3], ["old"])
    audit.verify(0, ["prefix"], [3], ["old"], ["old"])
    for generation, slot in ((1, 3), (0, 4)):
        with pytest.raises(AssertionError, match="Missing write-source"):
            audit.verify(generation, ["prefix"], [slot], ["old"], ["old"])
    audit.publish(0, ["prefix"], [3], ["new"])
    with pytest.raises(AssertionError, match="D2H source"):
        audit.verify(0, ["prefix"], [3], ["new"], ["old"])


def test_digest_tracks_page_order_all_layers_and_k_v_bytes():
    pool = SimpleNamespace(
        k_buffer=[
            torch.arange(32, dtype=torch.float16).reshape(8, 4) for _ in range(2)
        ],
        v_buffer=[torch.zeros(8, 4, dtype=torch.float16) for _ in range(2)],
    )
    indices = torch.arange(8)
    before = audit_module.page_digests(pool, indices, 4)
    assert audit_module.page_digests(pool, indices.roll(4), 4) == before[::-1]
    pool.v_buffer[1][7, 3] = 1
    after = audit_module.page_digests(pool, indices, 4)
    assert before[0] == after[0] and before[1] != after[1]
