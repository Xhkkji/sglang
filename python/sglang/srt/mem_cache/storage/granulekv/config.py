"""Host deployment facts, separate from the single backend selector."""

import json
import os
from pathlib import Path

TARGET = "0000:49:00.0"
SERIAL = "PHAO235601Q31P9EGN"
FORBIDDEN = ("0000:c9:00.0", "0000:cb:00.0", "0000:cc:00.0")


def load_config():
    path = Path(
        os.environ.get(
            "SGLANG_GRANULEKV_CONFIG", "/home/xhk/llm-inference/granulekv-local.json"
        )
    )
    cfg = json.loads(path.read_text())
    if cfg.get("bdf") != TARGET or cfg.get("serial") != SERIAL:
        raise ValueError("This deployment permits only the reviewed g202 SSD")
    offset, length = cfg.get("ssd_offset"), cfg.get("ssd_bytes")
    if (
        type(offset) is not int
        or type(length) is not int
        or offset < 0
        or length <= 0
        or offset % 4096
        or length % 4096
    ):
        raise ValueError(
            "An explicitly assigned 4KiB-aligned writable SSD range is required"
        )
    if offset + length > 1920383410176:
        raise ValueError("Assigned SSD range exceeds the reviewed namespace")
    return cfg


def verify_bound_device(cfg):
    pci = Path("/sys/bus/pci/devices")
    for bdf in FORBIDDEN:
        if (pci / bdf / "driver").resolve().name != "nvme":
            raise RuntimeError(f"Protected SSD driver changed: {bdf}")
    if (pci / TARGET / "driver").resolve().name != "libnvm helper":
        raise RuntimeError(
            "Assigned SSD is not bound to BaM; use the reviewed single-device helper"
        )
    if Path("/sys/module/libnvm/parameters/allowed_bdf").read_text().strip() != TARGET:
        raise RuntimeError("BaM device allowlist differs")
    nodes = [
        p
        for p in Path("/sys/class/libnvm helper").glob("libnvm*")
        if p.resolve().is_relative_to((pci / TARGET).resolve())
    ]
    if len(nodes) != 1 or nodes[0].name != "libnvm0":
        raise RuntimeError("Expected the selected PCI device to own /dev/libnvm0")
