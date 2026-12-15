"""Shared TP1/TP2 registered-region read planner. Only the caller owns sparse page tickets and SSD leases."""

import logging
from dataclasses import dataclass

import numpy as np

# TP2 paired 128K gate: automatic K/V pairing by default, four layers by opt-in.
DEFAULT_MODE = "32"
AUTO_KIB = 128
CAPABILITY = "readv_16k_v1"


def select_mode(requested, capabilities):
    mode = DEFAULT_MODE if requested is None else requested
    if mode not in ("16", "32", "64", "auto"):
        raise ValueError("IO mode must be 16, 32, 64 or auto")
    if mode == "16":
        return 16
    if CAPABILITY not in capabilities:
        if requested is not None:
            raise RuntimeError(
                "explicit multi-segment read requires daemon readv_16k_v1"
            )
        logging.getLogger(__name__).warning(
            "Daemon lacks readv, retaining original segment reads"
        )
        return 16
    return AUTO_KIB if mode == "auto" else int(mode)


@dataclass(frozen=True)
class PlannedRead:
    vector: object
    gpu_bytes: int
    host_bytes: int

    def record(self, stats):
        stats["gpu_read_bytes"] += self.gpu_bytes
        stats["cpu_read_bytes"] += self.host_bytes
        stats["readv_commands"] = stats.get("readv_commands", 0) + len(self.vector.ends)
        stats["readv_segments"] = stats.get("readv_segments", 0) + len(self.vector.ids)


def plan(gpu, host, reads, slots, base, capacity, limit):
    """Build two flat segment columns per page directly from the registered layout.

    No per-page torch allocation or intermediate legacy dictionaries. Unsupported
    layouts retain the exact old builder. Invalid plans must fail before enqueue.
    """
    from granulekv.readv import UNIT, coalesce
    from .sparse_io import read_descriptors

    if (
        not reads
        or len(slots) != len(reads)
        or gpu.layers != host.layers
        or gpu.page_size != host.page_size
        or gpu.page_bytes != host.page_bytes
    ):
        raise ValueError("inconsistent sparse layouts or lease count")
    table = []
    for layout in (host, gpu):
        for layer in layout.regions:
            if len(layer) != 2:
                return read_descriptors(gpu, host, reads, slots, base)
            for region, offset, stride, size, rows in layer:
                if size != UNIT or stride * layout.page_size != UNIT:
                    return read_descriptors(gpu, host, reads, slots, base)
                table.append((region.region_id, offset, region.size, rows))
    if gpu.page_bytes != gpu.layers * 2 * UNIT:
        raise ValueError("invalid KV page geometry")
    # Mirror the old first-wave GPU/host interleave before slot clustering.
    direct, cpu = [], []
    seen = set()
    for read, slot in zip(reads, slots, strict=True):
        device = read.gpu_page is not None
        page = read.gpu_page if device else read.host_page
        key = (device, read.layer, page)
        if (
            key in seen
            or not 0 <= read.layer < gpu.layers
            or page < 0
            or not 0 <= slot < capacity // gpu.page_bytes
        ):
            raise ValueError(
                "duplicate destination, invalid layer or unleased SSD slot"
            )
        seen.add(key)
        (direct if device else cpu).append((slot, read.layer, page, device))
    n = min(len(direct), len(cpu))
    rows = np.empty((len(reads), 4), dtype=np.int64)
    if n:
        rows[: 2 * n : 2], rows[1 : 2 * n : 2] = direct[:n], cpu[:n]
    if len(reads) > 2 * n:
        rows[2 * n :] = direct[n:] or cpu[n:]
    slot, layer, page, device = rows.T
    parts = (layer * 2)[:, None] + np.arange(2)
    indices = parts + (device * gpu.layers * 2)[:, None]
    rid, start, length, count = np.asarray(table, dtype=np.int64)[indices.ravel()].T
    pages = np.repeat(page, 2)
    if (pages >= count // gpu.page_size).any():
        raise ValueError("destination page outside tensor")
    off = start + pages * UNIT
    if (off < 0).any() or (off > length - UNIT).any():
        raise ValueError("destination outside registration")
    addresses = (base + slot * gpu.page_bytes)[:, None] + parts * UNIT
    vector = coalesce(
        addresses.ravel(),
        rid,
        off,
        np.repeat(device.astype(bool), 2),
        base,
        gpu.page_bytes,
        limit,
    )
    return PlannedRead(vector, len(direct) * 2 * UNIT, len(cpu) * 2 * UNIT)
