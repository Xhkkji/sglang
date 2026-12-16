"""Layer-window sparse READ plans; no allocator or driver control here."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SparseRead:
    key: str
    layer: int
    gpu_page: int | None = None
    host_page: int | None = None

    def __post_init__(self):
        if not self.key or self.layer < 0:
            raise ValueError("READ needs a valid page key and layer")
        if (self.gpu_page is None) == (self.host_page is None):
            raise ValueError("READ needs exactly one CPU/GPU destination")
        if any(x is not None and x < 0 for x in (self.gpu_page, self.host_page)):
            raise ValueError("physical page must be non-negative")


def read_descriptors(gpu, host, reads, slots, base):
    """Validate the whole plan before dispatch; interleave CPU/GPU destinations.

    Caller holds SSD lookup leases and destination tickets until completion.
    Returning descriptors is not a readiness publication.
    """
    reads, slots = tuple(reads), tuple(slots)
    if len(reads) != len(slots) or not reads:
        raise ValueError("sparse READ plan needs one leased SSD slot per entry")
    if gpu.layers != host.layers or gpu.page_size != host.page_size:
        raise ValueError("CPU/GPU layouts disagree")
    destinations = set()
    gpu_jobs, host_jobs = [], []
    for read, slot in zip(reads, slots):
        if read.layer >= gpu.layers or slot < 0:
            raise ValueError("invalid layer or SSD slot")
        use_gpu = read.gpu_page is not None
        page = read.gpu_page if use_gpu else read.host_page
        identity = (use_gpu, read.layer, page)
        if identity in destinations:
            raise ValueError("multiple READs overwrite the same destination page/layer")
        destinations.add(identity)
        layout = gpu if use_gpu else host
        indices = torch.arange(page * layout.page_size, (page + 1) * layout.page_size)
        descriptor = layout.descriptors(indices, [slot], read.layer, base, 0)
        (gpu_jobs if use_gpu else host_jobs).append(descriptor)
    result = {name: [] for name in (gpu_jobs or host_jobs)[0]}
    # Place one of each target in the first request wave when both exist.
    for i in range(max(len(gpu_jobs), len(host_jobs))):
        for jobs in (gpu_jobs, host_jobs):
            if i < len(jobs):
                for name, values in jobs[i].items():
                    result[name].extend(values)
    return result


def layer_windows(layers: int, size: int = 4):
    if layers <= 0 or size <= 0:
        raise ValueError("positive layer/window count required")
    return tuple((start, min(start + size, layers)) for start in range(0, layers, size))
