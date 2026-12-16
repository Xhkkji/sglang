"""Test-only byte oracle for the actual version written to each SSD slot."""

import hashlib

import torch


def page_digests(pool, indices, page_size):
    """Hash logical K/V rows independently of the I/O descriptor address mapper."""
    assert len(indices) % page_size == 0
    hashes = [hashlib.sha256() for _ in range(len(indices) // page_size)]
    for k, v in zip(pool.k_buffer, pool.v_buffer):
        for tensor in (k, v):
            rows = tensor[indices].detach().cpu().contiguous()
            for digest, page in zip(hashes, rows.split(page_size)):
                digest.update(page.view(torch.uint8).numpy().tobytes())
    return [digest.hexdigest() for digest in hashes]


class WriteAudit:
    def __init__(self):
        self.sources = {}
        self.gpu_checked = set()

    def publish(self, generation, keys, slots, digests):
        assert len(keys) == len(slots) == len(digests)
        for key, slot, digest in zip(keys, slots, digests):
            identity = (generation, key, slot)
            self.sources[identity] = digest
            # A rewrite (even to the same slot) needs a fresh GPU-source check.
            self.gpu_checked.discard(identity)

    def verify(self, generation, keys, slots, readback, gpu):
        assert len(keys) == len(slots) == len(readback) == len(gpu)
        newly_checked = []
        for key, slot, disk_digest, gpu_digest in zip(keys, slots, readback, gpu):
            identity = (generation, key, slot)
            assert identity in self.sources, ("Missing write-source oracle", identity)
            expected = self.sources[identity]
            assert disk_digest == expected, ("SSD differs from write source", identity)
            if identity not in self.gpu_checked:
                assert gpu_digest == expected, ("D2H source differs from GPU", identity)
                newly_checked.append(identity)
        self.gpu_checked.update(newly_checked)
        return len(newly_checked)
