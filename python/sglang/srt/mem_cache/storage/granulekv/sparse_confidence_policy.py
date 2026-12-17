"""Optional TP1 cold placement. No query from a restore/Decode is used for ranking."""

from dataclasses import dataclass
from math import floor

import torch


@torch.no_grad()
def rank_history(query, summaries, sample_start, page_size=16):
    """Aggregate reciprocal ranks per sampled token and GQA head.

    A page must end before the first sampled query. In particular the sampled
    page itself and the final re-extended page cannot affect any score.
    """
    if (
        query.ndim != 3
        or summaries.ndim != 4
        or summaries.shape[1] != 2
        or sample_start <= 0
        or sample_start % page_size
        or len(query) != page_size
        or query.shape[-1] != summaries.shape[-1]
        or query.shape[1] % summaries.shape[2]
    ):
        raise ValueError("invalid Prefill query or K envelopes")
    n = sample_start // page_size
    if n > len(summaries):
        raise ValueError("missing historical K summaries")
    keys = summaries[:n].to(device=query.device, dtype=torch.float32)
    q = query.float().reshape(page_size, keys.shape[2], -1, keys.shape[3])
    score = torch.einsum("tkhd,pkd->tkhp", q.clamp_min(0), keys[:, 1])
    score += torch.einsum("tkhd,pkd->tkhp", q.clamp_max(0), keys[:, 0])
    if not torch.isfinite(score).all():
        raise ValueError("non-finite confidence score")
    order = score.reshape(-1, n).argsort(dim=1, descending=True, stable=True)
    ranks = torch.arange(1, n + 1, device=q.device, dtype=torch.float64).reciprocal()
    votes = torch.empty_like(order, dtype=ranks.dtype)
    votes.scatter_(1, order, ranks.expand_as(order))
    return tuple(votes.sum(dim=0).argsort(descending=True, stable=True).tolist())


@dataclass(frozen=True)
class PartialBacking:
    """Solid uses zero host coverage. Full Mix keeps its native backup path."""

    ratio: float
    rankings: tuple = ()

    def __post_init__(self):
        if not 0 <= self.ratio <= 1 or (self.ratio and not self.rankings):
            raise ValueError("invalid CPU fraction or missing ranking")

    def cpu_pages(self, layer, complement):
        count = floor(len(complement) * self.ratio)
        if not count:
            return ()
        candidates = set(complement)
        # Preserve SSD order for the same physical coalescing opportunities.
        chosen = set()
        for page in self.rankings[layer]:
            if page in candidates:
                chosen.add(page)
                if len(chosen) == count:
                    break
        if len(chosen) != count:
            raise ValueError("ranking does not cover the CPU quota")
        return tuple(p for p in complement if p in chosen)

    @staticmethod
    def may_read_ssd(key, page):
        return key.private_owner is None and page.ssd_ready
