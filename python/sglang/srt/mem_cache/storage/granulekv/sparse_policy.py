"""GPU_CPU selection semantics, independent of allocation and I/O.

Port of the single-query min/max-envelope selector in vllm-granulekv
82816c75, vllm/granulekv/sparse_policy/solidattention.py (Apache-2.0).
Each query head selects a budget; Attention consumes the sorted union.
This is SolidAttention-style selection, not a claim of paper equivalence.
"""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SparseConfig:
    page_size: int = 16
    budget: int = 32
    initial_pages: int = 2
    recent_pages: int = 2
    window_layers: int = 4
    lead_windows: int = 1

    def __post_init__(self):
        if min(self.page_size, self.budget, self.window_layers) <= 0:
            raise ValueError("page size, budget and window must be positive")
        if min(self.initial_pages, self.recent_pages, self.lead_windows) < 0:
            raise ValueError("fixed pages and lead must be non-negative")

    def working_set_bound(self, query_heads: int) -> int:
        if query_heads <= 0:
            raise ValueError("query head count must be positive")
        # One single-query partial/current page is always present.
        return query_heads * self.budget + self.initial_pages + self.recent_pages + 1


@dataclass(frozen=True)
class Selection:
    # Historical pages that must be restored; excludes a newly opened page.
    history: tuple[int, ...]
    # History plus the page receiving this query's K/V, in logical order.
    attention: tuple[int, ...]
    history_tokens: int

    def __post_init__(self):
        if self.history_tokens < 0 or not self.attention:
            raise ValueError("invalid single-query selection")
        for indices in (self.history, self.attention):
            if any(i < 0 for i in indices) or tuple(sorted(set(indices))) != indices:
                raise ValueError("logical pages must be sorted, unique and non-negative")
        if not set(self.history).issubset(self.attention):
            raise ValueError("historical pages must be consumed by Attention")


def page_envelopes(keys: torch.Tensor, page_size: int = 16) -> torch.Tensor:
    """Seal complete NHD K pages as [page, min/max, kv_head, dimension].

    The caller must hold the page's generation/owner until this operation's
    completion event. A partial page is intentionally not sealed.
    """
    if keys.ndim != 3 or page_size <= 0 or min(keys.shape[1:]) <= 0:
        raise ValueError("expected NHD keys and a positive page size")
    pages = keys.shape[0] // page_size
    shaped = keys[: pages * page_size].detach().reshape(
        pages, page_size, *keys.shape[1:]
    )
    return torch.stack((shaped.amin(dim=1), shaped.amax(dim=1)), dim=1)


class SparseSelector:
    def __init__(self, config: SparseConfig = SparseConfig()):
        self.config = config

    def select(
        self, query: torch.Tensor, representatives: torch.Tensor, history_tokens: int
    ) -> Selection:
        """Select for one query; the control-plane wait is the explicit .tolist().

        Representatives must cover every complete historical page, including
        newly completed private pages. Missing metadata is an error, never a
        reason to silently revert to dense or a tail-only selector.
        """
        cfg = self.config
        if history_tokens < 0 or query.ndim != 2 or min(query.shape) <= 0:
            raise ValueError("expected [query_heads, head_dim] and valid history")
        complete, partial = divmod(history_tokens, cfg.page_size)
        if (
            representatives.ndim != 4
            or representatives.shape[0] != complete
            or representatives.shape[1] != 2
            or representatives.shape[2] <= 0
            or representatives.shape[3] != query.shape[1]
            or query.shape[0] % representatives.shape[2]
            or query.device != representatives.device
            or query.dtype != representatives.dtype
        ):
            raise ValueError("complete history metadata / GQA shape / device mismatch")
        initial_end = min(cfg.initial_pages, complete)
        recent_start = max(initial_end, complete - cfg.recent_pages)
        selected = torch.zeros(complete, dtype=torch.bool, device=query.device)
        selected[:initial_end] = True
        selected[recent_start:] = True
        candidates = representatives[initial_end:recent_start]
        if candidates.shape[0]:
            kv_heads = representatives.shape[2]
            grouped = query.reshape(kv_heads, query.shape[0] // kv_heads, -1)
            # Keep reference operation order and dtype, including FP16 rounding.
            scores = torch.einsum(
                "kqd,pkd->kqp", grouped.clamp_min(0), candidates[:, 1]
            ) + torch.einsum(
                "kqd,pkd->kqp", grouped.clamp_max(0), candidates[:, 0]
            )
            scores = scores.reshape(query.shape[0], -1)
            ranked = torch.argsort(scores, dim=-1, descending=True, stable=True)
            indices = ranked[:, : min(cfg.budget, candidates.shape[0])].reshape(-1)
            selected[indices + initial_end] = True
        complete_selection = tuple(torch.nonzero(selected).flatten().tolist())
        history = complete_selection + ((complete,) if partial else ())
        return Selection(history, complete_selection + (complete,), history_tokens)

    def predict(
        self, previous: Selection | None, immutable_pages: int
    ) -> tuple[int, ...]:
        """Use prior actual immutable reads as feedback, as in the old worker.

        No previous observation means no predicted GPU pages. The mixed read
        can target CPU, and actual consumption corrects the prediction.
        """
        if immutable_pages < 0:
            raise ValueError("immutable page count cannot be negative")
        if previous is None:
            return ()
        return tuple(i for i in previous.history if i < immutable_pages)
