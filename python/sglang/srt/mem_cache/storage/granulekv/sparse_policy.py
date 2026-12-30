"""GPU_CPU selection semantics, independent of allocation and I/O.

Port of the Decode/Extend min/max-envelope selector in vllm-granulekv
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

    def working_set_bound(self, query_heads: int, query_tokens: int = 1) -> int:
        if min(query_heads, query_tokens) <= 0:
            raise ValueError("query head and token counts must be positive")
        # Include a possibly partial historical page and every current page.
        current = (query_tokens + 2 * self.page_size - 2) // self.page_size
        return query_heads * self.budget + self.initial_pages + self.recent_pages + current


@dataclass(frozen=True)
class Selection:
    # Historical pages that must be restored; excludes a newly opened page.
    history: tuple[int, ...]
    # History plus the page receiving this query's K/V, in logical order.
    attention: tuple[int, ...]
    history_tokens: int
    query_tokens: int = 1

    def __post_init__(self):
        if self.history_tokens < 0 or self.query_tokens <= 0 or not self.attention:
            raise ValueError("invalid query selection")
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
        self._selection_host = None

    def _selected_pages(self, selected):
        if not selected.is_cuda:
            return tuple(torch.nonzero(selected).flatten().tolist())
        # Like vLLM's explicit pinned selection-control copy, wait only at the
        # CPU allocation dependency. Copy the bounded boolean mask instead of
        # CUDA nonzero (whose dynamic output size itself synchronizes the host).
        count = selected.numel()
        if not count:
            return ()
        if self._selection_host is None or self._selection_host.numel() < count:
            with torch.inference_mode(False):
                self._selection_host = torch.empty(count, dtype=torch.bool, pin_memory=True)
        host = self._selection_host[:count]
        host.copy_(selected, non_blocking=True)
        ready = torch.cuda.Event()
        ready.record(torch.cuda.current_stream(selected.device))
        ready.synchronize()
        # The event protects buffer reuse as well as the following CPU read.
        return tuple(host.numpy().nonzero()[0].tolist())

    def select(
        self, query: torch.Tensor, representatives: torch.Tensor, history_tokens: int
    ) -> Selection:
        """Select for Decode or one request's Extend (never across requests).

        Representatives must cover every complete historical page, including
        newly completed private pages. Missing metadata is an error, never a
        reason to silently revert to dense or a tail-only selector.
        """
        cfg = self.config
        if history_tokens < 0 or query.ndim not in (2, 3) or min(query.shape) <= 0:
            raise ValueError("expected [tokens?, query_heads, head_dim] and valid history")
        queries = query.unsqueeze(0) if query.ndim == 2 else query
        tokens, heads, dim = queries.shape
        complete, partial = divmod(history_tokens, cfg.page_size)
        if (
            representatives.ndim != 4
            or representatives.shape[0] != complete
            or representatives.shape[1] != 2
            or representatives.shape[2] <= 0
            or representatives.shape[3] != dim
            or heads % representatives.shape[2]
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
            grouped = queries.reshape(tokens, kv_heads, heads // kv_heads, dim)
            # Match vLLM: combine both envelope terms BEFORE max over queries,
            # then top-k per head. Per-query top-k union changes the policy.
            # Bound the score temporary without changing the selected set.
            row_bytes = heads * len(candidates) * query.element_size()
            max_queries = max(1, (256 * 1024 * 1024) // row_bytes)
            chunk_size = tokens if tokens <= max_queries else 1 << (max_queries.bit_length() - 1)
            scores = None
            for start in range(0, tokens, chunk_size):
                chunk = grouped[start : start + chunk_size]
                chunk_scores = torch.einsum(
                    "tkqd,pkd->tkqp", chunk.clamp_min(0), candidates[:, 1]
                ) + torch.einsum(
                    "tkqd,pkd->tkqp", chunk.clamp_max(0), candidates[:, 0]
                )
                maximum = chunk_scores.amax(dim=0)
                scores = maximum if scores is None else torch.maximum(scores, maximum)
            scores = scores.reshape(heads, -1)
            ranked = torch.argsort(scores, dim=-1, descending=True, stable=True)
            observer = getattr(self, "rank_observer", None)
            if observer is not None:
                observer(scores, ranked, initial_end)
            indices = ranked[:, : min(cfg.budget, candidates.shape[0])].reshape(-1)
            selected[indices + initial_end] = True
        complete_selection = self._selected_pages(selected)
        history = complete_selection + ((complete,) if partial else ())
        end_page = (history_tokens + tokens + cfg.page_size - 1) // cfg.page_size
        current = tuple(range(complete, end_page))
        return Selection(history, complete_selection + current, history_tokens, tokens)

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
