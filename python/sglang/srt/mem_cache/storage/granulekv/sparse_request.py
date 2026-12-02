"""Sparse engine contracts: logical progress, native pool leases, layer views.

No radix-prefix matching or chunk sizing is changed here. The engine supplies
the resulting logical history and query span. A layer view is ONLY for sparse
Attention, never a replacement value for the native full req_to_token row.
"""

from dataclasses import dataclass

import torch

from .sparse_policy import Selection
from .sparse_residency import CapacityError, LayerResidency, Owner


@dataclass(frozen=True)
class AppendSpan:
    page: int
    start: int
    end: int

    @property
    def tokens(self):
        return self.end - self.start


def append_spans(history_tokens: int, query_tokens: int, page_size: int = 16):
    if history_tokens < 0 or min(query_tokens, page_size) <= 0:
        raise ValueError("invalid logical query span")
    end = history_tokens + query_tokens
    return tuple(AppendSpan(page, max(0, history_tokens - page * page_size),
                            min(page_size, end - page * page_size))
                 for page in range(history_tokens // page_size,
                                   (end + page_size - 1) // page_size))


@dataclass(frozen=True)
class LayerView:
    logical_pages: tuple[int, ...]
    physical_pages: tuple[int, ...]
    last_page_len: int
    history_tokens: int
    query_tokens: int
    page_size: int

    @classmethod
    def ready(cls, selection: Selection, ledger: LayerResidency, page_keys):
        """Build a compact page table from ready, reserved real storage."""
        size = ledger.page_size
        end = selection.history_tokens + selection.query_tokens
        current = tuple(span.page for span in append_spans(
            selection.history_tokens, selection.query_tokens, size))
        if selection.attention[-len(current):] != current:
            raise ValueError("Attention must include the complete current chunk")
        if any(i >= selection.history_tokens // size for i in selection.attention[:-len(current)]):
            raise ValueError("historical selection exceeds the complete-page boundary")
        physical = []
        for logical in selection.attention:
            page = ledger.pages[page_keys[logical]]
            expected = min(size, end - logical * size)
            if (not page.gpu_ready or page.pending or not page.reservations
                    or page.valid_tokens != expected or page.gpu_slot is None):
                raise RuntimeError("layer page lacks ready contents or working-set ownership")
            physical.append(page.gpu_slot)
        if len(set(physical)) != len(physical):
            raise RuntimeError("logical pages alias physical storage")
        return cls(selection.attention, tuple(physical), (end - 1) % size + 1,
                   selection.history_tokens, selection.query_tokens, size)

    def write_locations(self):
        mapping = dict(zip(self.logical_pages, self.physical_pages))
        return tuple(mapping[position // self.page_size] * self.page_size
                     + position % self.page_size
                     for position in range(self.history_tokens,
                                           self.history_tokens + self.query_tokens))


class SparseRequestState:
    """Logical progress is published only after every layer completed the step."""

    def __init__(self, owner: Owner, history_tokens: int, layers: int):
        if history_tokens < 0 or layers <= 0:
            raise ValueError("invalid request geometry")
        self.owner = owner
        self.history_tokens = history_tokens
        self.layers = layers
        self.query_tokens = None
        self.completed = set()
        self.cancelled = False
        self.step = 0

    def begin(self, query_tokens: int):
        if self.cancelled or self.query_tokens is not None or query_tokens <= 0:
            raise RuntimeError("request is cancelled, already running, or has invalid query length")
        self.query_tokens = query_tokens
        self.completed.clear()
        self.step += 1
        return self.step, append_spans(self.history_tokens, query_tokens)

    def complete_layer(self, owner: Owner, step: int, layer: int):
        if (owner != self.owner or step != self.step or self.query_tokens is None
                or not 0 <= layer < self.layers or layer in self.completed):
            raise RuntimeError("stale, duplicate or unexpected layer completion")
        self.completed.add(layer)
        if len(self.completed) == self.layers:
            if not self.cancelled:
                self.history_tokens += self.query_tokens
            self.query_tokens = None

    def cancel(self):
        # Does not free storage or acknowledge pending compute/DMA events.
        self.cancelled = True


class SparsePoolLease:
    """Reserve real pages once; each layer may map them to different history.

    Native allocator owns the whole cross-layer pages, so it cannot reassign
    any of their layers while the lease exists. Individual layer eviction is
    internal to the lease; only close returns those pages to the native pool.
    """

    def __init__(self, allocator, pages: int, layers: int):
        if min(pages, layers) <= 0 or allocator.page_size != 16:
            raise ValueError("sparse lease requires page16 and positive capacity")
        indices = allocator.alloc(pages * allocator.page_size)
        if indices is None:
            raise CapacityError("native allocator cannot grant sparse GPU lease")
        rows = indices.detach().cpu().reshape(pages, allocator.page_size)
        expected = rows[:, :1] + torch.arange(allocator.page_size)
        if not torch.equal(rows, expected) or bool((rows[:, 0] % allocator.page_size).any()):
            # Invalid allocator output cannot safely be passed back to free().
            raise RuntimeError("native allocator returned malformed page indices")
        self.allocator, self.indices = allocator, indices
        self.pages = tuple((rows[:, 0] // allocator.page_size).tolist())
        self.ledgers = tuple(LayerResidency(self.pages) for _ in range(layers))
        self.closed = False

    def close(self, *, quiescent: bool):
        if self.closed:
            return
        if (not quiescent or any(ledger.tickets or ledger.reservations
                                or any(page.owners or page.dirty for page in ledger.pages.values())
                                for ledger in self.ledgers)):
            raise RuntimeError("cannot release lease with live owners, dirty pages or in-flight work")
        for ledger in self.ledgers:
            ledger.close(dma_closed=True)
        self.allocator.free(self.indices)
        self.closed = True
