"""Read-only Strata scheduling boundary, not enabled by the Mix factory.

Algorithm 1 of arXiv:2508.18572v1 chooses requests, not Attention pages.
The engine supplies ready candidates, capacity and calibrated cost predicates;
this module never reserves slots, submits IO, publishes readiness or mutates a
request queue. Revalidate admission and page state when executing a plan.
Delay-hit tracking and bubble filling belong to the scheduler adapter, not here.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TypeVar

from .sparse_residency import LayerResidency, Owner, PageKey


@dataclass(frozen=True)
class PageView:
    ledger_identity: object
    key: PageKey
    epoch: int
    source: str
    pending_ticket: int | None


def snapshot_pages(ledger: LayerResidency, keys: Sequence[PageKey]) -> tuple[PageView, ...]:
    """Copy existing engine metadata on its scheduler thread; no CUDA sync.

    Unadmitted/catalog-only pages must be resolved by a future scheduler adapter.
    Missing keys raise instead of claiming that unverified SSD data is ready.
    A pending D2H/CPU transfer remains pending even if a GPU copy exists.
    """
    return tuple(
        PageView(ledger.identity, key, ledger.pages[key].epoch,
                 ledger.source(key),
                 None if ledger.pages[key].pending is None else ledger.pages[key].pending.number)
        for key in keys
    )


@dataclass(frozen=True)
class RequestView:
    # Waiting requests have an id, admitted requests have an engine generation.
    # This identity is for planning only; it never creates an Owner/lease.
    identity: Owner | str
    compute_tokens: int
    pages: tuple[PageView, ...]

    def __post_init__(self):
        if self.compute_tokens <= 0:
            raise ValueError('request compute tokens must be positive')


@dataclass(frozen=True)
class BatchCost:
    compute_tokens: int
    gpu_pages: int
    cpu_pages: int
    ssd_pages: int
    pending_pages: int
    missing_pages: int


def batch_cost(requests: Sequence[RequestView]) -> BatchCost:
    """Deduplicate immutable layer/page identities, never private request tails.

    Counts are source residency, not a byte/time estimate or transfer plan:
    an SSD page may target CPU or GPU under Mix. Pending/missing pages must not
    be treated as zero-cost ready hits. The adapter supplies the placement and
    hardware/model cost calibration; paper's ratio 100 is not an A40 constant.
    """
    pages = {}
    owners = set()
    compute = 0
    for request in requests:
        if request.identity in owners:
            raise ValueError('duplicate request generation in batch view')
        owners.add(request.identity)
        compute += request.compute_tokens
        for page in request.pages:
            identity = (page.ledger_identity, page.key)
            previous = pages.setdefault(identity, page)
            if previous != page:
                raise ValueError('inconsistent page snapshots; rebuild the batch view')
    counts = dict.fromkeys(('gpu', 'cpu', 'ssd', 'wait', 'missing'), 0)
    for page in pages.values():
        if page.source not in counts:
            raise ValueError('unknown page source')
        counts[page.source] += 1
    return BatchCost(compute, counts['gpu'], counts['cpu'], counts['ssd'],
                     counts['wait'], counts['missing'])


Candidate = TypeVar('Candidate')


def balanced_batch(
    candidates: Sequence[Candidate], *,
    can_add: Callable[[tuple[Candidate, ...], Candidate], bool],
    bundle_hit: Callable[[tuple[Candidate, ...], Candidate], bool],
    loading_bound: Callable[[tuple[Candidate, ...], Candidate], bool],
) -> tuple[tuple[Candidate, ...], tuple[Candidate, ...]]:
    """Paper Algorithm 1 with engine capacity checked on EVERY addition.

    Input is FIFO after delay-hit handling. Predicates must be read-only and
    use the same snapshot. Head admission is mandatory for this round; if it
    cannot fit, return unchanged and let the engine resolve capacity/readiness.
    Load-heavy requests are deferred, then fill leftover capacity in FIFO order.
    Remaining requests retain FIFO order. Return values are a proposal only.
    """
    queue = tuple(candidates)
    selected: list[int] = []

    def batch():
        return tuple(queue[i] for i in selected)

    if not queue or not can_add((), queue[0]):
        return (), queue
    selected.append(0)
    pending = list(range(1, len(queue)))
    deferred = []

    def add_bundle_hits():
        nonlocal pending
        rest = []
        for i in pending:
            current = batch()
            if bundle_hit(current, queue[i]) and can_add(current, queue[i]):
                selected.append(i)
            else:
                rest.append(i)
        pending = rest

    add_bundle_hits()
    while pending:
        i, *pending = pending
        current = batch()
        if not can_add(current, queue[i]) or loading_bound(current, queue[i]):
            deferred.append(i)
        else:
            selected.append(i)
            add_bundle_hits()
    for i in deferred:
        if can_add(batch(), queue[i]):
            selected.append(i)
    included = set(selected)
    return batch(), tuple(req for i, req in enumerate(queue) if i not in included)
