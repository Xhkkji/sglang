"""Backend-independent Strata Algorithm 1 proposal, not enabled by default.

Cache adapters supply read-only capacity, bundle-hit
and loading-cost predicates. This policy owns no tensors, pages, IO or queues.
Execution and completion publication always remain in the inference engine.
"""

from collections.abc import Callable, Sequence
from typing import TypeVar


Candidate = TypeVar("Candidate")


def balanced_batch(
    candidates: Sequence[Candidate],
    *,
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


def admission_order(
    candidates: Sequence[Candidate],
    *,
    admitted: Callable[[], tuple[Candidate, ...]],
    bundle_hit: Callable[[tuple[Candidate, ...], Candidate], bool],
    loading_bound: Callable[[tuple[Candidate, ...], Candidate], bool],
):
    """Algorithm 1 driven by live engine admission, not assumed reservations.

    The consumer must apply native capacity/readiness checks to EVERY yielded
    candidate and stop when its batch is full. On resume, only the consumer's
    actually admitted work contributes to costs and bundle hits. Queue ownership
    and the FIFO order of requests not admitted remain with the caller.
    """
    if not candidates:
        return
    head, *pending = candidates
    before = len(admitted())
    yield head
    if len(admitted()) == before:
        return  # Do not bypass a blocked FIFO head.
    deferred = []
    while pending:
        batch = admitted()
        # Recheck bundle hits after each accepted request, without charging
        # rejected or skipped proposals as if they owned a shared prefix.
        bundle_index = next(
            (i for i, req in enumerate(pending) if bundle_hit(batch, req)), None
        )
        if bundle_index is not None:
            yield pending.pop(bundle_index)
            continue
        req = pending.pop(0)
        if loading_bound(batch, req):
            deferred.append(req)
        else:
            yield req
    yield from deferred
