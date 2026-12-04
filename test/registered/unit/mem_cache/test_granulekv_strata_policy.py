"""CPU policy/lifecycle-boundary checks, not IO or Strata performance claims."""
from dataclasses import dataclass
import copy
import random

import pytest

from sglang.srt.mem_cache.storage.granulekv.sparse_residency import (
    LayerResidency, Owner, PageKey, Transfer,
)
from sglang.srt.mem_cache.storage.granulekv.strata_policy import (
    RequestView, balanced_batch, batch_cost, snapshot_pages,
)


def test_native_and_granulekv_share_one_backend_independent_algorithm():
    from sglang.srt.managers.strata_policy import balanced_batch as common
    assert balanced_batch is common


def test_snapshot_is_read_only_and_shared_cost_is_not_per_request():
    ledger = LayerResidency(range(3))
    owner = Owner('first', 1)
    keys = [PageKey('model/salt', str(i)) for i in range(3)]
    for i, key in enumerate(keys):
        ledger.acquire(key, owner, i, host_ready=i != 2, ssd_ready=True)
    ticket = ledger.begin_transfer(keys[0], Transfer.H2D)
    ledger.complete(ticket, success=True)
    before = copy.deepcopy((ledger.pages, ledger.free, ledger.clock,
                            ledger.tickets, ledger.reservations))
    view = snapshot_pages(ledger, keys)
    cost = batch_cost((RequestView(owner, 16, view),
                       RequestView(Owner('second', 1), 32, view)))
    assert (cost.gpu_pages, cost.cpu_pages, cost.ssd_pages) == (1, 1, 1)
    assert cost.compute_tokens == 48 and cost.pending_pages == cost.missing_pages == 0
    assert before == (ledger.pages, ledger.free, ledger.clock,
                      ledger.tickets, ledger.reservations)


def test_pending_transfer_is_not_a_ready_gpu_hit_and_completion_invalidates_view():
    ledger = LayerResidency([0])
    owner, key = Owner('r', 1), PageKey('model', 'p')
    ledger.acquire(key, owner, 0, host_ready=True)
    ticket = ledger.begin_transfer(key, Transfer.H2D)
    before = snapshot_pages(ledger, [key])
    cost = batch_cost([RequestView(owner, 1, before)])
    assert cost.pending_pages == 1 and cost.gpu_pages == cost.cpu_pages == 0
    assert ledger.pages[key].pending == ticket  # Snapshot cannot acknowledge IO.
    ledger.complete(ticket, success=True)
    after = snapshot_pages(ledger, [key])
    with pytest.raises(ValueError, match='inconsistent'):
        batch_cost([RequestView(owner, 1, before),
                    RequestView(Owner('next', 1), 1, after)])
    # Even though GPU is ready, an in-flight backup is not a fully ready view.
    ticket = ledger.begin_transfer(key, Transfer.D2H)
    assert snapshot_pages(ledger, [key])[0].source == 'wait'


def test_layer_namespace_private_owner_and_generation_are_not_coalesced():
    ledgers = [LayerResidency(range(4)) for _ in range(2)]
    owners = [Owner('r', 1), Owner('r', 2)]
    keys = [PageKey('model/salt1', 'history'), PageKey('model/salt2', 'history'),
            PageKey('model', 'tail', owners[0]), PageKey('model', 'tail', owners[1])]
    for ledger in ledgers:
        for i, key in enumerate(keys):
            ledger.acquire(key, key.private_owner or owners[0], i, ssd_ready=True)
    views = tuple(page for ledger in ledgers for page in snapshot_pages(ledger, keys))
    assert batch_cost([RequestView(owners[0], 1, views)]).ssd_pages == 8
    with pytest.raises(ValueError, match='duplicate request'):
        batch_cost([RequestView(owners[0], 1, views)]*2)


def test_unknown_or_missing_pages_cannot_be_fabricated_as_ssd_hits():
    ledger = LayerResidency([0])
    owner, key = Owner('r', 1), PageKey('model', 'p')
    with pytest.raises(KeyError):
        snapshot_pages(ledger, [key])
    ledger.acquire(key, owner, 0)
    assert batch_cost([RequestView(owner, 1, snapshot_pages(ledger, [key]))]).missing_pages == 1


@dataclass(frozen=True)
class Work:
    name: str
    context: str
    load: int
    compute: int
    slots: int = 1


def plan(queue, capacity):
    # Toy units only: not an A40 calibration or simulated SSD acceptance.
    def loading(batch, req):
        requests = (*batch, req)
        loads = {r.context: r.load for r in requests}
        return sum(loads.values()) / sum(r.compute for r in requests) > 10
    return balanced_batch(queue,
        can_add=lambda b, r: sum(v.slots for v in b)+r.slots <= capacity,
        bundle_hit=lambda b, r: any(v.context == r.context for v in b),
        loading_bound=loading)


def test_paper_balances_load_and_compute_then_fills_with_deferred_requests():
    a = Work('A', 'a', 10, 1)
    b = Work('B', 'b', 100, 1)
    c = Work('C', 'c', 0, 20)
    queue = [a, b, c]
    assert plan(queue, 2) == ((a, c), (b,))
    assert plan(queue, 3) == ((a, c, b), ())
    assert queue == [a, b, c]
    # A deferred heavy head keeps its place on the next scheduling round.
    assert plan([b, c], 1) == ((b,), (c,))


def test_bundle_priority_still_obeys_capacity_and_retains_remaining_fifo():
    a = Work('A', 'shared', 100, 1)
    b = Work('B', 'b', 100, 1)
    c = Work('C', 'shared', 100, 1)
    d = Work('D', 'shared', 100, 1)
    assert plan([a, b, c, d], 2) == ((a, c), (b, d))
    assert plan([a, b, c, d], 0) == ((), (a, b, c, d))


def test_empty_and_capacity_blocked_head_do_not_reorder_or_bypass_admission():
    a, b = Work('A', 'a', 0, 1, 3), Work('B', 'b', 0, 1)
    assert plan([], 2) == ((), ())
    assert plan([a, b], 2) == ((), (a, b))


@pytest.mark.parametrize('seed', range(20))
def test_random_queues_preserve_capacity_identity_and_fifo_remainders(seed):
    rng = random.Random(seed)
    queue = tuple(Work(str(i), str(rng.randrange(4)), 100, rng.randint(1, 30),
                       rng.randint(1, 3)) for i in range(20))
    selected, remaining = plan(queue, 8)
    assert selected[0] is queue[0]
    assert sum(r.slots for r in selected) <= 8
    chosen = {r.name for r in selected}
    assert len(chosen) == len(selected)
    assert remaining == tuple(r for r in queue if r.name not in chosen)
    assert {r.name for r in selected+remaining} == {r.name for r in queue}
