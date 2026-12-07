"""Reservation semantics against the pre-optimization implementation (CPU only)."""
import copy
import random

import pytest

from sglang.srt.mem_cache.storage.granulekv.sparse_residency import (
    CapacityError, LayerResidency, Owner, PageKey,
)


def reference(ledger, keys):
    keys = tuple(keys)
    needed = sum(ledger.pages[k].gpu_slot is None for k in keys)
    victims = [p for k, p in ledger.pages.items()
               if k not in keys and p.gpu_slot is not None and not p.pending
               and not p.readers and not p.reservations and not p.dirty
               and (p.host_ready or p.ssd_ready)]
    if needed > len(ledger.free) + len(victims):
        raise CapacityError('insufficient capacity')
    ledger.clock += 1
    reservation = ledger.clock
    for k in keys:
        ledger.pages[k].reservations.add(reservation)
    ledger.reservations[reservation] = keys
    for k in keys:
        ledger._allocate_gpu(ledger.pages[k])
    return reservation


@pytest.mark.parametrize('seed', range(30))
def test_order_victims_and_atomic_capacity_failure_match_previous_behavior(seed):
    rng = random.Random(seed)
    ledger = LayerResidency(range(8))
    owner = Owner('a', 1)
    keys = [PageKey('model', str(i)) for i in range(12)]
    for i, key in enumerate(keys):
        ledger.acquire(key, owner, i, host_ready=True)
        if i < 6:
            p = ledger.pages[key]
            p.gpu_slot = ledger.free.pop()
            p.gpu_ready = True
            p.last_used = rng.randrange(3)  # Include LRU ties.
            protection = rng.randrange(7)
            if protection == 0:
                p.readers.add(100)
            elif protection == 1:
                p.reservations.add(101)
            elif protection == 2:
                p.dirty = True
            elif protection == 3:
                p.pending = 'pending-transfer'
            elif protection == 4:
                p.host_ready = p.ssd_ready = False
    selected = rng.sample(keys, rng.randrange(1, 10))
    expected = copy.deepcopy(ledger)
    before = copy.deepcopy(ledger.pages), list(ledger.free), ledger.clock
    try:
        reservation = reference(expected, selected)
    except CapacityError:
        with pytest.raises(CapacityError):
            ledger.reserve_working_set(selected)
        assert (ledger.pages, ledger.free, ledger.clock) == before
    else:
        assert ledger.reserve_working_set(selected) == reservation
        assert ledger.pages == expected.pages
        assert ledger.free == expected.free
        assert ledger.reservations == expected.reservations


def test_free_slots_and_hits_do_not_enumerate_unrelated_pages():
    class NoScan(dict):
        def items(self):
            raise AssertionError('unnecessary global victim scan')
    ledger = LayerResidency(range(4))
    keys = [PageKey('model', str(i)) for i in range(3)]
    for i,k in enumerate(keys):
        ledger.acquire(k, Owner('a', 1), i, host_ready=True)
    ledger.pages = NoScan(ledger.pages)
    first = ledger.reserve_working_set(reversed(keys))
    assert ledger.reservations[first] == tuple(reversed(keys))
    ledger.release_working_set(first)
    second = ledger.reserve_working_set(keys)
    ledger.release_working_set(second)


def test_host_slot_index_tracks_shared_owners_reclaim_and_close():
    ledger = LayerResidency(range(2))
    first, second = Owner('a', 1), Owner('b', 1)
    key, replacement = PageKey('model', 'a'), PageKey('model', 'b')
    ledger.acquire(key, first, 7, host_ready=True)
    ledger.acquire(key, second, 7, host_ready=True)
    with pytest.raises(RuntimeError, match='host slot'):
        ledger.acquire(replacement, second, 7)
    ledger.release_owner(first)
    with pytest.raises(RuntimeError, match='owned'):
        ledger.reclaim(key)
    assert ledger.host_slots == {7: key}
    ledger.release_owner(second)
    ledger.reclaim(key)
    ledger.acquire(replacement, Owner('c', 1), 7)
    assert ledger.host_slots == {7: replacement}
    ledger.close(dma_closed=True)
    assert not ledger.host_slots


def test_bulk_reservation_scans_candidates_once_and_matches_old_lru():
    class CountScan(dict):
        scans = 0

        def items(self):
            self.scans += 1
            return super().items()

        def values(self):
            raise AssertionError('per-allocation full scan')

    ledger = LayerResidency(range(6))
    owner = Owner('a', 1)
    keys = [PageKey('model', str(i)) for i in range(12)]
    for i, key in enumerate(keys):
        ledger.acquire(key, owner, i, host_ready=True)
        if i < 6:
            ledger._allocate_gpu(ledger.pages[key])
            ledger.pages[key].gpu_ready = True
            ledger.pages[key].last_used = i // 2
    expected = copy.deepcopy(ledger)
    reference(expected, keys[6:])
    ledger.pages = CountScan(ledger.pages)
    ledger.reserve_working_set(keys[6:])
    assert ledger.pages == expected.pages
    assert ledger.free == expected.free
    assert ledger.pages.scans == 1


def test_acquire_does_not_scan_existing_host_slots():
    class NoScan(dict):
        def values(self):
            raise AssertionError('quadratic host-slot uniqueness check')

    ledger = LayerResidency(range(1))
    ledger.pages = NoScan()
    for i in range(100):
        ledger.acquire(PageKey('model', str(i)), Owner('a', 1), i)
    assert len(ledger.host_slots) == 100
