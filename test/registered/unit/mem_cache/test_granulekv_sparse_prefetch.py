from concurrent.futures import Future
from types import SimpleNamespace

import pytest

from sglang.srt.mem_cache.storage.granulekv.sparse_policy import Selection, SparseConfig
from sglang.srt.mem_cache.storage.granulekv.sparse_prefetch import LayerWindowPrefetcher
from sglang.srt.mem_cache.storage.granulekv.sparse_request import SparseRequestState
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import LayerResidency, Owner, PageKey


class Runtime:
    def __init__(self):
        self.calls = []

    def read_sparse_async(self, rid, reads, ready, *, speculative=False):
        future = Future()
        self.calls.append((rid, tuple(reads), ready, speculative, future))
        return future


def fixture(layers=12, capacity=3):
    owner = Owner('request', 2)
    request = SparseRequestState(owner, 96, layers)
    lease = SimpleNamespace(closed=False, ledgers=[LayerResidency(range(1, capacity+1)) for _ in range(layers)])
    keys = {i: PageKey('model', str(i), owner) for i in range(7)}
    for ledger in lease.ledgers:
        for i, key in keys.items():
            ledger.acquire(key, owner, i, host_ready=i<6, ssd_ready=i<6, valid_tokens=16 if i<6 else 0)
    runtime = Runtime()
    controller = LayerWindowPrefetcher(request, lease, runtime, keys, 'private-rid',
        SparseConfig(budget=1, window_layers=4, lead_windows=1), lambda: 'fence')
    return controller, request, lease, runtime, keys


def actual(*history):
    return Selection(tuple(history), tuple(history)+(6,), 96, 1)


def finish_layer(c, request, layer, selected):
    c.before_layer(layer, selected)
    request.complete_layer(request.owner, request.step, layer)
    c.observe(layer, selected)


def test_first_step_no_prediction_and_feedback_does_not_change_selection():
    c, request, lease, runtime, keys = fixture()
    request.begin(1)
    c.begin()
    for layer in range(12):
        finish_layer(c, request, layer, actual(0,2))
    c.finish_step()
    assert not runtime.calls and not c.windows
    assert not any(l.reservations or l.tickets for l in lease.ledgers)
    assert c.stats['prediction_misses']==24
    # Next query predicts immutable prior actual history only, never its tail.
    request.begin(1)
    c.begin()
    assert len(runtime.calls)==2
    assert {read.layer for _, reads, _, _, _ in runtime.calls for read in reads}==set(range(8))
    assert all(speculative and ready==['fence'] for _,_,ready,speculative,_ in runtime.calls)
    assert all(read.key!=keys[6].storage_key for _,reads,_,_,_ in runtime.calls for read in reads)


def test_wrong_prediction_waits_then_actual_set_fits_without_double_capacity():
    c, request, lease, runtime, keys = fixture(layers=4)
    c.previous={l: actual(0,1) for l in range(4)}
    request.begin(1)
    c.begin()
    assert all(not l.pages[keys[0]].gpu_ready for l in lease.ledgers)
    runtime.calls[0][-1].set_result(True)
    # Future alone must not publish engine-owned readiness.
    assert lease.ledgers[0].pages[keys[0]].pending
    c.before_layer(0, actual(2,3))
    ledger=lease.ledgers[0]
    assert not ledger.tickets and not ledger.reservations
    reservation=ledger.reserve_working_set([keys[2],keys[3],keys[6]])
    assert ledger.pages[keys[0]].gpu_slot is None
    assert c.stats['prediction_extras']==2 and c.stats['prediction_misses']==2
    ledger.release_working_set(reservation)
    c.drain()
    assert not any(l.reservations or l.tickets for l in lease.ledgers)


def test_cancel_drains_all_windows_without_cancelling_future_or_releasing_early():
    c, request, lease, runtime, keys = fixture()
    c.previous={l: actual(0,1) for l in range(12)}
    request.begin(1)
    c.begin()
    for *_,future in runtime.calls:
        future.set_result(True)
    c.drain()
    assert len(runtime.calls)==2 and all(not f.cancelled() for *_,f in runtime.calls)
    assert not c.windows and c.step is None
    assert all(not l.reservations and not l.tickets for l in lease.ledgers)


def test_window_lead_is_bounded_and_completed_window_is_not_resubmitted():
    c, request, lease, runtime, keys = fixture()
    c.previous={l: actual(0,1) for l in range(12)}
    request.begin(1)
    c.begin()
    for layer in range(12):
        # Crossing a window boundary submits next window, but never waits for it
        # while consuming the current completed one.
        for *_,future in runtime.calls:
            if not future.done(): future.set_result(True)
        finish_layer(c,request,layer,actual(0,2))
        assert sum(len(w.reservations) for w in c.windows.values()) <= 8
    c.finish_step()
    assert len(runtime.calls)==3 and c.stats['submitted_pages']==24
    assert c.stats['transferred_hits']==12 and c.stats['transferred_extras']==12
    assert not c.windows


def test_unknown_io_completion_keeps_tickets_and_all_physical_reservations():
    c,request,lease,runtime,keys=fixture(layers=4)
    c.previous={l:actual(0,1) for l in range(4)}
    request.begin(1);c.begin()
    runtime.calls[0][-1].set_exception(TimeoutError('DMA unknown'))
    with pytest.raises(TimeoutError,match='DMA unknown'):
        c.drain()
    assert c.failed and len(c.windows)==1
    assert all(len(l.tickets)==2 and len(l.reservations)==1 for l in lease.ledgers)
    assert all(not l.pages[keys[0]].gpu_ready for l in lease.ledgers)
    with pytest.raises(RuntimeError,match='unavailable'):
        c.before_layer(0,actual(0,1))


def test_one_stale_layer_prevents_partial_publication_of_entire_window():
    c,request,lease,runtime,keys=fixture(layers=4)
    c.previous={l:actual(0,1) for l in range(4)}
    request.begin(1);c.begin()
    runtime.calls[0][-1].set_result(True)
    lease.ledgers[-1].pages[keys[1]].epoch += 1
    with pytest.raises(RuntimeError,match='stale'):
        c.before_layer(0,actual(0,1))
    assert all(len(l.tickets)==2 for l in lease.ledgers)
    assert not lease.ledgers[0].pages[keys[0]].gpu_ready


def test_generation_change_duplicate_consumer_and_oversized_prediction():
    c,request,lease,runtime,keys=fixture(layers=4,capacity=1)
    c.previous={l:actual(0,1) for l in range(4)}
    request.begin(1);c.begin()
    assert not runtime.calls and c.stats['capacity_skips']==4
    assert all(not l.reservations and len(l.free)==1 for l in lease.ledgers)
    finish_layer(c,request,0,actual(0))
    with pytest.raises(RuntimeError,match='duplicate'):
        c.before_layer(0,actual(0))
    request.owner=Owner('request',3)
    with pytest.raises(RuntimeError,match='stale'):
        c.drain()
