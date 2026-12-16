from types import SimpleNamespace
from collections import Counter

import pytest

from test_granulekv_sparse_prefetch import fixture, actual
from sglang.srt.mem_cache.storage.granulekv.sparse_mixed import MixedSparseTransport
from sglang.srt.mem_cache.storage.granulekv.sparse_placement import FixedLayerPlacement
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import Transfer


class Event:
    def __init__(self):
        self.ready = False
        self.error = None

    def query(self):
        return self.ready

    def synchronize(self):
        if self.error:
            raise self.error
        assert self.ready, 'test must explicitly complete H2D'


def setup(host_ready=False):
    c, request, lease, runtime, keys = fixture(layers=4)
    runtime.stats = Counter()
    runtime.gpu = SimpleNamespace(layer_bytes=[32768]*4)
    events = []
    def h2d(tickets):
        event = Event()
        events.append((tuple(tickets),event))
        return SimpleNamespace(finish_event=event)
    transport = MixedSparseTransport(request,lease,runtime,
        FixedLayerPlacement(frozenset((0,2))),h2d,lambda:'fence')
    for ledger in lease.ledgers:
        ledger.pages[keys[0]].host_ready = host_ready
        ledger.reserve_working_set([keys[0]])
    request.begin(1)
    return c,request,lease,runtime,keys,transport,events


def test_single_mixed_io_then_cpu_to_gpu_has_two_separate_completion_fences():
    _,request,lease,runtime,keys,t,events = setup()
    group=t.submit([(l,keys[0]) for l in range(4)],'r',speculative=True)
    reads=runtime.calls[0][1]
    assert [r.gpu_page is not None for r in reads]==[True,False,True,False]
    assert not t.progress(group) and not events
    runtime.calls[0][-1].set_result(True)
    assert not t.progress(group)
    for l,ledger in enumerate(lease.ledgers):
        page=ledger.pages[keys[0]]
        if l%2:
            assert page.host_ready and not page.gpu_ready and page.pending.operation is Transfer.H2D
        else:
            assert page.gpu_ready and not page.host_ready
    assert len(events)==1
    events[0][1].ready=True
    assert t.progress(group) and not t.active
    assert all(l.pages[keys[0]].gpu_ready and not l.tickets for l in lease.ledgers)
    assert t.stats['mixed_submissions']==1 and t.stats['h2d_pages']==2


def test_valid_host_hits_never_reread_ssd_even_on_direct_layers():
    _,_,lease,runtime,keys,t,events=setup(host_ready=True)
    group=t.submit([(l,keys[0]) for l in range(4)],'r')
    assert not runtime.calls and group.cpu_hits==4
    assert not t.progress(group)
    events[0][1].ready=True
    t.drain()
    assert not t.active and all(not l.tickets for l in lease.ledgers)


@pytest.mark.parametrize('stage',['ssd','h2d'])
def test_unknown_completion_retains_destinations_and_tickets(stage):
    _,_,lease,runtime,keys,t,events=setup(host_ready=stage=='h2d')
    group=t.submit([(l,keys[0]) for l in range(4)],'r')
    if stage=='ssd':
        runtime.calls[0][-1].set_exception(TimeoutError('unknown DMA'))
    else:
        events[0][1].error=TimeoutError('unknown DMA')
    with pytest.raises(TimeoutError,match='unknown DMA'):
        t.drain()
    assert t.failed and group in t.active
    assert all(l.tickets and l.reservations for l in lease.ledgers)
    assert not any(l.pages[keys[0]].gpu_ready for l in lease.ledgers)


def test_stale_late_ticket_rejects_whole_ssd_stage():
    _,_,lease,runtime,keys,t,events=setup()
    group=t.submit([(l,keys[0]) for l in range(4)],'r')
    runtime.calls[0][-1].set_result(True)
    lease.ledgers[-1].pages[keys[0]].epoch+=1
    with pytest.raises(RuntimeError,match='stale'):
        t.progress(group)
    assert all(l.tickets for l in lease.ledgers) and not events
    assert not any(l.pages[keys[0]].gpu_ready for l in lease.ledgers)


def test_prefetch_cancel_drains_both_stages_before_unreserving():
    c,request,lease,runtime,keys,t,events=setup()
    for ledger in lease.ledgers:
        for number in tuple(ledger.reservations):
            ledger.release_working_set(number)
    c.mixed_transport=t
    c.previous={l:actual(0) for l in range(4)}
    c.begin()
    runtime.calls[0][-1].set_result(True)
    group=c.windows[0].mixed
    assert not t.progress(group)
    assert all(l.reservations for l in lease.ledgers)
    events[0][1].ready=True
    c.drain()
    t.drain()
    assert not c.windows and not t.active
    assert all(not l.reservations and not l.tickets for l in lease.ledgers)


def test_step_change_cannot_publish_old_cpu_or_gpu_completion():
    _,request,lease,runtime,keys,t,events=setup()
    group=t.submit([(l,keys[0]) for l in range(4)],'r')
    runtime.calls[0][-1].set_result(True)
    request.step+=1
    with pytest.raises(RuntimeError,match='stale'):
        t.progress(group)
    assert all(l.tickets for l in lease.ledgers) and not events


def test_cpu_complement_does_not_reserve_gpu_or_automatically_copy_h2d():
    _,_,lease,runtime,keys,t,events=setup()
    ledger = lease.ledgers[1]
    key = keys[1]
    ledger.pages[key].host_ready = False
    assert ledger.pages[key].gpu_slot is None
    group = t.submit([(0,keys[0]),(1,key)],'r',host_only=[(1,key)])
    runtime.calls[0][-1].set_result(True)
    assert t.progress(group,wait=True)
    assert ledger.pages[key].host_ready
    assert not ledger.pages[key].gpu_ready and ledger.pages[key].gpu_slot is None
    assert not events and t.stats['mixed_submissions'] == 1


def test_gpu_partial_completion_preserves_cpu_destination_until_full_done():
    _,_,lease,runtime,keys,t,events=setup()
    group=t.submit([(0,keys[0]),(1,keys[0])],'r',host_only=[(1,keys[0])])
    future=runtime.calls[0][-1]
    future.gpu_ready=True
    future.host_ready=False
    t.wait_gpu(group)
    assert lease.ledgers[0].pages[keys[0]].gpu_ready
    cpu=lease.ledgers[1].pages[keys[0]]
    assert not cpu.host_ready and cpu.pending.operation is Transfer.SSD_CPU
    assert not group.done and group in t.active and not future.done()
    future.set_result(True)
    assert t.progress(group)
    assert cpu.host_ready and cpu.pending is None and not events
