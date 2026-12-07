import pytest

from sglang.srt.mem_cache.storage.granulekv.sparse_completion import LayerCompletionQueue


class Event:
    def __init__(self, ready=False, error=None):
        self.ready, self.error, self.waits = ready, error, 0

    def query(self):
        return self.ready

    def synchronize(self):
        self.waits += 1
        if self.error:
            raise self.error
        self.ready = True


def test_incomplete_group_retains_all_owners_and_preserves_step_order():
    queue = LayerCompletionQueue()
    a, b = Event(True), Event()
    owner = object()
    calls = []
    queue.append((a, b), lambda: calls.append(1), (owner,))
    queue.append((Event(True),), lambda: calls.append(2), ())
    assert not queue.progress()
    assert not calls and queue.pending[0].keepalive == (owner,)
    assert a.waits == b.waits == 0
    b.ready = True
    assert queue.progress()
    assert calls == [1, 2] and queue.completed == 2


def test_drain_waits_only_for_unfinished_events():
    queue = LayerCompletionQueue()
    a, b = Event(True), Event()
    queue.append((a, b), lambda: None, ())
    assert queue.progress(wait=True)
    assert a.waits == 0 and b.waits == queue.host_waits == 1


@pytest.mark.parametrize('during_finish', [False, True])
def test_unknown_completion_or_finalize_failure_keeps_group(during_finish):
    queue = LayerCompletionQueue()
    owner = object()
    def finish():
        raise RuntimeError('finalize failed')
    queue.append((Event(during_finish, TimeoutError('unknown DMA')),), finish, (owner,))
    with pytest.raises((RuntimeError, TimeoutError)):
        queue.progress(wait=True)
    assert queue.failed and queue.pending[0].keepalive == (owner,)
    with pytest.raises(RuntimeError, match='failed'):
        queue.progress()


def test_backup_and_attention_both_protect_source_until_their_events_complete():
    from sglang.srt.mem_cache.storage.granulekv.sparse_residency import (
        LayerResidency, Owner, PageKey, Transfer,
    )
    ledger = LayerResidency([1])
    owner = Owner('a', 1)
    key = PageKey('m', 'p')
    ledger.acquire(key, owner, 7, host_ready=True)
    reserved = ledger.reserve_working_set([key])
    ledger.complete(ledger.begin_transfer(key, Transfer.H2D), success=True)
    readers = ledger.begin_consume([key])
    with pytest.raises(RuntimeError):
        ledger.begin_transfer(key, Transfer.D2H)
    backup = ledger.begin_transfer(key, Transfer.D2H, read_only_backup=True)
    ledger.complete(readers[0], success=True)
    with pytest.raises(RuntimeError, match='in-flight'):
        ledger.release_working_set(reserved)
    ledger.complete(backup, success=True)
    ledger.release_working_set(reserved)
    assert not ledger.tickets and ledger.pages[key].host_ready
    with pytest.raises(ValueError, match='D2H'):
        ledger.begin_transfer(key, Transfer.SSD_CPU, read_only_backup=True)
