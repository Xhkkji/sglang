from collections import Counter
from types import SimpleNamespace as NS

import pytest
import torch

from sglang.srt.mem_cache.storage.granulekv.sparse_batch import run_sparse_batch
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import LayerResidency, Owner, PageKey, Transfer
from sglang.srt.mem_cache.storage.granulekv.sparse_session import Phase


def batch_fixture(*, fail=False):
    """Real shared ledger; CPU stand-ins only for the GPU kernel boundary."""
    ledger = LayerResidency([1, 2, 3])
    key = PageKey('batch', 'shared')
    pool, calls = object(), []
    owners = [Owner('a', 1), Owner('b', 1)]
    for owner in owners:
        ledger.acquire(key, owner, 0, host_ready=True)
    ticket = ledger.begin_transfer(key, Transfer.H2D)
    ledger.complete(ticket, success=True)

    def kernel(q, used_pool, layer, views, *, scale):
        assert used_pool is pool
        assert len(ledger.pages[key].readers) == 2
        assert len(ledger.pages[key].reservations) == 2
        assert views == (1, 3)  # Unequal query lengths, no padding as history.
        calls.append(q.clone())
        def sync():
            if fail:
                raise TimeoutError('GPU completion unknown')
        return NS(output=q * 2, completion=NS(synchronize=sync))

    backends, sessions = [], []
    for owner, count in zip(owners, (1, 3)):
        executor = NS(attention=NS(run=kernel), failed=False)
        session = NS(pool=pool, executor=executor, phase=Phase.RUNNING, counters=Counter())
        request = NS(query_tokens=count, owner=owner)
        def inputs(q, k, v, layer, local, **kwargs):
            return NS(selection=None, page_keys={}), q.reshape(-1, 2, 2), k, v
        def prepare(request, layer, selection, keys, q, k, v, *, rid):
            # The first view must stay pinned, but not yet consuming, while the
            # second request prepares (which may require shared D2H backing).
            assert not ledger.pages[key].readers
            reservation = ledger.reserve_working_set([key])
            return NS(query=q, view=len(q), reservation=reservation)
        def begin(item):
            item.readers = ledger.begin_consume([key])
        def complete(item):
            for t in item.readers:
                ledger.complete(t, success=True)
        def finish(item, output):
            assert not ledger.pages[key].readers
            ledger.release_working_set(item.reservation)
            return NS(output=output)
        session.prepare_layer, session.finish_layer = prepare, finish
        executor.begin_attention, executor.complete_attention = begin, complete
        backend = NS(request=request, executor=session, layer_inputs=inputs)
        backends.append((backend, NS()))
        sessions.append(session)
    return backends, sessions, ledger, calls


def test_ragged_batch_uses_one_kernel_and_retires_all_shared_readers_before_release():
    backends, sessions, ledger, calls = batch_fixture()
    q = torch.arange(16.).reshape(4, 4)
    layer = NS(layer_id=0, scaling=.5, tp_q_head_num=2, v_head_dim=2)
    actual = run_sparse_batch(backends, q, q, q, layer)
    assert torch.equal(actual, q * 2) and len(calls) == 1
    assert not ledger.tickets and not ledger.reservations
    assert sessions[0].counters['attention_multi_request_calls'] == 1
    assert backends[0][0].last_execution.output.shape[0] == 1
    assert backends[1][0].last_execution.output.shape[0] == 3


def test_unknown_batch_completion_retains_every_consumer_and_reservation():
    backends, sessions, ledger, calls = batch_fixture(fail=True)
    q = torch.ones(4, 4)
    with pytest.raises(TimeoutError, match='unknown'):
        run_sparse_batch(backends, q, q, q, NS(layer_id=0, scaling=1))
    assert len(calls) == 1 and len(ledger.tickets) == len(ledger.reservations) == 2
    assert all(s.phase is Phase.FAILED and s.executor.failed for s in sessions)


def test_invalid_batch_span_rejected_before_any_reservation():
    backends, _, ledger, calls = batch_fixture()
    q = torch.ones(3, 4)
    with pytest.raises(RuntimeError, match='spans'):
        run_sparse_batch(backends, q, q, q, NS())
    assert not ledger.reservations and not ledger.tickets and not calls


def test_deferred_batch_retains_shared_readers_until_all_events_finish():
    from sglang.srt.mem_cache.storage.granulekv.sparse_completion import LayerCompletionQueue

    backends, sessions, ledger, calls = batch_fixture()
    queue = LayerCompletionQueue()
    event = NS(ready=False)
    event.query = lambda: event.ready
    event.synchronize = lambda: pytest.fail('non-final layer must not wait on host')
    pool = NS(layer_num=2)
    for session in sessions:
        session.pool = pool
        session.resources = NS(manager=NS(layer_completions=queue))
        session.enqueue_metadata = lambda item: event
        session.executor.enqueue_backup = lambda item, after: event
    # Replace only the kernel boundary; real ledger/readers/reservations stay.
    sessions[0].executor.attention.run = lambda q, *args, **kwargs: NS(
        output=q*2, completion=event)
    q = torch.arange(16.).reshape(4, 4)
    layer = NS(layer_id=0, scaling=.5, tp_q_head_num=2, v_head_dim=2)
    result = run_sparse_batch(backends, q, q, q, layer)
    assert torch.equal(result, q*2)
    assert len(queue.pending) == 1
    assert len(ledger.pages[key := next(iter(ledger.pages))].readers) == 2
    assert len(ledger.pages[key].reservations) == 2
    event.ready = True
    assert queue.progress()
    assert not ledger.tickets and not ledger.reservations
