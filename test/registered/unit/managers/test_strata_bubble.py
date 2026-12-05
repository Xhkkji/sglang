from types import SimpleNamespace

import pytest

from sglang.srt.managers.strata_bubble import PrefillHold


def test_hold_only_one_batch_and_preserve_request_identity():
    req = object()
    batch = SimpleNamespace(reqs=[req], hicache_consumer_index=2)
    hold = PrefillHold()
    hold.retain(batch)
    assert hold.contains(req) and not hold.contains(object())
    with pytest.raises(RuntimeError, match="only one"):
        hold.retain(batch)
    assert hold.choose(lambda index: False, lambda: True) is None
    assert hold.batch is batch and hold.contains(req)
    assert hold.choose(lambda index: index == 2, lambda: True) is batch
    assert hold.batch is None and not hold.contains(req)


def test_capacity_or_no_decode_falls_back_to_native_layer_waits():
    hold = PrefillHold()
    batch = SimpleNamespace(reqs=[object()], hicache_consumer_index=1)
    hold.retain(batch)
    assert hold.choose(lambda index: False, lambda: False) is batch
    assert hold.batch is None


def test_no_fake_event_and_cancelled_request_stays_owned_until_consumed():
    hold = PrefillHold()
    with pytest.raises(ValueError, match="real native load"):
        hold.retain(SimpleNamespace(hicache_consumer_index=-1))
    req = SimpleNamespace(cancelled=False)
    batch = SimpleNamespace(reqs=[req], hicache_consumer_index=0)
    hold.retain(batch)
    req.cancelled = True
    assert hold.choose(lambda index: False, lambda: True) is None
    assert hold.contains(req)  # cancellation is not permission to free DMA targets
    assert hold.choose(lambda index: True, lambda: False) is batch
    assert batch.reqs == [req]  # normal engine result/abort processing retires it


def test_retained_batch_blocks_idle_flush_and_is_visible_to_cancellation():
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.test.test_utils import published_topology

    scheduler = Scheduler.__new__(Scheduler)
    scheduler.strata_prefill_hold = PrefillHold()
    batch = SimpleNamespace(reqs=[object()], hicache_consumer_index=0)
    scheduler.strata_prefill_hold.retain(batch)
    scheduler.running_batch = scheduler.last_batch = None
    scheduler.enable_continuous_input_polling = False
    assert not scheduler.is_fully_idle()
    with published_topology():
        assert batch in scheduler._collect_inflight_batches()
