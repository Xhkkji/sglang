from types import SimpleNamespace as NS

import pytest

from sglang.srt.mem_cache.storage.granulekv.multigpu.read_clock import (
    REFERENCE_BYTES,
    ReadClock,
    pending_seconds,
)


def window(t):
    return NS(
        failed=False,
        done=False,
        host_ready=False,
        gpu_ready=False,
        cpu_bytes=REFERENCE_BYTES - 1024,
        gpu_bytes=1024,
        queued_at=0,
        submitted_at=t,
    )


def test_constructor_or_queue_delay_is_not_service_time():
    a, b = window(1), window(1.01)
    assert pending_seconds([a, b], 1.02, 32)[0] == pytest.approx(0.38)
    assert pending_seconds([a, b], 1.02, 128)[0] == pytest.approx(0.32)
    assert pending_seconds([a, b], 1.02, 16)[0] == 0
    b.submitted_at = None
    assert pending_seconds([a, b], 1.02, 32)[0] == pytest.approx(0.18)
    a.host_ready = True
    assert pending_seconds([a, b], 1.02, 32)[0] == 0
    a.failed = True
    with pytest.raises(RuntimeError):
        pending_seconds([a, b], 1.02, 32)


def test_client_submission_and_completion_are_separate():
    c = ReadClock()
    assert not c.submitted.is_set()
    c.submit(NS(request_id=13, submitted_at=c.enqueued + 0.01))
    assert c.submitted.is_set() and c.record()["request_id"] == 13
    c.observe(NS(gpu_ready=True, host_ready=False))
    first = c.gpu
    assert first and not c.host and not c.complete
    c.observe(NS(gpu_ready=True, host_ready=True))
    assert first == c.gpu and c.host >= c.gpu and not c.complete


def test_two_ranks_keep_independent_submission_times():
    # The early rank has already consumed almost its entire service budget.
    def left(sent):
        return pending_seconds([window(sent), window(sent + 0.01)], 1.5, 32)[0]

    assert left(1.49) > 0.3
    assert min(left(1.49), left(1.0)) == 0


def test_four_windows_never_include_unsubmitted_service_or_recount_host():
    a, b, c, d = window(1), window(1.02), window(1.14), window(None)
    a.host_ready = True
    a.host_observed_at = 1.17
    assert pending_seconds([a, b, c, d], 1.3, 32)[0] == pytest.approx(0.27)
    d.submitted_at = 1.21
    assert pending_seconds([a, b, c, d], 1.3, 32)[0] == pytest.approx(0.47)
    for s in [b, c, d]:
        s.host_observed_at = 1.29
        s.done = True
    assert pending_seconds([a, b, c, d], 1.3, 32)[0] == 0
