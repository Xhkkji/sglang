"""Timing for TP2 experiment reads. No authority to publish or retire KV."""

from threading import Event
from time import monotonic


class ReadClock:
    """One worker writes. The scheduler reads after submission or at idle."""

    def __init__(self):
        self.enqueued = monotonic()
        self.submitted = Event()
        self.request_id = self.sent = self.gpu = self.host = self.complete = None

    def submit(self, handle):
        self.request_id = handle.request_id
        self.sent = handle.submitted_at
        self.submitted.set()

    def observe(self, status):
        if status.gpu_ready and self.gpu is None:
            self.gpu = monotonic()
        if status.host_ready and self.host is None:
            self.host = monotonic()

    def record(self):
        return dict(
            enqueued=self.enqueued,
            request_id=self.request_id,
            submitted=self.sent,
            gpu_ready_at=self.gpu,
            host_ready_at=self.host,
            complete=self.complete,
        )


# g202, two simultaneous TP ranks, full 1,949-page windows. The
# service budget starts at client submission, never at Python construction.
REFERENCE_BYTES = 1949 * 4 * 32768
WINDOW_SECONDS = {32: 0.200, 128: 0.170}


def pending_seconds(states, now, limit):
    """FIFO service estimate. Exclude unsent work and observed completions.

    Anchor each uninterrupted run to its first actual submission. A late
    submission can introduce idle time, not an additional service credit.
    """
    if limit not in WINDOW_SECONDS:
        return 0, "uncalibrated"
    finish = 0
    observed = 0
    # With four queued windows the third may have been submitted long
    # before either predecessor completed. Account for that backlog once.
    for s in states:
        if s.failed:
            raise RuntimeError("failed early window")
        if not s.cpu_bytes or not s.gpu_bytes:
            continue
        if s.submitted_at is None or s.submitted_at > now:
            continue
        size = min(1, (s.cpu_bytes + s.gpu_bytes) / REFERENCE_BYTES)
        deadline = max(finish, s.submitted_at) + WINDOW_SECONDS[limit] * size
        if s.done or s.host_ready:
            if len(states) == 4 and s.host_observed_at is not None:
                finish = max(finish, min(deadline, s.host_observed_at, now))
            continue
        finish = deadline
        observed += 1
    if not observed:
        return 0, "no_submitted_mix"
    return max(0, finish - now), "submitted"
