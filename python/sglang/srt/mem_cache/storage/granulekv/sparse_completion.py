"""Engine-side completion queue; events retain resources until acknowledgement.

This is not an IO executor or a scheduler. The scheduler/forward owner polls
only outstanding layer groups. Unknown completion keeps the entire group alive.
"""
from collections import deque
from dataclasses import dataclass


@dataclass
class LayerCompletion:
    events: tuple
    finish: object
    keepalive: tuple


class LayerCompletionQueue:
    def __init__(self):
        self.pending = deque()
        self.failed = False
        self.completed = 0
        self.host_waits = 0
        self.max_pending = 0

    def append(self, events, finish, keepalive):
        if self.failed:
            raise RuntimeError('layer completion queue failed')
        self.pending.append(LayerCompletion(tuple(events), finish, tuple(keepalive)))
        self.max_pending = max(self.max_pending, len(self.pending))

    def progress(self, *, wait=False):
        if self.failed:
            raise RuntimeError('layer completion queue failed')
        try:
            while self.pending:
                group = self.pending[0]
                for event in group.events:
                    if not event.query():
                        if not wait:
                            return False
                        self.host_waits += 1
                        event.synchronize()
                # Do not drop retained tensors/tickets if finalization fails.
                group.finish()
                self.pending.popleft()
                self.completed += 1
            return True
        except BaseException:
            self.failed = True
            raise
