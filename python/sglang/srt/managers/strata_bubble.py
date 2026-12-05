"""One retained native prefill batch; no independent KV or request ownership."""


class PrefillHold:
    def __init__(self):
        from sglang.srt.managers.strata_bubble_cost import BubbleCosts

        self.batch = None
        self.costs = BubbleCosts()

    def contains(self, req):
        return self.batch is not None and any(r is req for r in self.batch.reqs)

    def retain(self, batch):
        if self.batch is not None:
            raise RuntimeError("Strata may retain only one prepared prefill")
        if batch.hicache_consumer_index < 0:
            raise ValueError("retained prefill must have a real native load event")
        self.batch = batch

    def choose(self, load_done, can_decode):
        """Resume when ready or no Decode fits capacity AND remaining load slack.

        Falling back before load completion is safe: native per-layer waits
        remain installed. The caller must neither checkpoint nor retire an
        unexecuted held chunk, even if its client has cancelled it.
        """
        batch = self.batch
        if batch is None:
            return None
        if load_done(batch.hicache_consumer_index) or not can_decode():
            self.batch = None
            return batch
        return None
