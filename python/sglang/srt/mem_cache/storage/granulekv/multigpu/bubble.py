"""TP2 experiment: one decode while the two issued Mix windows load.

Adapt the native Strata retained-batch contract. The existing coordinator
retains the real request row and page leases, including on the abort path.
"""

from dataclasses import dataclass
from statistics import median
from time import perf_counter

from .pipeline import EarlyRestore


@dataclass(frozen=True)
class Opportunity:
    eligible: bool
    remaining: float
    decode: float
    reason: str


def choose(peers):
    if len(peers) != 2 or not all(p.eligible for p in peers):
        return False
    return min(p.remaining for p in peers) >= max(p.decode for p in peers) > 0


def estimate(states, samples, now, read_limit):
    """Conservative g202 estimate limited to two real pending mixed reads.

    31,200 cold tokens measured ~0.45s from the second descriptor plan.
    Reserve setup/first-layer work. A hot or already-completed pair has
    no calibrated exposure. Unknown B1 shapes run the original Extend.
    """
    if len(states) != 2 or any(s.failed for s in states):
        raise RuntimeError("invalid early read pair")
    if any(
        s.done or s.host_ready or not s.cpu_bytes or not s.gpu_bytes for s in states
    ):
        return Opportunity(False, 0, 0, "no_cold_pair")
    if read_limit not in (32, 128):
        return Opportunity(False, 0, 0, "uncalibrated")
    if len(samples) < 3:
        return Opportunity(False, 0, 0, "unknown_decode")
    seconds = median(samples[-5:]) * 1.05
    size = sum(s.cpu_bytes + s.gpu_bytes for s in states)
    # Lower than the observed ~450/384ms. Deduct arm, rank skew and
    # scheduler work already spent since the second window started.
    budget = 0.44 if read_limit == 32 else 0.37
    remaining = max(
        0, budget * min(1, size / (1949 * 8 * 32768)) - (now - states[-1].queued_at)
    )
    return Opportunity(True, remaining, seconds, "estimate")


class BubbleRestore(EarlyRestore):
    held = None

    def _offer(self, c, req, windows, running):
        ss = c.sessions[req.rid]
        states = [w.snapshot(ss.prefetch) for w in windows]
        if any(s.failed for s in states):
            raise RuntimeError("asynchronous restore failed")
        old = running.reqs[0]
        other = c.sessions.get(old.rid)
        if (
            running.is_prefill_only
            or old is req
            or old.finished()
            or old.to_finish is not None
            or req.to_finish is not None
            or other is None
            or other.state.cancelled
            or old.granulekv_sparse_owner is not c
            or other.state.query_tokens is not None
            or other.state.history_tokens + 1 > other.resources.max_tokens
            or old.sampling_params.max_new_tokens - len(old.output_ids) <= 2
            or other.resources.closed
            or ss.resources.closed
            or len(c.resources.active) != 2
        ):
            return Opportunity(False, 0, 0, "no_independent_decode")
        # Both rows already hold the full shared working-set admission budget.
        # Never depend on a new request allocation or another request's IO.
        if any(
            other.state.owner in ss.resources.gpu.ledgers[i].pages[t.key].owners
            for w in windows
            if w.window.mixed is not None
            for i, t in w.window.mixed.io_tickets
        ):
            return Opportunity(False, 0, 0, "shared_pending")
        bucket = (other.state.history_tokens - 1) // 4096
        samples = [
            e["end"] - e["begin"]
            for e in self.events
            if e["event"] == "forward"
            and e["mode"] == "DECODE"
            and e["rids"] == [old.rid]
            and (e["lengths"][0] - 1) // 4096 == bucket
        ]
        return self.budget(c, ss, windows, states, samples)

    def budget(self, c, session, windows, states, samples):
        return estimate(states, samples, perf_counter(), c.runtime.connector.read_limit)

    def decide(self, c, batch, running, reads):
        if self.held is not None:
            raise RuntimeError("a prepared batch is already held")
        if len(batch.reqs) != 1 or len(running.reqs) != 1:
            return batch, running
        req = batch.reqs[0]
        windows = reads[req.rid]
        if not self.try_step(c, req, windows, running, "decision"):
            return batch, running
        self.held = (batch, windows)
        self.held_steps = 1
        self.held_peer = running.reqs[0]
        return None, running

    def try_step(self, c, req, windows, running, event):
        offer = c.tp_context.stage(
            "bubble-offer", lambda: self._offer(c, req, windows, running)
        )
        peers = c.tp_context.gather("bubble-estimate", offer)
        use = choose(peers)
        self.events.append(
            dict(
                event=event,
                rid=req.rid,
                old=running.reqs[0].rid,
                generation=windows[0].owner.generation,
                at=perf_counter(),
                decision="hold" if use else "extend",
                reason=[p.reason for p in peers],
                remaining=min(p.remaining for p in peers),
                cost=max(p.decode for p in peers),
            )
        )
        return use

    max_steps = 1

    def resume(self, c, scheduler, running):
        batch, windows = self.held
        req = batch.reqs[0]

        def check():
            s = c.sessions[req.rid]
            if (
                req.granulekv_sparse_owner is not c
                or c.requests.get(req.rid) is not req
                or s.resources.closed
                or s.resources.owner != windows[0].owner
                or any(w.snapshot(s.prefetch).failed for w in windows)
            ):
                raise RuntimeError("lost retained batch or failed IO")
            return req.to_finish is not None

        cancel = c.tp_context.stage("bubble-resume", check)
        c.tp_context.agree(
            "bubble-release", (req.rid, windows[0].owner.generation, cancel)
        )
        if not cancel and self.held_steps < self.max_steps:
            same = len(running.reqs) == 1 and running.reqs[0] is self.held_peer
            c.tp_context.agree(
                "bubble-recheck-peer", (self.held_peer.rid, self.held_steps, same)
            )
            if same and self.try_step(c, req, windows, running, "recheck"):
                self.held_steps += 1
                return None, running
        self.events.append(
            dict(
                event="resume",
                rid=req.rid,
                at=perf_counter(),
                decision="cancel" if cancel else "resume",
            )
        )
        if cancel:
            from sglang.srt.managers.scheduler import _make_abort_req

            c.release(req)
            scheduler.ipc_channels.send_to_tokenizer.send_output(
                _make_abort_req(req), req
            )
            batch = None
        self.held = self.held_peer = None
        return batch, running

    def before_release(self, c, req):
        if self.held is None:
            return
        batch, windows = self.held
        old = batch.reqs[0]
        if old is req:
            # release() itself now drains the retained session (abort/shutdown).
            self.held = self.held_peer = None
            return

        # Unexpected early termination of the independent Decode. The shared
        # retirement gate requires *all* ledgers to have no live transfers.
        # Keep the completed windows for the retained batch's before_layer.
        def quiesce():
            p = c.sessions[old.rid].prefetch
            for w in windows:
                if w.snapshot(p).failed:
                    raise RuntimeError("cannot retire peer while IO failed")
                p._complete(w.window)
                for layer, reservation in w.window.reservations.items():
                    p.lease.ledgers[layer].release_working_set(reservation)
                w.window.reservations.clear()

        c.tp_context.stage("retained-peer-quiesce", quiesce)
