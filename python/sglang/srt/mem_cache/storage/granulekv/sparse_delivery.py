"""Experiment-only overlap boundary: consume a terminal Decode result before cold admission."""

from time import monotonic


def terminal_candidate(c, running, previous, waiting):
    """Only the overlap lookahead of plain Decode. Never peek at sampled ids."""
    live = [r for r in previous.reqs if not r.finished()]
    if not live or not any(
        len(r.output_ids) + 1 == r.sampling_params.max_new_tokens for r in live
    ):
        return False
    if any(
        r.granulekv_sparse_owner is not c
        or c.requests.get(r.rid) is not r
        or not any(req is r for req in running.reqs)
        or r.to_finish is not None
        or r.is_retracted
        or r.grammar is not None
        for r in live
    ):
        return False
    if waiting.to_finish is not None:
        return False
    match = c.match_request(waiting)
    if match is None:
        return False
    record, history = match
    # A missing host reservation establishes cold work. A reservation alone
    # does not establish readiness; normal admission still checks the pages.
    return any(
        key not in c.resources.host_indices for key in record.keys[: history // 16]
    )


def deliver_terminal(scheduler, running, previous, *, single_events=None):
    """Keep the native queue/result/streamer and owner release as one operation."""
    if (
        previous is None
        or not previous.forward_mode.is_decode()
        or not scheduler.waiting_queue
    ):
        return False
    c = scheduler.tree_cache.granulekv_sparse
    pipe = getattr(c, "restore_pipeline", None)
    if single_events is None:
        if pipe is None or pipe.held is not None:
            return False
        events = pipe.events
    else:
        # TP1 has no held Bubble or collective. Restrict the tested boundary
        # to one pending result and a single retiring Decode.
        if (
            pipe is not None
            or getattr(c, "tp_context", None) is not None
            or len(previous.reqs) != 1
        ):
            return False
        events = single_events
    if not c.overlap_enabled or c.experiment_phase not in ("cold", "hot"):
        return False
    waiting = scheduler.waiting_queue[0]

    def inspect():
        if not terminal_candidate(c, running, previous, waiting):
            return None
        if scheduler.last_batch is not previous or len(scheduler.result_queue) != 1:
            raise RuntimeError("unexpected overlap result boundary")
        pending, _ = scheduler.result_queue[0]
        if (
            not pending.forward_mode.is_decode()
            or not pending.spec_algorithm.is_none()
            or len(pending.reqs) != len(previous.reqs)
            or any(x is not y for x, y in zip(pending.reqs, previous.reqs))
        ):
            raise RuntimeError("result does not own the previous Decode")
        return (waiting.rid, tuple((r.rid, len(r.output_ids)) for r in previous.reqs))

    if single_events is None:
        candidate = c.tp_context.stage("terminal-check", inspect)
        c.tp_context.agree("terminal-delivery", candidate)
    else:
        candidate = inspect()
    if candidate is None:
        return False
    begin = monotonic()
    # process_batch_result synchronizes copy_done before reading sampled IDs.
    # The scheduler sees no last_batch to pop again on this iteration.
    scheduler.process_batch_result(*scheduler.result_queue.popleft())
    scheduler.last_batch = None
    running.filter_batch()
    running.batch_is_full = False
    events.append(
        dict(
            event="delivery",
            begin=begin,
            end=monotonic(),
            rid=waiting.rid,
            rids=[rid for rid, _ in candidate[1]],
        )
    )
    return True
