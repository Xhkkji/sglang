from array import array

from sglang.srt.managers.req import Req
from sglang.srt.managers.strata_delay_hit import partition_delay_hits
from sglang.srt.sampling.sampling_params import SamplingParams


def test_overlap_prefill_snapshot_survives_merge_and_expires_after_result():
    from types import SimpleNamespace as NS

    from sglang.srt.managers.strata_delay_hit import inflight_prefills

    leader, chunk, decode = object(), object(), object()
    prefill_snapshot = NS(reqs=[leader], forward_mode=NS(is_extend=lambda: True))
    decode_snapshot = NS(reqs=[decode], forward_mode=NS(is_extend=lambda: False))
    queue = [(prefill_snapshot, object()), (decode_snapshot, object())]
    assert inflight_prefills([leader], [chunk], queue) == (leader, chunk)
    # Native merging removes the launched owner before processing the result.
    assert inflight_prefills([], [chunk], queue) == (chunk, leader)
    queue.pop(0)
    assert inflight_prefills([], [chunk], queue) == (chunk,)


def req(rid, body=None, salt=None, ready=0):
    r = Req(
        rid,
        "",
        array("q", body if body is not None else range(512)),
        SamplingParams(),
        cache_salt=salt,
    )
    r.init_next_round_input()
    r.num_matched_prefix_tokens = ready
    return r


def test_in_queue_becomes_inflight_then_native_ready():
    a, follower = req("a"), req("follower")
    assert partition_delay_hits([a, follower], []) == ((a,), (follower,))
    assert partition_delay_hits([follower], [a]) == ((), (follower,))
    # Native completed chunk is partially ready; the rest still belongs to a.
    follower.num_matched_prefix_tokens = 200
    assert partition_delay_hits([follower], [a]) == ((), (follower,))
    # The last ready chunk satisfies the prefix: no stale transient deferral.
    follower.num_matched_prefix_tokens = 511
    assert partition_delay_hits([follower], []) == ((follower,), ())


def test_cancelled_owner_and_request_id_reuse_leave_no_ghost_prefix():
    a, b = req("owner"), req("follower")
    assert partition_delay_hits([b], [a]) == ((), (b,))
    # The engine removes an aborted owner; no separate deregistration protocol.
    assert partition_delay_hits([b], []) == ((b,), ())
    replacement = req("owner", range(1000, 1512))
    assert partition_delay_hits([b], [replacement]) == ((b,), ())


def test_native_namespace_and_threshold_are_preserved():
    a, other = req("a", salt="tenant-a"), req("other", salt="tenant-b")
    assert partition_delay_hits([other], [a]) == ((other,), ())
    # Exactly 100 incidental prefix tokens are allowed; more than 100 defer.
    a = req("a")
    incidental = req("incidental", list(range(100)) + [999] * 412)
    shared = req("shared", list(range(101)) + [999] * 411)
    assert partition_delay_hits([incidental], [a]) == ((incidental,), ())
    assert partition_delay_hits([shared], [a]) == ((), (shared,))


def test_host_ready_bundle_is_not_a_delay_hit_and_fifo_is_stable():
    a, b = req("a", ready=511), req("b", ready=511)
    cold_a = req("cold-a", range(1000, 1512))
    cold_b = req("cold-b", range(1000, 1512))
    unrelated = req("unrelated", range(2000, 2512))
    assert partition_delay_hits([a, cold_a, b, cold_b, unrelated], []) == (
        (a, cold_a, b, unrelated),
        (cold_b,),
    )
