"""Transient prefix observation for Strata, separate from physical KV ownership.

The caller supplies the engine's live queued/in-flight requests each pass. No
request stays registered after leaving those owner lists, so cancellation and
completion cannot leave ghost dependencies. Ready prefix lengths come only from
native cache matching. A transient tree contains dummy CPU values, never KV.
"""


def inflight_prefills(launched, chunked, result_queue=()):
    """Borrow native owners, including Prefill results not yet processed.

    Overlap can merge the last Prefill into Decode before processing its result,
    removing it from PREFILL_LAUNCHED. The result snapshot still owns its forward.
    This view is rebuilt each admission pass; it never publishes ready KV.
    """
    requests = [*launched, *chunked]
    for batch, _ in result_queue:
        if batch.forward_mode.is_extend():
            requests.extend(batch.reqs)
    return tuple({id(req): req for req in requests}.values())


def partition_delay_hits(waiting, inflight, threshold=100):
    import torch

    from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
    from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey

    if threshold < 1:
        raise ValueError("delay-hit threshold must be positive")
    waiting = tuple(waiting)
    if not waiting:
        return (), ()
    tree = RadixCache.create_simulated()

    def key(req, limit=None):
        ids = req.full_untruncated_fill_ids
        end = req._compute_max_prefix_len(len(ids))
        if limit is not None:
            end = min(end, limit)
        return RadixKey.from_req(req, ids, limit=end)

    def insert(req):
        prefix = key(req)
        tree.insert(
            InsertParams(key=prefix, value=torch.empty(len(prefix), dtype=torch.bool))
        )

    # Borrow engine membership; the actual owner lists and their DMA/forward
    # fences handle release. Never convert these dummy nodes into ready KV.
    for req in inflight:
        if not req.finished():
            insert(req)

    runnable, deferred = [], []
    for req in waiting:
        # Match only far enough past already-ready L1/L2 data to establish a
        # delay hit; short incidental instruction prefixes must not serialize.
        ready = req.num_matched_prefix_tokens
        transient = tree.match_prefix(
            MatchPrefixParams(key=key(req, ready + threshold + 1))
        ).device_prefix_len
        if transient - ready > threshold:
            deferred.append(req)
        else:
            runnable.append(req)
            insert(req)
    return tuple(runnable), tuple(deferred)
