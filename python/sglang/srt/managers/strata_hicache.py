"""Read-only full-attention HiCache views for Strata batch proposals.

No page allocation, transfers, queue mutation or ownership. All candidates must
be matched through the engine before taking one tree snapshot. The engine must
revalidate admission; these views are not leases and expire after this pass.
Enabled only by the explicit experimental strata-balanced scheduling policy.
"""

import logging
import math
from dataclasses import dataclass, replace
from typing import Hashable, Sequence

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HostSpan:
    # Tree node identity includes the original namespace (salt, adapter, etc.).
    node: Hashable
    start: int  # node-local half-open token offsets
    end: int


@dataclass(frozen=True)
class HiCacheCandidate:
    request_id: str
    context_tokens: int
    device_tokens: int
    compute_tokens: int
    host_spans: tuple[HostSpan, ...]


def snapshot_candidates(requests, tree_core) -> tuple[HiCacheCandidate, ...]:
    """Use native match boundaries, never hash full token prefixes or re-page.

    Supported adapter scope is full-attention native L1/L2. Auxiliary state,
    window pools and external storage require separate accounting before use.
    Matching all requests first is essential: a match can split shared nodes.
    """
    requests = tuple(requests)
    paths = tree_core.collect_path_info([r.best_match_node for r in requests])
    if len(paths) != len(requests):
        raise ValueError("incomplete HiCache tree snapshot")
    result = []
    for req, path in zip(requests, paths):
        if req.mamba_host_hit_length or req.window_host_hit_lengths:
            raise ValueError("Strata full-attention adapter cannot price auxiliary KV")
        context = len(req.origin_input_ids) + len(req.output_ids)
        device = req.prefix_len
        matched = req.num_matched_prefix_tokens
        host_end = min(device + req.host_hit_length, matched)
        if not 0 <= device <= matched <= context or host_end < device:
            raise ValueError("inconsistent native prefix bounds")
        spans = []
        for node in path:
            start = max(device, node.path_start)
            end = min(host_end, node.path_end)
            if start < end:
                spans.append(
                    HostSpan(
                        node.node_id, start - node.path_start, end - node.path_start
                    )
                )
        if sum(s.end - s.start for s in spans) != host_end - device:
            raise ValueError("host match is not covered by the tree snapshot")
        result.append(
            HiCacheCandidate(req.rid, context, device, context - matched, tuple(spans))
        )
    return tuple(result)


def merged_host_spans(candidates: Sequence[HiCacheCandidate]):
    """Deduplicate shared node intervals, including partial end-node matches."""
    by_node = {}
    for candidate in candidates:
        for span in candidate.host_spans:
            if not 0 <= span.start < span.end:
                raise ValueError("invalid host span")
            by_node.setdefault(span.node, []).append((span.start, span.end))
    merged = {}
    for node, intervals in by_node.items():
        spans = []
        for start, end in sorted(intervals):
            if spans and start <= spans[-1][1]:
                spans[-1] = (spans[-1][0], max(end, spans[-1][1]))
            else:
                spans.append((start, end))
        merged[node] = tuple(spans)
    return merged


def host_tokens(candidates: Sequence[HiCacheCandidate]) -> int:
    return sum(
        end - start
        for spans in merged_host_spans(candidates).values()
        for start, end in spans
    )


def bundle_hit(batch: Sequence[HiCacheCandidate], candidate: HiCacheCandidate) -> bool:
    """A positive host prefix entirely covered by the batch adds no new load."""
    existing = merged_host_spans(batch)
    return bool(candidate.host_spans) and all(
        any(
            start <= span.start and end >= span.end
            for start, end in existing.get(span.node, ())
        )
        for span in candidate.host_spans
    )


def native_admission_order(
    requests,
    tree_cache,
    adder,
    match,
    load_compute_ratio,
    *,
    inflight=(),
    delay_hit_threshold=None,
    reorder=None,
):
    """Select against actual admitted shapes; native PrefillAdder owns capacity.

    The ratio is host tokens / compute tokens, measured for this model/hardware.
    A continued chunk contributes its actual compute, but no speculative load.
    Rejections never create a fictitious bundle hit or compute budget.
    """
    from sglang.srt.managers.strata_policy import admission_order

    if not math.isfinite(load_compute_ratio) or load_compute_ratio <= 0:
        raise ValueError("Strata needs a positive calibrated load/compute ratio")
    requests = tuple(requests)
    for req in requests:
        match(req)
    if delay_hit_threshold is not None:
        from sglang.srt.managers.strata_delay_hit import partition_delay_hits

        requests, deferred = partition_delay_hits(
            requests, inflight, delay_hit_threshold
        )
        if deferred:
            # Keep deferred followers ahead for the next round. Their leader
            # either runs this round or remains in native in-flight ownership.
            reorder((*deferred, *requests))
            logger.debug("Strata delay-hit defers %s", [req.rid for req in deferred])
    views = snapshot_candidates(requests, tree_cache.tree_core)
    by_id = {r.rid: view for r, view in zip(requests, views)}

    def admitted():
        result = []
        for req in adder.can_run_list:
            view = by_id.get(req.rid)
            if view is None:  # Already-admitted continued prefill chunk.
                view = HiCacheCandidate(
                    req.rid,
                    len(req.full_untruncated_fill_ids),
                    req.prefix_len,
                    req.extend_len,
                    (),
                )
            result.append(replace(view, compute_tokens=req.extend_len))
        return tuple(result)

    def loading_bound(batch, req):
        view = by_id[req.rid]
        # Price only compute available in THIS batch, not the uncomputed tail
        # of a chunked request. The engine still chooses the final chunk shape.
        compute = min(view.compute_tokens, max(0, adder.rem_input_tokens))
        if adder.rem_chunk_tokens is not None:
            compute = min(compute, max(0, adder.rem_chunk_tokens))
        work = sum(r.compute_tokens for r in batch) + compute
        return host_tokens((*batch, view)) > load_compute_ratio * work

    order = admission_order(
        requests,
        admitted=admitted,
        bundle_hit=lambda batch, req: bundle_hit(batch, by_id[req.rid]),
        loading_bound=loading_bound,
    )

    def iterate():
        for req in order:
            if logger.isEnabledFor(logging.DEBUG):
                logger.debug(
                    "Strata proposes %s after admitted %s",
                    req.rid,
                    [r.rid for r in adder.can_run_list],
                )
            yield req

    return iterate()
