"""Read-only full-attention HiCache views for Strata batch proposals.

No page allocation, transfers, queue mutation or ownership. All candidates must
be matched through the engine before taking one tree snapshot. The engine must
revalidate admission; these views are not leases and expire after this pass.
This module is not yet wired into the production scheduler.
"""

from dataclasses import dataclass
from typing import Hashable, Sequence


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
