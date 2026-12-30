"""Rank-local diagnostic data only. No transfer, lease or prediction authority."""

from time import perf_counter_ns

import numpy as np


def heads(scores, ranked, start):
    """Detach compact exact selector output without retaining the full score tensor."""
    idx = ranked[:, :64]
    return (idx + start).short(), scores.gather(1, idx).float()


class Capture:
    def __init__(self):
        self.rows = {}

    def plan(self, original, session, layer, query):
        selector = session.selector
        key = session.state.step, layer
        stamp = perf_counter_ns()
        if key in self.rows or getattr(selector, "rank_observer", None) is not None:
            raise RuntimeError("overlapping Agent selection")

        def observe(scores, ranked, start):
            self.rows[key] = (*heads(scores, ranked, start), stamp)

        selector.rank_observer = observe
        try:
            result = original(session, layer, query)
        finally:
            del selector.rank_observer
        if key not in self.rows:
            raise ValueError("semantic tracing requires historical candidates")
        return result

    def save(self, path, rows):
        import torch

        keys = sorted(rows)
        if keys != sorted(self.rows):
            raise RuntimeError("incomplete semantic trace")
        page, score, t = zip(*(self.rows[k] for k in keys))
        np.savez(
            path,
            keys=np.asarray(keys, dtype=np.int32),
            page=torch.stack(page).cpu().numpy(),
            score=torch.stack(score).cpu().numpy(),
            start_ns=np.asarray(t),
        )
        self.rows.clear()


def collect_means(table, layer, start, k, backend):
    """Pool actual native K before cache reset, averaging tokens and local KV heads."""
    keys = k.view(-1, backend.num_kv_heads, backend.head_size)
    parts = table.setdefault(layer, [])
    if start != sum(len(x) for x in parts) * 16:
        raise ValueError("unaligned or noncontiguous seed chunks")
    n = len(keys) // 16
    parts.append(
        keys[: n * 16]
        .reshape(n, 16, backend.num_kv_heads, backend.head_size)
        .float()
        .mean((1, 2))
        .half()
    )


def save_means(path, table, layers, pages):
    import torch

    values = torch.stack([torch.cat(table[i])[:pages] for i in range(layers)])
    if values.shape[1] != pages:
        raise ValueError("incomplete seed means")
    np.save(path, values.cpu().numpy())
    table.clear()
