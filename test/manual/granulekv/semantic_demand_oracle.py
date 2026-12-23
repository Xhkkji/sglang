"""Analysis only. Labels for a future step must never enter a serving plan."""

import numpy as np


def optimum(sizes, budget, cost, exact_limit=64):
    """Disjoint first uses. Achievable lower bound and per-page relaxation."""
    sizes = sorted(int(n) for n in sizes if n)
    if budget < 0 or any(n < 0 for n in sizes):
        raise ValueError("invalid quota or group")
    total = sum(sizes)
    quota = min(budget, total)
    left = quota
    lower = 0.0
    eliminated = 0
    slopes = []
    for n in sizes:
        used = min(left, n)
        left -= used
        lower += cost.wait(n) - cost.wait(n - used)
        eliminated += int(used == n)
        # A fractional relaxation: bound every partial purchase by the
        # strongest average marginal gain at any smaller bin boundary.
        slope = max(
            (cost.wait(n) - cost.wait(m)) / (n - m) for m in (0, 1, 4, 16, 64) if m < n
        )
        slopes.append((slope, n))
    upper = 0.0
    left = quota
    for slope, n in sorted(slopes, reverse=True):
        used = min(left, n)
        upper += used * slope
        left -= used
    base = sum(cost.wait(n) for n in sizes)
    upper = min(upper, base)
    if total <= exact_limit:
        dp = np.zeros(quota + 1)
        for n in sizes:
            prev = dp.copy()
            for k in range(1, min(n, quota) + 1):
                dp[k:] = np.maximum(dp[k:], prev[:-k] + cost.wait(n) - cost.wait(n - k))
        if not lower - 1e-6 <= dp[-1] <= upper + 1e-6:
            raise AssertionError("invalid bound")
        lower = upper = float(dp[-1])
    return {
        "covered": quota,
        "required": total,
        "eliminated": eliminated,
        "batches": len(sizes),
        "base_us": base,
        "save_lower_us": lower,
        "save_upper_us": upper,
    }
