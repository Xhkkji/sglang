"""Monotone client wait estimates in microseconds, never an IO completion signal."""

import math
from dataclasses import dataclass
from operator import index

BINS = ("1", "2-4", "5-16", "17-64", "65+")


@dataclass(frozen=True)
class DemandCost:
    waits: tuple
    h2d_us: float = 0.0

    def __post_init__(self):
        if len(self.waits) != 5 or any(
            not math.isfinite(x) or x < 0 for x in (*self.waits, self.h2d_us)
        ):
            raise ValueError("invalid wait profile")
        if sorted(self.waits) != list(self.waits):
            raise ValueError("wait profile must be monotone")

    @classmethod
    def calibrated(cls, report, profile="tp2-32-all", h2d_us=0.0):
        data = report["profiles"][profile]
        curve = []
        for name in BINS:
            if not data[name]["n"]:
                raise ValueError("incomplete wait calibration")
            curve.append(max(curve[-1] if curve else 0, data[name]["p50_us"]))
        return cls(tuple(curve), h2d_us)

    def wait(self, n):
        n = index(n)
        if n < 0:
            raise ValueError("negative miss count")
        if not n:
            return 0.0
        return self.waits[(n > 1) + (n > 4) + (n > 16) + (n > 64)]

    def saving(self, before, after):
        return self.wait(before) - self.wait(after) - (before - after) * self.h2d_us
