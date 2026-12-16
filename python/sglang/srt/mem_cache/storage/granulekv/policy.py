"""Read placement only; allocations, ownership and I/O stay in the engine."""

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class GranuleKVPolicy:
    name: str = "mix"

    def __post_init__(self):
        if self.name not in ("dense", "mix"):
            raise ValueError(f"Unknown GranuleKV policy: {self.name}")

    @classmethod
    def from_env(cls):
        return cls(os.environ.get("SGLANG_GRANULEKV_POLICY", "mix"))

    def direct_layers(self, layers):
        return layers if self.name == "dense" else min(4, layers)

    def match_result(self, result):
        if self.name != "dense":
            return result
        # Keep GPU hits, but do not let a CPU-only node become an L2 load anchor.
        # SSD misses (including unsupported namespaces) must recompute in Dense.
        return result._replace(
            last_host_node=result.last_device_node,
            best_match_node=result.last_device_node,
            host_hit_length=0,
            full_kv_hit_length=result.device_indices.numel(),
        )
