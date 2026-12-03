"""Sparse destination policy; neither native HiCache policy nor page ownership."""

from dataclasses import dataclass


@dataclass(frozen=True)
class FixedLayerPlacement:
    """Reuse completed copies first; split only SSD misses by fixed layer."""

    direct_layers: frozenset[int]

    def source(self, layer, ledger, key):
        source = ledger.source(key)
        if source == "ssd":
            return "ssd_gpu" if layer in self.direct_layers else "ssd_cpu"
        return source
