"""Offline synthetic geometry tests. No hardware traffic."""

import numpy as np
import pytest

from analyze_io_trace import SLOT, UNIT, summarize
from io_trace import FIELDS


def rows(order):
    a = np.zeros(len(order), dtype=FIELDS)
    a["ssd"] = a["offset"] = np.array(order) * UNIT
    a["size"] = UNIT
    return a


def test_submission_boundaries_and_reorder():
    a = rows([0, 1, 96, 97, 2, 3, 98, 99])
    r = summarize(a)
    assert r["all/original_prp_128"]["commands"] == 4
    assert r["all/slot_prp_128"]["commands"] == 2
    assert r["all/slot_direct_64"]["commands"] == 2
    assert summarize(rows([95, 96]))["all/slot_prp_32"]["commands"] == 2


def test_disjoint_targets_regions_and_holes():
    a = rows(range(8))
    a["region"] = np.arange(8)
    a["gpu"][2:6] = True
    r = summarize(a)
    assert r["all/slot_direct_128"]["commands"] == 8
    assert r["all/slot_prp_128"]["commands"] == 3
    assert r["gpu/slot_prp_64"]["commands"] == 1
    assert r["cpu/slot_prp_64"]["commands"] == 2
    assert summarize(rows([1, 3]))["all/slot_prp_32"]["merged"] == 0


def test_no_false_contiguity():
    a = rows([0, 1])
    a["offset"][1] += SLOT
    assert summarize(a)["all/original_direct_32"]["commands"] == 2
    with pytest.raises(ValueError):
        summarize(rows([0, 0]))
    a["size"][1] = 1
    with pytest.raises(ValueError):
        summarize(a)


def test_trace_respects_captured_lease():
    size = 56 * 1024**3
    last = rows([size // UNIT - 1])
    assert summarize(last, size)["all/original_direct_32"]["commands"] == 1
    with pytest.raises(ValueError):
        summarize(last)
    with pytest.raises(ValueError):
        summarize(rows([size // UNIT]), size)
