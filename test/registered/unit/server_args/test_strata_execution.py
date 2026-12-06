"""Strata graph gate uses the resolved backend, leaving native routes alone."""

import pytest

from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
from sglang.srt.server_args import ServerArgs


def args(backend, *, bubble=True, overlap=False):
    return ServerArgs(
        model_path="dummy",
        served_model_name="dummy",
        device="cuda",
        chunked_prefill_size=-1,
        page_size=1,
        schedule_policy="strata-balanced",
        enable_hierarchical_cache=True,
        strata_load_compute_ratio=87,
        strata_delay_hit_threshold=100,
        enable_strata_bubble_filling=bubble,
        disable_overlap_schedule=not overlap,
        cuda_graph_config=CudaGraphConfig(
            prefill=PhaseConfig(backend=backend),
            decode=PhaseConfig(backend="full"),
        ),
    )


@pytest.mark.parametrize("backend", ["disabled", "breakable"])
@pytest.mark.parametrize("overlap", [False, True])
def test_supported_prefill_with_decode_graph(backend, overlap):
    args(backend, overlap=overlap).check_server_args()


@pytest.mark.parametrize("backend", ["full", "tc_piecewise"])
def test_bubble_rejects_unvalidated_prefill_dependency_semantics(backend):
    with pytest.raises(AssertionError, match="disabled or breakable"):
        args(backend).check_server_args()
    args(backend, bubble=False).check_server_args()
