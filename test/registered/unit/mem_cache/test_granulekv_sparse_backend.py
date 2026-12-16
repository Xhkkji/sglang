from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.mem_cache.storage.granulekv.sparse_backend import (
    GranuleKVSparseBackend, SparseLayerPlan,
)
from sglang.srt.mem_cache.storage.granulekv.sparse_request import SparseRequestState
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import Owner


class Batch:
    batch_size = 1
    forward_mode = ForwardMode.DECODE

    def __getattr__(self, name):
        raise AssertionError(f'backend accessed native metadata: {name}')


def setup():
    request = SparseRequestState(Owner('r', 1), 32, 1)
    request.begin(1)
    calls = []

    def run(state, layer, selection, keys, q, k, v, **kwargs):
        calls.append((layer, selection, keys))
        state.complete_layer(state.owner, state.step, layer)
        return SimpleNamespace(output=q.clone())

    backend = GranuleKVSparseBackend(
        SimpleNamespace(pool=object(), run_layer=run), request,
        lambda layer, q: SparseLayerPlan('selection', {'page': 'key'}),
    )
    return backend, request, calls, RadixAttention(4, 8, 8**-.5, 2, 0)


def test_backend_uses_only_sparse_plan_and_returns_native_shape():
    backend, request, calls, layer = setup()
    fb = Batch()
    backend.init_forward_metadata(fb)
    q, k = torch.randn(1, 32), torch.randn(1, 2, 8)
    assert torch.equal(backend.forward(q, k, k, layer, fb), q)
    assert request.history_tokens == 33 and len(calls) == 1
    with pytest.raises(RuntimeError, match='prepared'):
        backend.forward(q, k, k, layer, fb)


@pytest.mark.parametrize('mode', [m for m in ForwardMode
                                  if m not in (ForwardMode.EXTEND, ForwardMode.DECODE)])
def test_unsupported_modes_do_not_initialize_native_metadata(mode):
    backend, _, calls, _ = setup()
    with pytest.raises(ValueError):
        backend.init_forward_metadata(SimpleNamespace(batch_size=1, forward_mode=mode))
    assert not calls and backend.prepared is None


def test_stale_step_and_nonstandard_attention_are_rejected_before_execution():
    backend, request, calls, layer = setup()
    fb = Batch()
    backend.init_forward_metadata(fb)
    q, k = torch.randn(1, 32), torch.randn(1, 2, 8)
    layer.logit_cap = 1
    with pytest.raises(ValueError):
        backend.forward(q, k, k, layer, fb)
    layer.logit_cap = 0
    request.step += 1
    with pytest.raises(RuntimeError):
        backend.forward(q, k, k, layer, fb)
    with pytest.raises(NotImplementedError):
        backend.init_forward_metadata_out_graph(fb, in_capture=True)
    assert not calls
