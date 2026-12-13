import pytest

from sglang.srt.mem_cache.storage.granulekv.sparse_execution import acknowledge
from sglang.srt.mem_cache.storage.granulekv.sparse_admission import (
    RequestExceedsSparseCapacity, SparseAdmissionController,
)
from sglang.srt.mem_cache.storage.granulekv.sparse_policy import SparseConfig
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import (
    LayerResidency, Owner, PageKey, Transfer,
)


def test_sparse_storage_identity_includes_namespace_but_not_request_owner():
    first = PageKey('model-a/fp16/v1', 'page-7')
    shared = PageKey('model-a/fp16/v1', 'page-7', Owner('request-b', 9))
    different = PageKey('model-b/fp16/v1', 'page-7')
    assert first.storage_key == shared.storage_key
    assert first.storage_key != different.storage_key


def admission(host=1024, gpu=20):
    return SparseAdmissionController(host_page_capacity=host, gpu_page_capacity=gpu,
        config=SparseConfig(budget=2), query_heads=4, max_query_tokens=16)


def test_admission_waits_without_changing_native_scheduler_state_and_releases_by_generation():
    controller = admission()
    first = controller.try_admit('a', 3, prompt_tokens=2048, max_output_tokens=32)
    assert first == controller.try_admit('a', 3, prompt_tokens=2048, max_output_tokens=32)
    assert not controller.allows_retraction('a', 3)
    # Host quota fits two, GPU quota fits only one. The second request waits.
    assert controller.try_admit('b', 1, prompt_tokens=2048, max_output_tokens=32) is None
    assert controller.host_reserved == first.host_pages
    controller.release('a', 3)
    second = controller.try_admit('b', 1, prompt_tokens=2048, max_output_tokens=32)
    assert second is not None and controller.allows_retraction('a', 3)
    with pytest.raises(RuntimeError, match='generation'):
        controller.release('b', 2)
    controller.release('b', 1)
    assert (controller.host_reserved, controller.gpu_reserved) == (0, 0)


def test_individually_oversized_sparse_request_is_rejected_instead_of_waiting_forever():
    with pytest.raises(RequestExceedsSparseCapacity, match='host/gpu pages'):
        admission(host=100).try_admit('long', 1, prompt_tokens=2000, max_output_tokens=100)


def pending():
    ledger = LayerResidency([1, 2])
    owner = Owner('r', 2)
    keys = [PageKey('mix', str(i)) for i in range(2)]
    for i, key in enumerate(keys):
        ledger.acquire(key, owner, i, host_ready=True)
    return ledger, [ledger.begin_transfer(key, Transfer.H2D) for key in keys]


def test_timeout_retains_all_destinations_until_a_real_completion():
    ledger, tickets = pending()

    def timeout():
        raise TimeoutError('completion unknown')

    with pytest.raises(TimeoutError):
        acknowledge(ledger, tickets, timeout)
    assert len(ledger.tickets) == 2
    assert all(p.pending and not p.gpu_ready for p in ledger.pages.values())
    acknowledge(ledger, tickets, lambda: None)
    assert not ledger.tickets and all(p.gpu_ready for p in ledger.pages.values())


def test_mixed_generation_completion_is_rejected_without_partial_publication():
    ledger, tickets = pending()
    _, other = pending()
    with pytest.raises(RuntimeError, match='stale'):
        acknowledge(ledger, [tickets[0], other[1]], lambda: None)
    assert len(ledger.tickets) == 2
    assert not any(p.gpu_ready for p in ledger.pages.values())


def test_duplicate_completion_cannot_partially_publish_a_group():
    ledger, tickets = pending()
    with pytest.raises(ValueError, match='duplicate'):
        acknowledge(ledger, [tickets[0], tickets[0]], lambda: None)
    assert len(ledger.tickets) == 2
    assert not any(p.gpu_ready for p in ledger.pages.values())


def test_storage_key_is_lazy_per_instance_and_pickle_safe(monkeypatch):
    import hashlib
    import pickle
    from types import SimpleNamespace
    from unittest.mock import Mock

    from sglang.srt.mem_cache.storage.granulekv import sparse_residency

    digest = Mock(wraps=hashlib.sha256)
    monkeypatch.setattr(sparse_residency, "hashlib", SimpleNamespace(sha256=digest))
    keys = [PageKey("模型/TP2/rank0", f"page-{i}:chunk-7") for i in range(8191)]
    assert digest.call_count == 0
    first = [key.storage_key for key in keys]
    for _ in range(47):
        assert [key.storage_key for key in keys] == first
    assert digest.call_count == len(keys)
    key = keys[0]
    expected = hashlib.sha256(key.namespace.encode() + b"\0" + key.identity.encode())
    assert first[0] == f"granulekv-sparse-v1:{expected.hexdigest()}"
    restored = pickle.loads(pickle.dumps(key))
    assert key == restored and hash(key) == hash(restored)
    assert restored.storage_key == key.storage_key
    assert digest.call_count == len(keys) + 1
    assert PageKey("模型/TP2/rank1", key.identity).storage_key != first[0]
    assert PageKey(key.namespace, "page-0:chunk-8").storage_key != first[0]
