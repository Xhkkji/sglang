"""Dense route selection, including CPU-hot and resource-pressure cases."""

import importlib.util
from array import array
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.mem_cache.base_prefix_cache import MatchResult
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage.granulekv.coordinator import GranuleKVCoordinator
from sglang.srt.mem_cache.storage.granulekv.policy import GranuleKVPolicy
from sglang.srt.mem_cache.storage.granulekv.store import BlockStore
from sglang.srt.mem_cache.utils import get_hash_str


@pytest.mark.parametrize("hot", [False, True])
@pytest.mark.parametrize("gpu_tokens", [0, 16])
@pytest.mark.parametrize("ssd_hit", [False, True])
@pytest.mark.parametrize("host_space", [False, True])
def test_dense_never_uses_cpu_as_history_source(hot, gpu_tokens, ssd_hit, host_space):
    obj = GranuleKVCoordinator.__new__(GranuleKVCoordinator)
    obj.policy = GranuleKVPolicy("dense")
    obj.hits, obj.writes = {}, []
    obj.runtime = SimpleNamespace(store=BlockStore(4), check=lambda: None)
    root = SimpleNamespace(parent=None)
    ancestor = SimpleNamespace(
        parent=root, id=1, backuped=True, write_through_pending_id=None
    )
    obj.cache = SimpleNamespace(
        page_size=16,
        resolve_node_handle=lambda node: root if node == 0 else ancestor,
        host_pool_group=SimpleNamespace(
            alloc=lambda n: torch.arange(n) if host_space else None,
            free=lambda _: None,
        ),
    )
    obj.backup = lambda nodes: None
    key = RadixKey(array("q", range(48)))
    keys = get_hash_str(key, None, page_size=16)[gpu_tokens // 16 :]
    if ssd_hit:
        obj.runtime.store.commit(obj.runtime.store.reserve(keys), True)
    device_node = int(bool(gpu_tokens))
    result = MatchResult(
        device_indices=torch.arange(gpu_tokens),
        last_device_node=device_node,
        last_host_node=2 if hot else device_node,
        best_match_node=2 if hot else device_node,
        host_hit_length=48 - gpu_tokens if hot else 0,
        full_kv_hit_length=48 if hot else gpu_tokens,
    )
    actual = obj.match(key, SimpleNamespace(rid="r"), result)
    assert torch.equal(actual.device_indices, result.device_indices)
    assert actual.best_match_node == device_node
    if ssd_hit and host_space:
        assert obj.has_hit("r")
        assert actual.host_hit_length == 48 - gpu_tokens
        assert obj.hits["r"].device_length == gpu_tokens
        assert obj.hits["r"].keys == keys
    else:
        assert not obj.has_hit("r")
        assert actual.host_hit_length == 0
        assert actual.last_host_node == device_node
        assert actual.full_kv_hit_length == gpu_tokens
        assert not obj.runtime.store.leases


def test_policy_defaults_and_invalid_values(monkeypatch):
    monkeypatch.delenv("SGLANG_GRANULEKV_POLICY", raising=False)
    assert GranuleKVPolicy.from_env().name == "mix"
    monkeypatch.setenv("SGLANG_GRANULEKV_POLICY", "dense")
    assert GranuleKVPolicy.from_env().direct_layers(28) == 28
    monkeypatch.setenv("SGLANG_GRANULEKV_POLICY", "typo")
    with pytest.raises(ValueError, match="Unknown"):
        GranuleKVPolicy.from_env()


def test_mix_keeps_original_cpu_match():
    result = MatchResult(torch.arange(16), 1, 2, 2, host_hit_length=16)
    assert GranuleKVPolicy("mix").match_result(result) is result
    assert GranuleKVPolicy("mix").direct_layers(28) == 4


@pytest.mark.parametrize("salted", [False, True])
def test_dense_unsupported_namespace_recomputes_without_cpu_restore(salted):
    obj = GranuleKVCoordinator.__new__(GranuleKVCoordinator)
    obj.policy = GranuleKVPolicy("dense")
    obj.hits = {}
    obj.runtime = SimpleNamespace(store=BlockStore(2))
    obj.poll = lambda: None
    key = RadixKey(array("q", range(32)), "adapter" if not salted else None)
    if salted:
        key.cache_salt = "tenant"
    result = MatchResult(torch.arange(16), 1, 2, 2, host_hit_length=16)
    actual = obj.match(key, SimpleNamespace(rid="r"), result)
    assert actual.host_hit_length == 0
    assert actual.best_match_node == actual.last_host_node == 1
    assert actual.device_indices.numel() == 16


def test_launcher_defaults_and_policy_validation():
    path = Path(__file__).resolve().parents[4] / "scripts/run_cache_backend.py"
    spec = importlib.util.spec_from_file_location("cache_launcher_policy_test", path)
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    default = launcher.parse_args([])
    assert (default.mode, default.policy) == ('sglang', 'native')
    assert launcher.parse_args(["granulekv"]).policy == "dense"
    assert launcher.parse_args(["granulekv", "--policy", "dense"]).policy == "dense"
    with pytest.raises(SystemExit):
        launcher.parse_args(["native", "--policy", "dense"])
