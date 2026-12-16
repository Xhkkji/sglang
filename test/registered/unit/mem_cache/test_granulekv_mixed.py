"""Mixed I/O contracts without CUDA or SSD access."""

from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.mem_cache.storage.granulekv.coordinator import GranuleKVCoordinator, Hit
from sglang.srt.mem_cache.storage.granulekv.layout import (
    Layout,
    Region,
    mixed_descriptors,
)
from sglang.srt.mem_cache.storage.granulekv.policy import GranuleKVPolicy
from sglang.srt.mem_cache.storage.granulekv.runtime import (
    GranuleKVRuntime,
    RestoreState,
)
from sglang.srt.mem_cache.storage.granulekv.storage import GranuleKVStorage
from sglang.srt.mem_cache.storage.granulekv.store import BlockStore


def layout(region, layers=6):
    obj = Layout.__new__(Layout)
    obj.page_size, obj.layers = 16, layers
    obj.regions = [
        [(Region(0, 65536, region), 0, 256, 4096, 256)] for _ in range(layers)
    ]
    obj.layer_bytes, obj.page_bytes = [4096] * layers, 4096 * layers
    return obj


def test_mixed_requests_cover_each_layer_once_and_mix_first_wave():
    gpu, host = layout(1), layout(2)
    descriptors = mixed_descriptors(
        gpu, host, torch.arange(16), torch.arange(32, 48), [3], 4096, 4
    )
    assert descriptors["region_ids"][:2] == [1, 2]
    assert descriptors["region_ids"].count(1) == 4
    assert descriptors["region_ids"].count(2) == 2
    assert sorted(descriptors["ssd_byte_offsets"]) == [
        4096 + 3 * 24576 + i * 4096 for i in range(6)
    ]
    assert set(descriptors["operations"]) == {0}
    assert {
        off
        for region, off in zip(descriptors["region_ids"], descriptors["region_offsets"])
        if region == 2
    } == {8192}


def test_partial_host_or_gpu_state_cannot_be_published():
    state = RestoreState(7, 6, set(range(6)), set(range(4, 6)))
    with pytest.raises(RuntimeError, match="partially"):
        state.publish()
    assert not state.complete
    state.host_valid.update(range(4))
    state.publish()
    assert state.complete


def test_gpu_write_is_rejected_before_any_submit():
    runtime = GranuleKVRuntime.__new__(GranuleKVRuntime)
    runtime.host = layout(2)
    runtime.io = SimpleNamespace(submit=lambda **kwargs: pytest.fail("unsafe submit"))
    with pytest.raises(ValueError, match="CPU"):
        runtime._execute(dict(operations=[1], region_ids=[1]))


def test_cpu_write_publishes_only_after_every_layer():
    runtime = GranuleKVRuntime.__new__(GranuleKVRuntime)
    runtime.store = BlockStore(2)
    runtime.gpu, runtime.host = layout(1), layout(2)
    runtime.config = {"ssd_offset": 0}
    runtime.page_size = 16
    calls = []

    def execute(descriptors):
        assert not runtime.store.entries["a"].valid
        assert set(descriptors["region_ids"]) == {2}
        assert set(descriptors["operations"]) == {1}
        calls.append(descriptors)

    runtime._execute = execute
    runtime._write(["a"], torch.arange(16), runtime.store.reserve(["a"]))
    assert len(calls) == 6
    assert runtime.store.entries["a"].valid


def test_failed_write_stays_pending_and_pinned_until_teardown():
    runtime = GranuleKVRuntime.__new__(GranuleKVRuntime)
    runtime.store = BlockStore(1)
    runtime.gpu, runtime.host = layout(1), layout(2)
    runtime.config, runtime.page_size = {"ssd_offset": 0}, 16
    runtime._execute = lambda _: (_ for _ in ()).throw(OSError("injected"))
    with pytest.raises(OSError):
        runtime._write(["a"], torch.arange(16), runtime.store.reserve(["a"]))
    assert not runtime.store.entries["a"].valid
    assert runtime.store.reserve(["b"]) is None


def coordinator():
    obj = GranuleKVCoordinator.__new__(GranuleKVCoordinator)
    freed, unlocked = [], []
    obj.cache = SimpleNamespace(
        host_pool_group=SimpleNamespace(free=freed.append),
        dec_host_lock_ref=lambda *x: unlocked.append(x),
    )
    obj.runtime = SimpleNamespace(store=BlockStore(2), check=lambda: None, fatal=None)
    obj.finish_owners = []
    obj.drain = lambda: None
    obj.policy = GranuleKVPolicy()
    obj.hits, obj.writes = {}, []
    return obj, freed, unlocked


def test_unused_lookup_cancel_frees_host_and_ssd_lease_once():
    obj, freed, _ = coordinator()
    obj.runtime.store.commit(obj.runtime.store.reserve(["a"]), True)
    obj.runtime.store.lookup("r", ["a"])
    obj.hits["r"] = Hit(None, ["a"], 0, torch.arange(16))
    obj.release_request("r")
    obj.release_request("r")
    assert len(freed) == 1 and obj.runtime.store.entries["a"].pins == 0


def test_failed_ack_keeps_host_owners_until_dma_safe_close():
    obj, _, unlocked = coordinator()
    good, bad = Future(), Future()
    good.set_result(True)
    bad.set_exception(OSError("NVMe"))
    obj.writes = [(good, 1, "lock1"), (bad, 2, "lock2")]
    with pytest.raises(OSError):
        obj.poll()
    assert not unlocked and len(obj.writes) == 2


def test_salted_and_extra_namespaces_do_not_alias_ssd_keys():
    for extra, salt in [("lora", None), (None, "user"), ("a", "b")]:
        assert not GranuleKVCoordinator.supported(
            SimpleNamespace(extra_key=extra, cache_salt=salt, is_bigram=False)
        )


def test_restore_failure_does_not_publish_or_release_destinations(monkeypatch):
    obj, freed, _ = coordinator()
    obj.runtime.store.commit(obj.runtime.store.reserve(["a"]), True)
    obj.runtime.store.lookup("r", ["a"])
    host, device = torch.arange(16), torch.arange(16, 32)
    obj.hits["r"] = Hit(None, ["a"], 0, host)
    obj.failed_loads = []
    obj.runtime.restore = lambda *args: (_ for _ in ()).throw(OSError("partial read"))
    obj.cache._components_tuple = [
        SimpleNamespace(
            build_external_linker_transfer=lambda *args: SimpleNamespace(
                device_indices=device
            )
        )
    ]
    obj.cache.cache_controller = SimpleNamespace(load_fence_stream=None)
    obj.cache.insert = lambda *args: pytest.fail("published incomplete KV")
    monkeypatch.setattr(
        torch.cuda, "Event", lambda: SimpleNamespace(record=lambda: None)
    )
    with pytest.raises(OSError, match="partial"):
        obj.load_back(SimpleNamespace(rid="r"))
    assert not freed and not obj.hits
    assert len(obj.failed_loads) == 1 and obj.runtime.store.entries["a"].pins == 1


def test_gpu_allocation_failure_releases_unused_reservation():
    obj, freed, _ = coordinator()
    obj.runtime.store.commit(obj.runtime.store.reserve(["a"]), True)
    obj.runtime.store.lookup("r", ["a"])
    obj.hits["r"] = Hit(None, ["a"], 0, torch.arange(16))
    obj.cache._components_tuple = [
        SimpleNamespace(build_external_linker_transfer=lambda *args: None)
    ]
    obj.cache.tree_core = SimpleNamespace(
        empty_match_result=SimpleNamespace(device_indices=torch.empty(0))
    )
    indices, node = obj.load_back(SimpleNamespace(rid="r", last_node=7))
    assert indices.numel() == 0 and node == 7
    assert len(freed) == 1 and obj.runtime.store.entries["a"].pins == 0


def test_close_failure_keeps_all_owners():
    obj, freed, unlocked = coordinator()
    obj.runtime.closed = False
    obj.runtime.close = lambda: (_ for _ in ()).throw(RuntimeError("DMA active"))
    obj.hits["r"] = Hit(None, ["a"], 0, torch.arange(16))
    obj.writes = [(Future(), 1, "lock")]
    with pytest.raises(RuntimeError, match="DMA"):
        obj.close()
    assert not freed and not unlocked and obj.hits and obj.writes


def test_storage_v1_v2_share_runtime_and_reject_auxiliary_pools():
    from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer

    calls = []
    done = Future()
    done.set_result(True)
    runtime = SimpleNamespace(
        page_size=16, write_async=lambda keys, indices: (calls.append(keys), done)[1]
    )
    storage = GranuleKVStorage(runtime)
    assert storage.batch_set_v1(["a"], torch.arange(16)) == [True]
    assert storage.batch_set_v2(
        [PoolTransfer(PoolName.KV, host_indices=torch.arange(16), keys=["b"])]
    ) == {PoolName.KV: [True]}
    with pytest.raises(ValueError, match="full MHA"):
        storage.batch_set_v2([PoolTransfer(PoolName.SWA, keys=["c"])])
    with pytest.raises(ValueError, match="one host page"):
        storage.batch_set_v1(["d"], torch.arange(15))
    assert calls == [["a"], ["b"]]


def test_host_read_returns_only_complete_prefix_and_releases_lease():
    import itertools

    runtime = GranuleKVRuntime.__new__(GranuleKVRuntime)
    runtime.store = BlockStore(2)
    runtime.store.commit(runtime.store.reserve(["a"]), True)
    runtime.sequence, runtime.page_size = itertools.count(), 16
    copied = []

    def submit(kind, slots, indices):
        assert runtime.store.entries["a"].pins == 1
        copied.extend(indices.tolist())
        result = Future()
        result.set_result(None)
        return result

    runtime._submit = submit
    assert runtime.read_host(["a", "missing"], torch.arange(32)) == [True, False]
    assert copied == list(range(16))
    assert runtime.store.entries["a"].pins == 0


def test_pending_cpu_ancestor_does_not_admit_ssd_tail():
    from array import array

    from sglang.srt.mem_cache.radix_cache import RadixKey

    obj, _, _ = coordinator()
    obj.poll = lambda: None
    obj.backup = lambda nodes: None
    obj.cache.page_size = 16
    root = SimpleNamespace(parent=None)
    ancestor = SimpleNamespace(parent=root, backuped=True, write_through_pending_id=7)
    obj.cache.resolve_node_handle = lambda node: ancestor
    obj.runtime.store.lookup = lambda *args: pytest.fail(
        "claimed SSD with incomplete CPU ancestor"
    )
    result = SimpleNamespace(
        best_match_node=7,
        last_device_node=7,
        device_indices=torch.arange(16),
        host_hit_length=0,
    )
    assert (
        obj.match(RadixKey(array("q", range(32))), SimpleNamespace(rid="r"), result)
        is result
    )
