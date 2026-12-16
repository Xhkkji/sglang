"""CPU contracts: directory publication, leases, bounds, and baseline routing."""

import importlib.util
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from sglang.srt.mem_cache.storage.granulekv.layout import Region, split_descriptor
from sglang.srt.mem_cache.storage.granulekv.linker import GranuleKVLinker, LayerCounter
from sglang.srt.mem_cache.storage.granulekv.store import BlockStore


def test_pending_write_is_not_a_hit():
    store = BlockStore(2)
    reservation = store.reserve(["a", "b"])
    assert store.lookup("r", ["a", "b"]) == []
    store.commit(reservation, True)
    assert store.lookup("r", ["a", "b"]) == [1, 2]


def test_failed_write_releases_slots_and_is_never_visible():
    store = BlockStore(1)
    reservation = store.reserve(["a"])
    store.commit(reservation, False)
    assert store.lookup("r", ["a"]) == []
    assert store.reserve(["b"]) == {"b": 0}


def test_lookup_lease_prevents_overwrite():
    store = BlockStore(1)
    reservation = store.reserve(["a"])
    store.commit(reservation, True)
    store.lookup("r", ["a"])
    assert store.reserve(["b"]) is None
    assert store.locations("r", ["a"]) == [0]
    store.release("r")
    assert store.reserve(["b"]) == {"b": 0}


def test_directory_admission_is_atomic():
    store = BlockStore(1)
    assert store.reserve(["a", "b"]) is None
    assert not store.entries and store.free == [0]


def test_duplicate_pending_write_declines():
    store = BlockStore(2)
    store.reserve(["a"])
    assert store.reserve(["a"]) is None


def test_prefix_stops_at_gap_and_releases_replaced_lookup():
    store = BlockStore(3)
    for key in ["a", "c"]:
        store.commit(store.reserve([key]), True)
    assert store.lookup("r", ["a", "b", "c"]) == [1]
    assert store.lookup("r", ["c"]) == [1]
    assert store.entries["a"].pins == 0
    assert store.entries["c"].pins == 1
    store.release("r")
    store.reset()
    assert len(store.free) == 3


def test_reset_refuses_live_lease():
    store = BlockStore(1)
    store.commit(store.reserve(["a"]), True)
    store.lookup("r", ["a"])
    with pytest.raises(RuntimeError):
        store.reset()


def test_lru_does_not_evict_writing_or_leased_pages():
    store = BlockStore(3)
    store.commit(store.reserve(["a", "b"]), True)
    store.reserve(["c"])
    store.lookup("r", ["a"])
    store.reserve(["d"])
    assert set(store.entries) == {"a", "c", "d"}


def test_descriptor_split_keeps_offsets_and_total_length():
    region = Region(0x100000, 512 * 1024, 7)
    chunks = list(split_descriptor(4096, region, 65536, 300 * 1024))
    assert sum(x[3] for x in chunks) == 300 * 1024
    assert [x[3] for x in chunks] == [131072, 131072, 45056]
    assert chunks[1] == (135168, 7, 196608, 131072)


@pytest.mark.parametrize(
    "ssd,offset,size",
    [(1, 0, 4096), (0, 1, 4096), (0, 0, 1), (0, -4096, 4096), (0, 65536, 4096)],
)
def test_descriptor_rejects_bad_ranges(ssd, offset, size):
    with pytest.raises(ValueError):
        list(split_descriptor(ssd, Region(0, 65536, 0), offset, size))


def test_layer_wait_blocks_until_that_layer_and_propagates_error():
    counter = LayerCounter(2)
    index = counter.update_producer()
    counter.set_consumer(index)
    done = threading.Event()
    thread = threading.Thread(target=lambda: (counter.wait_until(0), done.set()))
    thread.start()
    assert not done.wait(0.02)
    counter.complete(index, 0)
    assert done.wait(1)
    thread.join()
    counter.fail(index, ValueError("NVMe error"))
    with pytest.raises(ValueError, match="NVMe"):
        counter.wait_until(1)


def test_cancel_queued_load_drains_instead_of_unlocking_tree():
    linker = GranuleKVLinker.__new__(GranuleKVLinker)
    linker.lock = threading.RLock()
    linker.pending = {"r": object()}
    linker.loading = set()
    calls = []
    linker.start_layer_wise_loading = lambda: calls.append("drain")
    linker.store = SimpleNamespace(release=lambda rid: calls.append("release"))
    assert linker.cancel_queued_load("r") is False
    assert calls == ["drain"]
    linker.pending.clear()
    linker.cancel_queued_load("r")
    assert calls == ["drain", "release"]


def test_single_switch_preserves_baseline_command():
    repo = Path(__file__).resolve().parents[4]
    spec = importlib.util.spec_from_file_location(
        "launcher", repo / "scripts/run_cache_backend.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    native = module.build_command("native")
    granule = module.build_command("granulekv", "dense")
    assert "--enable-hierarchical-cache" in native
    assert "--cache-io-backend" not in native
    assert "--enable-hierarchical-cache" in granule
    assert granule[granule.index("--cache-io-backend") + 1] == "granulekv"
    assert (
        native[: native.index("--enable-hierarchical-cache")]
        == granule[: granule.index("--cache-io-backend")]
    )
    assert native[-2:] == ["--hicache-mem-layout", "page_first"]
    assert granule[-2:] == ["--hicache-mem-layout", "layer_first"]
    mix = module.build_command('granulekv', 'mix')
    assert mix[mix.index('--max-total-tokens')+1]=='40048'
    assert '--disable-cuda-graph' in mix and '--disable-overlap-schedule' in mix
    assert '--disable-cuda-graph' not in native and '--disable-cuda-graph' not in granule


def test_missing_writable_range_fails_before_hardware(monkeypatch, tmp_path):
    from sglang.srt.mem_cache.storage.granulekv.config import load_config

    path = tmp_path / "config.json"
    path.write_text(
        '{"bdf":"0000:49:00.0","serial":"PHAO235601Q31P9EGN","ssd_offset":null,"ssd_bytes":null}'
    )
    monkeypatch.setenv("SGLANG_GRANULEKV_CONFIG", str(path))
    with pytest.raises(ValueError, match="explicitly assigned"):
        load_config()


def test_completed_layer_counters_are_bounded_and_replayable():
    counter = LayerCounter(2)
    for _ in range(1000):
        index = counter.update_producer()
        counter.complete(index, 0)
        counter.complete(index, 1)
    assert not counter.batches and not counter.completed
    counter.set_consumer(0)  # replay/older chunk still knows it is ready
    counter.wait_for_graph()
    counter.reset()
    index = counter.update_producer()
    counter.set_consumer(index)
    counter.fail(index, IOError("failed read"))
    with pytest.raises(IOError):
        counter.wait_for_graph()


@pytest.fixture
def worker(monkeypatch):
    """Exercise the real thread/queue/error lifecycle without CUDA or SSD access."""
    import sys
    import types

    import torch

    import sglang.srt.mem_cache.storage.granulekv.linker as module
    from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer

    class Event:
        def record(self):
            pass

        def synchronize(self):
            pass

    class IO:
        request_capacity = 8
        fail_operation = None
        closed = False

        def __init__(self, **kwargs):
            self.ready = []

        def set_allowed_range(self, *args):
            pass

        def submit(self, **kwargs):
            if kwargs["operations"][0] == self.fail_operation:
                raise IOError("injected NVMe error")
            self.ready.append(1)
            return 1

        def progress(self):
            return self.ready

        def finish(self, handle):
            self.ready.remove(handle)

        def close(self):
            self.closed = True

    class FakeLayout:
        layers = 2
        page_bytes = 8192

        def __init__(self, *args):
            pass

        def descriptors(self, indices, slots, layer, base, operation):
            return dict(operations=[operation], lengths=[4096])

    fake = types.ModuleType("granulekv.io")
    fake.GranuleKVIO = IO
    monkeypatch.setitem(sys.modules, "granulekv.io", fake)
    monkeypatch.setattr(
        module, "load_config", lambda: dict(ssd_offset=0, ssd_bytes=16384)
    )
    monkeypatch.setattr(module, "verify_bound_device", lambda cfg: None)
    import io

    monkeypatch.setattr(module, "claim_device", io.StringIO)
    monkeypatch.setattr(module, "Layout", FakeLayout)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda: None)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    pool = SimpleNamespace(
        layer_num=2,
        k_buffer=[SimpleNamespace(device="cuda:0")],
        register_layer_transfer_counter=lambda counter: None,
    )
    params = SimpleNamespace(
        page_size=1,
        token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: pool),
    )
    linker = GranuleKVLinker(None, params)
    transfer = PoolTransfer(
        name=PoolName.KV, keys=["a"], device_indices=torch.tensor([1])
    )
    try:
        yield linker, transfer
    finally:
        linker.close()
        assert not linker.thread.is_alive() and linker.io.closed


def test_worker_write_publish_read_and_release(worker):
    linker, transfer = worker
    assert linker.offload([transfer])
    linker.tasks.join()
    assert linker.pop_completed_offload() is True
    assert linker.lookup("r", [transfer]) == [1]
    assert linker.load("r", [transfer])
    index = linker.start_layer_wise_loading()
    linker.layer_done_counter.set_consumer(index)
    linker.layer_done_counter.wait_for_graph()
    linker.tasks.join()
    assert linker.pop_completed_load() == ["r"]
    assert not linker.store.leases
    assert linker.stats == dict(read_bytes=8192, write_bytes=8192, reads=2, writes=2)
    linker.reset()
    assert not linker.store.entries


def test_worker_failed_write_never_publishes(worker):
    linker, transfer = worker
    linker.io.fail_operation = 1
    assert linker.offload([transfer])
    linker.tasks.join()
    assert linker.store.lookup("probe", ["a"]) == []
    with pytest.raises(RuntimeError, match="refusing stale KV"):
        linker.num_completed_offloads()
    linker.close()  # fatal I/O still permits a successful DMA-safe teardown
    assert linker.closed and linker.dma_closed


def test_worker_failed_read_keeps_lease_and_propagates_to_forward(worker):
    linker, transfer = worker
    assert linker.offload([transfer])
    linker.tasks.join()
    linker.lookup("r", [transfer])
    linker.io.fail_operation = 0
    linker.load("r", [transfer])
    index = linker.start_layer_wise_loading()
    linker.layer_done_counter.set_consumer(index)
    with pytest.raises(IOError, match="injected"):
        linker.layer_done_counter.wait_for_graph()
    assert linker.store.leases["r"]
    assert linker.completed_loads.empty()


def test_abandoned_lookup_releases_directory_pin(worker):
    linker, transfer = worker
    linker.offload([transfer])
    linker.tasks.join()
    linker.lookup("r", [transfer])
    linker.release_lookup("r")
    assert not linker.store.leases
    assert linker.store.entries["a"].pins == 0


def test_device_claim_excludes_a_second_owner(tmp_path):
    from sglang.srt.mem_cache.storage.granulekv.ownership import claim_device

    path = tmp_path / "device.lock"
    first = claim_device(path)
    try:
        with pytest.raises(BlockingIOError):
            claim_device(path)
    finally:
        first.close()
    claim_device(path).close()


def test_device_claim_refuses_symlinks(tmp_path):
    from sglang.srt.mem_cache.storage.granulekv.ownership import claim_device

    target = tmp_path / "real"
    target.touch()
    link = tmp_path / "link"
    link.symlink_to(target)
    with pytest.raises(OSError):
        claim_device(link)
