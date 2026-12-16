"""Sparse selector, real descriptor builder and lifecycle; CPU only, no SSD."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.mem_cache.storage.granulekv.sparse_io import (
    SparseRead,
    layer_windows,
    read_descriptors,
)
from sglang.srt.mem_cache.storage.granulekv.sparse_policy import (
    SparseConfig,
    SparseSelector,
    page_envelopes,
)
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import (
    CapacityError,
    LayerResidency,
    Owner,
    PageKey,
    Transfer,
)
from sglang.srt.mem_cache.storage.granulekv.layout import Layout, Region
from sglang.srt.mem_cache.storage.granulekv.runtime import GranuleKVRuntime
from sglang.srt.mem_cache.storage.granulekv.store import BlockStore


def brute_force_selection(query, keys, cfg):
    # Independent scalar oracle: sign-dependent coordinate maxima per page,
    # ranked independently for each head with original-index tie breaking.
    complete = len(keys) // cfg.page_size
    first = min(cfg.initial_pages, complete)
    recent = max(first, complete - cfg.recent_pages)
    chosen = set(range(first)) | set(range(recent, complete))
    for head, q in enumerate(query):
        kv_head = head // (len(query) // keys.shape[1])
        scores = []
        for block in range(first, recent):
            page = keys[block * cfg.page_size : (block + 1) * cfg.page_size, kv_head]
            score = sum(float((page[:, d] * q[d]).max()) for d in range(len(q)))
            scores.append((-score, block))
        chosen.update(block for _, block in sorted(scores)[:cfg.budget])
    return tuple(sorted(chosen))


@pytest.mark.parametrize("heads,kv_heads", [(1, 1), (4, 1), (8, 2), (28, 4)])
@pytest.mark.parametrize("tail", [0, 1, 15])
def test_envelope_selector_matches_independent_per_head_union(heads, kv_heads, tail):
    gen = torch.Generator().manual_seed(74)
    cfg = SparseConfig(budget=2)
    keys = torch.randn(19 * 16 + tail, kv_heads, 4, generator=gen)
    query = torch.randn(heads, 4, generator=gen)
    result = SparseSelector(cfg).select(query, page_envelopes(keys), len(keys))
    selected = brute_force_selection(query, keys, cfg)
    assert result.history == selected + ((19,) if tail else ())
    assert result.attention == selected + (19,)
    assert len(result.attention) <= cfg.working_set_bound(heads)


def test_different_heads_take_union_not_a_single_global_budget():
    cfg = SparseConfig(budget=1, initial_pages=0, recent_pages=0)
    keys = torch.tensor([1.0, 5.0, -7.0, -1.0]).repeat_interleave(16).reshape(-1, 1, 1)
    result = SparseSelector(cfg).select(torch.tensor([[1.0], [-1.0]]), page_envelopes(keys), 64)
    assert result.history == (1, 2)


def test_stable_ties_fixed_pages_and_current_page():
    cfg = SparseConfig(budget=2)
    keys = torch.ones(160, 1, 2)
    result = SparseSelector(cfg).select(torch.ones(4, 2), page_envelopes(keys), 160)
    assert result.history == (0, 1, 2, 3, 8, 9)
    assert result.attention == (0, 1, 2, 3, 8, 9, 10)
    assert SparseSelector(cfg).predict(result, 4) == (0, 1, 2, 3)
    assert SparseSelector(cfg).predict(None, 4) == ()


def test_empty_history_and_partial_page_are_not_sealed():
    for length in (0, 1, 15):
        keys = torch.ones(length, 4, 8)
        envelopes = page_envelopes(keys)
        assert envelopes.shape == (0, 2, 4, 8)
        result = SparseSelector().select(torch.ones(28, 8), envelopes, length)
        assert result.attention == (0,)
        assert result.history == ((0,) if length else ())


def test_incomplete_metadata_never_becomes_dense_or_tail_fallback():
    with pytest.raises(ValueError, match="metadata"):
        SparseSelector().select(torch.ones(28, 8), torch.zeros(2, 2, 4, 8), 48)
    with pytest.raises(ValueError, match="GQA"):
        SparseSelector().select(torch.ones(3, 8), torch.zeros(2, 2, 4, 8), 32)


def fixture(capacity=2):
    ledger = LayerResidency(range(10, 10 + capacity))
    owner = Owner("a", 1)
    keys = [PageKey("qwen/fp16/mix-v1", f"prefix-{i}") for i in range(4)]
    for i, key in enumerate(keys):
        ledger.acquire(key, owner, i, ssd_ready=True)
    return ledger, owner, keys


def ready_gpu(ledger, key):
    ticket = ledger.begin_transfer(key, Transfer.SSD_GPU)
    ledger.complete(ticket, success=True)
    return ticket


def test_mixed_completion_publishes_only_its_destination_then_h2d():
    ledger, _, keys = fixture()
    gpu = ledger.begin_transfer(keys[0], Transfer.SSD_GPU)
    cpu = ledger.begin_transfer(keys[1], Transfer.SSD_CPU)
    assert ledger.source(keys[0]) == ledger.source(keys[1]) == "wait"
    ledger.complete(gpu, success=True)
    assert ledger.source(keys[0]) == "gpu"
    assert ledger.source(keys[1]) == "wait"
    ledger.complete(cpu, success=True)
    assert ledger.source(keys[1]) == "cpu"
    correction = ledger.begin_transfer(keys[1], Transfer.H2D)
    with pytest.raises(RuntimeError, match="unavailable"):
        ledger.begin_consume([keys[0], keys[1]])
    assert not ledger.pages[keys[0]].readers  # atomic failure
    ledger.complete(correction, success=True)
    consumers = ledger.begin_consume(keys[:2])
    with pytest.raises(CapacityError):
        ledger.begin_transfer(keys[2], Transfer.SSD_GPU)
    for ticket in consumers:
        ledger.complete(ticket, success=True)
    ready_gpu(ledger, keys[2])
    assert ledger.source(keys[0]) == "ssd"


def test_dirty_private_append_cannot_recycle_until_d2h_completion():
    ledger, owner, keys = fixture(capacity=1)
    private = PageKey("qwen/fp16/mix-v1", "tail", owner)
    ledger.acquire(private, owner, 99, valid_tokens=0)
    write = ledger.begin_write(private, owner, 1)
    with pytest.raises(CapacityError):
        ready_gpu(ledger, keys[0])
    ledger.complete(write, success=True)
    with pytest.raises(CapacityError):
        ready_gpu(ledger, keys[0])
    backup = ledger.begin_transfer(private, Transfer.D2H)
    with pytest.raises(CapacityError):
        ready_gpu(ledger, keys[0])
    ledger.complete(backup, success=True)
    ready_gpu(ledger, keys[0])
    assert ledger.source(private) == "cpu"
    with pytest.raises(RuntimeError, match="completed page"):
        ledger.begin_transfer(private, Transfer.CPU_SSD)


def test_shared_prefix_private_tail_generation_and_cancellation():
    ledger, owner, keys = fixture()
    other = Owner("b", 1)
    ledger.acquire(keys[0], other, 0, ssd_ready=True)
    ticket = ledger.begin_transfer(keys[0], Transfer.SSD_GPU)
    ledger.release_owner(owner)
    with pytest.raises(RuntimeError, match="owned"):
        ledger.reclaim(keys[0])
    ledger.complete(ticket, success=True)
    assert ledger.pages[keys[0]].owners == {other}
    with pytest.raises(RuntimeError, match="stale owner"):
        ledger.acquire(keys[0], owner, 0)
    with pytest.raises(RuntimeError, match="private page"):
        ledger.acquire(PageKey("ns", "tail", owner), other, 99, valid_tokens=1)
    ledger.release_owner(other)
    ledger.reclaim(keys[0])
    newer = Owner("a", 2)
    ledger.acquire(keys[0], newer, 0, ssd_ready=True)
    with pytest.raises(RuntimeError, match="stale"):
        ledger.complete(ticket, success=True)


def test_pending_dma_and_failure_hold_storage_until_quiescence():
    ledger, owner, keys = fixture()
    ticket = ledger.begin_transfer(keys[0], Transfer.SSD_GPU)
    ledger.release_owner(owner)
    with pytest.raises(RuntimeError, match="in flight"):
        ledger.reclaim(keys[0])
    with pytest.raises(RuntimeError, match="DMA/compute"):
        ledger.close(dma_closed=True)
    # Terminal I/O failure permits drain, not further serving or publication.
    ledger.complete(ticket, success=False)
    with pytest.raises(RuntimeError, match="failed"):
        ready_gpu(ledger, keys[1])
    with pytest.raises(RuntimeError, match="DMA/compute"):
        ledger.close(dma_closed=False)
    assert ledger.pages and not ledger.pages[keys[0]].gpu_ready
    ledger.close(dma_closed=True)
    assert ledger.closed and not ledger.pages


def test_cpu_writeback_requires_ready_source_and_preserves_ownership():
    ledger, owner, keys = fixture()
    with pytest.raises(RuntimeError, match="CPU source"):
        ledger.begin_transfer(keys[0], Transfer.CPU_SSD)
    ready_gpu(ledger, keys[0])
    d2h = ledger.begin_transfer(keys[0], Transfer.D2H)
    ledger.complete(d2h, success=True)
    ledger.pages[keys[0]].ssd_ready = False  # previously evicted SSD copy
    write = ledger.begin_transfer(keys[0], Transfer.CPU_SSD)
    ledger.release_owner(owner)
    with pytest.raises(RuntimeError, match="in flight"):
        ledger.reclaim(keys[0])
    assert not ledger.pages[keys[0]].ssd_ready
    ledger.complete(write, success=True)
    assert ledger.pages[keys[0]].ssd_ready
    ledger.reclaim(keys[0])


def test_reject_duplicate_completion_and_recycled_generation():
    ledger, _, keys = fixture()
    ticket = ledger.begin_transfer(keys[0], Transfer.SSD_GPU)
    with pytest.raises(RuntimeError, match="stale"):
        ledger.complete(replace(ticket, epoch=ticket.epoch + 1), success=True)
    assert ledger.pages[keys[0]].pending == ticket
    ledger.complete(ticket, success=True)
    with pytest.raises(RuntimeError, match="duplicate"):
        ledger.complete(ticket, success=True)


def make_layout(region):
    obj = Layout.__new__(Layout)
    obj.page_size, obj.layers = 16, 6
    obj.regions = [[(Region(0, 65536, region), 0, 256, 4096, 256)] for _ in range(6)]
    obj.layer_bytes, obj.page_bytes = [4096] * 6, 24576
    return obj


def test_sparse_descriptor_plan_mixes_pages_within_layer_and_across_windows():
    gpu, host = make_layout(1), make_layout(2)
    reads = [SparseRead("a", 0, gpu_page=1), SparseRead("b", 0, host_page=2),
             SparseRead("a", 1, host_page=3), SparseRead("b", 1, gpu_page=4)]
    plan = read_descriptors(gpu, host, reads, [5, 6, 5, 6], 4096)
    assert plan["region_ids"] == [1, 2, 1, 2]
    assert plan["region_offsets"] == [4096, 8192, 16384, 12288]
    assert sorted(plan["ssd_byte_offsets"]) == sorted([
        4096 + 5 * 24576, 4096 + 6 * 24576,
        8192 + 5 * 24576, 8192 + 6 * 24576])
    assert set(plan["operations"]) == {0}
    assert layer_windows(6) == ((0, 4), (4, 6))


@pytest.mark.parametrize("reads,slots", [
    ([SparseRead("a", 6, gpu_page=0)], [0]),
    ([SparseRead("a", 0, gpu_page=16)], [0]),
    ([SparseRead("a", 0, gpu_page=0), SparseRead("b", 0, gpu_page=0)], [0, 1]),
    ([SparseRead("a", 0, gpu_page=0)], []),
])
def test_invalid_read_plan_is_rejected_before_submission(reads, slots):
    with pytest.raises(ValueError):
        read_descriptors(make_layout(1), make_layout(2), reads, slots, 4096)


def test_runtime_sparse_read_requires_ssd_lease_and_waits_destination_fences():
    runtime = GranuleKVRuntime.__new__(GranuleKVRuntime)
    runtime.fatal, runtime.closed = None, False
    runtime.store = BlockStore(2)
    runtime.store.commit(runtime.store.reserve(["a", "b"]), True)
    runtime.gpu, runtime.host = make_layout(1), make_layout(2)
    runtime.config = {"ssd_offset": 4096}
    reads = [SparseRead("a", 0, gpu_page=1), SparseRead("b", 0, host_page=2)]
    events = []
    runtime._execute = lambda plan: events.append(("io", plan["region_ids"]))
    runtime._submit = lambda name, *args, **kwargs: getattr(runtime, "_" + name)(*args)
    with pytest.raises(RuntimeError, match="lease"):
        runtime.read_sparse_async("a", reads, [])
    assert not events
    runtime.store.lookup("a", ["a", "b"])
    fence = SimpleNamespace(synchronize=lambda: events.append("fence"))
    assert runtime.read_sparse_async("a", reads, [fence])
    assert events == ["fence", ("io", [1, 2])]
    assert runtime.store.entries["a"].pins == runtime.store.entries["b"].pins == 1
    priorities = []
    runtime._submit = lambda name, *args, **kwargs: priorities.append(kwargs['priority'])
    runtime.read_sparse_async("a", reads, [fence], speculative=True)
    runtime.read_sparse_async("a", reads, [fence])
    assert priorities == [1, 0]


def test_cancelled_dirty_tail_requires_compute_completion_before_discard():
    ledger = LayerResidency([0])
    owner = Owner("cancel", 1)
    key = PageKey("model/policy", "tail", owner)
    ledger.acquire(key, owner, 0, valid_tokens=0)
    write = ledger.begin_write(key, owner, 1)
    ledger.release_owner(owner)
    with pytest.raises(RuntimeError, match="in flight"):
        ledger.discard_cancelled_private(key)
    ledger.complete(write, success=True)
    ledger.discard_cancelled_private(key)
    assert ledger.free == [0]


def test_repeated_eviction_and_backing_restore_keep_exact_bytes():
    """A bounded two-slot trace with corrections, private appends and writeback.

    Copies are emulated in CPU tensors; these assertions do not claim DMA or
    CUDA Attention correctness. Checking contents catches reuse-before-copy
    failures that a state/flag-only test cannot detect.
    """
    ledger, owner, keys = fixture(capacity=2)
    ssd = {key: torch.arange(16) + i * 100 for i, key in enumerate(keys)}
    cpu, gpu = {}, {}
    routes = set()

    def transfer(key, op):
        ticket = ledger.begin_transfer(key, op)
        page = ledger.pages[key]
        routes.add(op)
        if op == Transfer.SSD_GPU:
            gpu[page.gpu_slot] = ssd[key].clone()
        elif op == Transfer.SSD_CPU:
            cpu[page.host_slot] = ssd[key].clone()
        elif op == Transfer.H2D:
            gpu[page.gpu_slot] = cpu[page.host_slot].clone()
        elif op == Transfer.D2H:
            cpu[page.host_slot] = gpu[page.gpu_slot].clone()
        elif op == Transfer.CPU_SSD:
            ssd[key] = cpu[page.host_slot].clone()
        ledger.complete(ticket, success=True)

    # Initial prediction deliberately misses half of later actual selections.
    transfer(keys[0], Transfer.SSD_GPU)
    transfer(keys[1], Transfer.SSD_CPU)
    tail = PageKey("qwen/fp16/mix-v1", "new-complete-page", owner)
    ledger.acquire(tail, owner, 99, valid_tokens=0)
    expected = torch.zeros(16, dtype=torch.int64)
    for step in range(16):
        selected = keys[step % len(keys)]
        source = ledger.source(selected)
        if source != "gpu":
            transfer(selected, Transfer.H2D if source == "cpu" else Transfer.SSD_GPU)
        # Protect history while restoring/appending current, as the real adapter
        # must protect the entire actual set during correction allocation.
        history_use = ledger.begin_consume([selected])
        if ledger.pages[tail].valid_tokens and ledger.source(tail) != "gpu":
            transfer(tail, Transfer.H2D)
        append = ledger.begin_write(tail, owner, step + 1)
        slot = append.gpu_slot
        if step == 0:
            gpu[slot] = torch.zeros(16, dtype=torch.int64)
        gpu[slot][step] = expected[step] = 1000 + step
        ledger.complete(append, success=True)
        current_use = ledger.begin_consume([tail])
        assert torch.equal(gpu[ledger.pages[selected].gpu_slot], ssd[selected])
        assert torch.equal(gpu[slot][:step + 1], expected[:step + 1])
        for ticket in history_use + current_use:
            ledger.complete(ticket, success=True)
        transfer(tail, Transfer.D2H)
    transfer(tail, Transfer.CPU_SSD)
    assert torch.equal(ssd[tail], expected)
    assert {Transfer.SSD_GPU, Transfer.SSD_CPU, Transfer.H2D,
            Transfer.D2H, Transfer.CPU_SSD} <= routes
    assert not ledger.tickets
    ledger.release_owner(owner)
    for key in list(ledger.pages):
        ledger.reclaim(key)
    assert len(ledger.free) == ledger.capacity


def test_native_prefix_writer_cannot_represent_partial_sparse_residency(monkeypatch):
    """Integration blocker: logical prefix length is a physical index count.

    Exercise the real CPU writer, not a reimplementation. Substituting only a
    new logical length would read past the short prefix tensor in its GPU path.
    Do not relax this invariant or pad with fake indices to enable Sparse.
    """
    import sglang.srt.mem_cache.allocation as allocation

    monkeypatch.setattr(allocation, "attention_backends", lambda: ("torch_native",) * 2)
    monkeypatch.setattr(allocation, "support_triton", lambda _: False)
    table = torch.full((1, 64), -100, dtype=torch.int64)

    def write(position, values):
        table[position] = values

    pool = SimpleNamespace(device="cpu", write=write)
    row, logical_len, seq_len, extend = map(torch.tensor, ([0], [32], [33], [1]))
    with pytest.raises(RuntimeError, match="size"):
        allocation.write_cache_indices(
            torch.tensor([48]), row, row, logical_len, logical_len,
            seq_len, seq_len, extend, extend, [torch.arange(16)], pool,
        )
    assert torch.all(table == -100)
