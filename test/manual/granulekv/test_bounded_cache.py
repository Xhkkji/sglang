import pytest
import torch
from sglang.srt.mem_cache.storage.granulekv.bounded_cache import HistoryPool
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import (
    LayerResidency,
    Owner,
    PageKey,
    Transfer,
)


class Host:
    def __init__(self, n):
        self.n = n

    def available_size(self):
        return 16 * self.n

    def alloc(self, n):
        assert n <= self.available_size()
        self.n -= n // 16
        return torch.arange(16 * self.n, 16 * self.n + n)

    def free(self, idx):
        self.n += len(idx) // 16


def setup(n=2, mode="lru"):
    l = LayerResidency([0, 1])
    h = Host(n + 1)
    pool = HistoryPool(h, [l], 1, 32768)
    pool.configure(mode)
    keys = [PageKey("test", str(i)) for i in range(6)]
    for k in keys:
        l.acquire(k, Owner("req", 1), None, ssd_ready=True)
    return l, pool, keys


def read(l, key, op):
    if op == Transfer.SSD_CPU:
        assert l.history.bind(key)
    else:
        pin = l.reserve_working_set([key])
    t = l.begin_transfer(key, op)
    l.complete(t, success=True)
    if op != Transfer.SSD_CPU:
        l.release_working_set(pin)
    return t


def test_ssd_only_and_recycle():
    l, pool, k = setup(1)
    read(l, k[0], Transfer.SSD_GPU)
    assert pool.count == 0
    assert l.history.bind(k[1])
    t = l.begin_transfer(k[1], Transfer.SSD_CPU)
    assert not l.history.bind(k[2])
    l.complete(t, success=True)
    slot = l.pages[k[1]].host_slot
    read(l, k[2], Transfer.SSD_CPU)
    assert l.source(k[1]) == "ssd" and l.pages[k[2]].host_slot == slot
    with pytest.raises(RuntimeError):
        l.complete(t, success=True)
    assert pool.snapshot()["cpu_evictions"] == 1
    pool.release()
    assert pool.host.n == 2


@pytest.mark.parametrize("mode,expected", [("joint", 1), ("lru", 0)])
def test_duplicate_policy(mode, expected):
    l, pool, k = setup(2, mode)
    read(l, k[0], Transfer.SSD_CPU)
    read(l, k[1], Transfer.SSD_CPU)
    read(l, k[1], Transfer.H2D)
    read(l, k[2], Transfer.SSD_CPU)
    assert l.pages[k[expected]].host_slot is None
    assert pool.snapshot()["cpu_duplicate_evictions"] == expected


def test_lru_touch_and_pinning():
    l, pool, k = setup()
    for key in k[:2]:
        read(l, key, Transfer.SSD_CPU)
    l.history.demand([k[0]])
    read(l, k[2], Transfer.SSD_CPU)
    assert l.source(k[1]) == "ssd"
    t = l.begin_transfer(k[0], Transfer.H2D)
    read(l, k[3], Transfer.SSD_CPU)
    assert l.pages[k[0]].host_slot == t.host_slot
    l.complete(t, success=True)
    p = l.reserve_working_set(k[:2])
    read(l, k[4], Transfer.SSD_CPU)
    assert l.pages[k[0]].host_ready
    l.release_working_set(p)
    pool.snapshot()


def test_revisits():
    l, pool, k = setup(1)
    l.history.demand([k[0]])
    for key in k[:3]:
        read(l, key, Transfer.SSD_GPU)
    l.history.demand([k[0]])
    assert pool.stats["gpu_revisits"] == 1
    assert pool.stats["gpu_ssd_pages"] == 1
    assert pool.stats["first_ssd_pages"] == 1
    read(l, k[0], Transfer.SSD_CPU)
    read(l, k[3], Transfer.SSD_CPU)
    l.history.demand([k[0]])
    assert pool.stats["host_ssd_pages"] == 1


def test_two_layers_share_slab():
    h = Host(2)
    ledgers = [LayerResidency([0]) for _ in range(2)]
    pool = HistoryPool(h, ledgers, 1, 4096)
    for i, l in enumerate(ledgers):
        k = PageKey("test", str(i))
        l.acquire(k, Owner("a", 1), None, ssd_ready=True)
        read(l, k, Transfer.SSD_CPU)
    assert pool.snapshot()["host_ready"] == 2
    assert pool.count == 1
    pool.pending = (None, None, [])
    with pytest.raises(RuntimeError):
        pool.release()


def test_d2h_completion_controls_recycling():
    ledger, pool, keys = setup(1, "retain")
    read(ledger, keys[0], Transfer.SSD_GPU)
    assert ledger.history.bind(keys[0], backup=True)
    ticket = ledger.begin_transfer(keys[0], Transfer.D2H, dependency=pool)

    class Event:
        def query(self):
            return False

        def synchronize(self):
            self.done = True

    event = Event()
    pool.pending = (event, ledger.history, [ticket])
    assert not pool.progress()
    assert not ledger.history.bind(keys[1])
    assert not ledger.pages[keys[0]].host_ready
    assert pool.progress(wait=True) and event.done
    assert ledger.pages[keys[0]].host_ready
    assert ledger.history.bind(keys[1])
    with pytest.raises(RuntimeError):
        ledger.complete(ticket, success=True)


def test_unconfirmed_failure_and_private_page():
    ledger, pool, keys = setup(1)
    owner = Owner("req", 1)
    tail = PageKey("test", "tail", owner)
    with pytest.raises(ValueError):
        ledger.acquire(tail, owner, None, ssd_ready=True)
    with pytest.raises(RuntimeError):
        ledger.begin_transfer(keys[0], Transfer.SSD_CPU)
    ledger.history.bind(keys[0])
    t = ledger.begin_transfer(keys[0], Transfer.SSD_CPU)
    ledger.complete(t, success=False)
    with pytest.raises(RuntimeError):
        pool.snapshot()


def test_host_boundaries_and_http():
    from bounded_http import trace
    from bounded_trial import limits

    for cpu in (2, 4, 8, 16):
        gpu, host = limits(6, cpu)
        assert gpu == 65536
        pages = int(host * 1e9 // 98304) // 16 + 1
        assert pages * 16 * 98304 <= cpu * 2**30 < (pages + 1) * 16 * 98304
    rows = [{"doc": i, "id": f"{i}-{j}"} for i in range(12) for j in range(8)]
    for kind, n in (("mixed", 24), ("hot", 24), ("return", 24), ("all", 96)):
        data, count = trace(rows, kind)
        assert (data, count) == trace(rows, kind)
        assert len({r["id"] for r in data["requests"]}) == n
        if kind == "return":
            assert [r["id"] for r in data["requests"]] == [
                f"{i}-{j}" for j in range(2) for i in range(12)
            ]


def test_joint_gpu_victim():
    ledger, pool, keys = setup(2, "joint")
    read(ledger, keys[0], Transfer.SSD_GPU)
    read(ledger, keys[1], Transfer.SSD_CPU)
    read(ledger, keys[1], Transfer.H2D)
    read(ledger, keys[2], Transfer.SSD_GPU)
    assert ledger.pages[keys[0]].gpu_ready
    assert ledger.pages[keys[1]].host_ready and not ledger.pages[keys[1]].gpu_ready
    ledger.history.demand([keys[1]])
    assert pool.stats["host_after_gpu_eviction"] == 1


def test_replay_never_overcommits():
    from collections import Counter

    from bounded_replay import DemandCache

    c = Counter()
    cache = DemandCache(2, 1, c)
    for i in [0, 1, 2, 0]:
        cache.access([i], 0)
    assert c["after_cpu_eviction"] == 1 and c["nonempty_layers"] == 4
    assert len(cache.gpu) == 2 and len(cache.cpu) == 1
    with pytest.raises(ValueError):
        cache.access([0, 1], 1)


def test_shared_miss_retained_after_last_consumer():
    ledger, pool, keys = setup(1, "demand")
    key = keys[0]
    ledger.history.demand([key])
    read(ledger, key, Transfer.SSD_GPU)
    first = ledger.reserve_working_set([key])
    second = ledger.reserve_working_set([key])
    ledger.release_working_set(first)
    assert not ledger.history.backup_candidates()
    ledger.release_working_set(second)
    assert ledger.history.backup_candidates() == [key]
    assert pool.stats["backup_deferred"] == 1
    ledger.release_owner(Owner("req", 1))
    assert not ledger.history.backup_candidates()


def test_gpu_index_survives_repeated_evictions():
    ledger, pool, keys = setup(2, "joint")
    for key in keys * 2:
        read(ledger, key, Transfer.SSD_GPU)
        assert pool.snapshot()["gpu_ready"] <= 2
    assert pool.stats["gpu_evictions"] == 10


def test_clipping_uses_rank_before_offset():
    from types import SimpleNamespace

    ledger, pool, _ = setup(2)
    rank = SimpleNamespace(rankings=[[4, 2, 1, 0, 3]])
    assert ledger.history.clip(rank, 0, [0, 1, 2, 3, 4]) == [2, 4]
    assert ledger.history.clip(SimpleNamespace(plan=rank), 0, [0, 1, 3]) == [0, 1]
    assert pool.stats["clipped"] == 4


def test_only_verified_history_discounts_host_capacity():
    from sglang.srt.mem_cache.storage.granulekv.sparse_admission import (
        RequestExceedsSparseCapacity,
        SparseAdmissionController,
    )
    from sglang.srt.mem_cache.storage.granulekv.sparse_policy import SparseConfig

    a = SparseAdmissionController(
        host_page_capacity=4,
        gpu_page_capacity=256,
        config=SparseConfig(),
        query_heads=1,
        max_query_tokens=1,
        auxiliary_capacity_bytes=10000,
        summary_bytes_per_page=8,
        workspace_bytes_per_request=128,
    )
    args = {"prompt_tokens": 256, "max_output_tokens": 4}
    with pytest.raises(RequestExceedsSparseCapacity):
        a.requirements(**args, ssd_history=15)
    a.bounded_tail = 2
    assert a.requirements(**args, ssd_history=15)[0] == 17
    for history in (0, 12, 16, 17):
        with pytest.raises(RequestExceedsSparseCapacity):
            a.requirements(**args, ssd_history=history)
