"""CPU state-machine checks for shared Mix windows. No simulated IO timings."""

from collections import Counter
from concurrent.futures import Future
from types import SimpleNamespace as NS

import pytest
import torch

from sglang.srt.mem_cache.storage.granulekv.sparse_confidence_policy import (
    PartialBacking,
    rank_history,
)
from sglang.srt.mem_cache.storage.granulekv.sparse_mix_policy import VllmMixPrefetch
from sglang.srt.mem_cache.storage.granulekv.sparse_mixed import MixedSparseTransport
from sglang.srt.mem_cache.storage.granulekv.sparse_placement import FixedLayerPlacement
from sglang.srt.mem_cache.storage.granulekv.sparse_policy import SparseConfig
from sglang.srt.mem_cache.storage.granulekv.sparse_residency import (
    LayerResidency,
    Owner,
    PageKey,
    Transfer,
)


class Read(Future):
    gpu_ready = True

    def result(self, timeout=None):
        if not self.done():
            raise TimeoutError("CPU complement still pending")
        return super().result(timeout=timeout)


def shared(*, host=False, partial=None):
    cfg = SparseConfig(window_layers=1, budget=1)
    manager = NS(admission=NS(config=cfg, query_heads=1, max_query_tokens=1))
    manager.partial_backing = partial
    ledger = LayerResidency(range(8))
    lease = NS(ledgers=[ledger], closed=False)
    keys = {i: PageKey("model", str(i)) for i in range(3)}
    reads, events = [], []

    def read(rid, pages, ready, *, speculative):
        assert speculative
        future = Read()
        reads.append((pages, future))
        return future

    def h2d(tickets):
        return NS(finish_event=NS(synchronize=lambda: events.extend(tickets)))

    def pool():
        return NS(k_buffer=[torch.zeros(128)], v_buffer=[torch.zeros(128)])

    runtime = NS(read_sparse_async=read, pool=pool(), host_pool=pool(),
                 gpu=NS(layer_bytes=[32768]), stats=Counter())

    def event():
        return NS(synchronize=lambda: None)

    def start(rid, predicted=(0,), *, pages=3):
        owner = Owner(rid, 1)
        for i in range(pages):
            key = keys[i]
            ledger.acquire(key, owner, i, host_ready=host, ssd_ready=True)
        req = NS(owner=owner, step=0, layers=1, history_tokens=pages * 16,
                 query_tokens=None, cancelled=False)
        transport = MixedSparseTransport(
            req, lease, runtime, FixedLayerPlacement(frozenset({0})), h2d, event
        )
        pf = VllmMixPrefetch(
            req, lease, runtime, keys, rid, cfg, event,
            prediction=lambda *args: predicted, mixed_transport=transport, manager=manager,
        )
        if host:
            pf.backed_layers.add(0)
        pf.begin()
        pf._arm(0)
        return pf

    return start, ledger, reads, events


def test_three_owners_join_only_selected_destinations():
    start, ledger, reads, _ = shared()
    a = start("a")
    gpu, cpu, other = ledger.pages.values()
    pending = cpu.pending
    b, c = start("b", (1,)), start("c", (2,))
    assert len(reads) == 1 and len(reads[0][0]) == 3
    assert cpu.pending is pending and cpu.gpu_slot is None
    assert not b.windows[0].reservations and not c.windows[0].reservations
    b.before_layer(0, NS(history=(0,)))
    assert gpu.gpu_ready and gpu.host_ready and gpu.reservations
    assert not cpu.host_ready and cpu.pending is pending
    assert not other.host_ready and not a.windows[0].completed
    b.close()
    reads[0][1].set_result(None)
    c.before_layer(0, NS(history=(1,)))
    assert cpu.host_ready and not cpu.gpu_ready and other.host_ready
    assert a.windows[0].completed and not a.manager.pending_windows
    a.finish_step()
    c.finish_step()
    assert not ledger.tickets and not ledger.reservations


def test_rolling_h2d_waits_for_real_event_and_does_not_reread():
    start, ledger, reads, events = shared(host=True)
    a, b = start("a"), start("b")
    page = next(iter(ledger.pages.values()))
    assert page.pending.operation is Transfer.H2D and not events
    b.before_layer(0, NS(history=(0,)))
    assert page.gpu_ready and len(events) == 1 and not reads
    a.close()
    b.close()
    assert not ledger.tickets and not ledger.reservations and not a.manager.pending_windows


def test_source_drain_before_cancel_allows_survivor_to_reuse():
    start, ledger, reads, _ = shared()
    a, b = start("a"), start("b")
    reads[0][1].set_result(None)
    a.close()
    ledger.release_owner(a.request.owner)
    b.before_layer(0, NS(history=(0, 1)))
    b.finish_step()
    assert len(reads) == 1 and all(p.host_ready for p in ledger.pages.values())
    assert not ledger.tickets and not ledger.reservations and not a.manager.pending_windows


def test_timeout_keeps_window_tickets_and_reservations():
    start, ledger, reads, _ = shared()
    a, b = start("a"), start("b")
    with pytest.raises(TimeoutError):
        b.before_layer(0, NS(history=(1,)))
    assert a.mixed_transport.failed and a.manager.pending_windows
    assert ledger.tickets and ledger.reservations
    assert not any(p.host_ready for p in ledger.pages.values())
    assert len(reads) == 1


@pytest.mark.parametrize("fault", ["generation", "step", "epoch", "untracked"])
def test_stale_dependencies_cannot_publish(fault):
    start, ledger, reads, _ = shared()
    a, b = start("a"), start("b")
    if fault == "generation":
        a.request.owner = Owner("a", 2)
    elif fault == "step":
        a.request.step += 1
    elif fault == "epoch":
        ledger.pages[a.keys[1]].epoch += 1
    else:
        a.manager.pending_windows.clear()
    reads[0][1].set_result(None)
    with pytest.raises(RuntimeError):
        b.before_layer(0, NS(history=(1,)))
    assert ledger.tickets and ledger.reservations
    assert not any(p.host_ready or p.gpu_ready for p in ledger.pages.values())


def test_partial_overlap_submits_only_missing_suffix():
    start, ledger, reads, _ = shared()
    a = start("a", pages=2)
    b = start("b", (1, 2))
    assert [len(pages) for pages, _ in reads] == [2, 1]
    assert reads[1][0][0].key == b.keys[2].storage_key
    assert len(a.manager.pending_windows) == 2
    reads[1][1].set_result(None)
    b.before_layer(0, NS(history=(2,)))
    assert ledger.pages[b.keys[2]].gpu_ready
    assert ledger.pages[b.keys[1]].pending is not None
    assert ledger.pages[b.keys[1]].gpu_slot is None
    reads[0][1].set_result(None)
    a.close()
    b.close()
    assert not a.manager.pending_windows and not ledger.tickets and not ledger.reservations


def test_full_drain_after_gpu_join_backs_predictions_only_once():
    start, ledger, reads, _ = shared()
    a, b = start("a"), start("b")
    b.before_layer(0, NS(history=(0,)))
    assert a.stats["history_d2h_pages"] == 1
    assert len(a.manager.pending_windows) == 1
    assert ledger.pages[a.keys[1]].pending is not None
    reads[0][1].set_result(None)
    a.finish_step()
    b.finish_step()
    assert a.stats["history_d2h_pages"] == 1
    assert all(page.host_ready for page in ledger.pages.values())
    assert not a.manager.pending_windows and not ledger.tickets and not ledger.reservations


def test_causal_prefill_ranking_uses_gqa_envelopes_and_stable_ties():
    q = torch.ones(16, 4, 1)
    k = torch.zeros(5, 2, 2, 1)
    k[:3, 1, :, 0] = torch.tensor([[2], [5], [2]])
    k[:3, 0, :, 0] = torch.tensor([[-4], [-1], [-5]])
    k[3:] = float("nan")  # Query page and later keys must be invisible.
    assert rank_history(q, k, 48) == (1, 0, 2)
    assert rank_history(-q, k, 48) == (2, 0, 1)
    with pytest.raises(ValueError):
        rank_history(q, k, 47)
    with pytest.raises(ValueError):
        rank_history(q, k, 64)


def test_ranked_complement_has_nested_quotas_and_stays_in_ssd_order():
    ranks = ((0, 4, 3, 1, 2),)
    assert PartialBacking(0.5, ranks).cpu_pages(0, (1, 2, 3, 4)) == (3, 4)
    assert PartialBacking(0.25, ranks).cpu_pages(0, (1, 2, 3, 4)) == (4,)
    with pytest.raises(ValueError):
        PartialBacking(0.25)
    with pytest.raises(ValueError):
        PartialBacking(1, ranks).cpu_pages(0, (1, 2, 3, 5))


@pytest.mark.parametrize("ratio", [0, 0.5])
def test_partial_uses_same_gpu_prediction_and_no_implicit_backups(ratio):
    start, ledger, reads, events = shared(partial=PartialBacking(ratio, ((2, 1, 0),)))
    pf = start("a")
    pages, future = reads[0]
    assert len(pages) == 1 + int(bool(ratio))
    assert pages[0].gpu_page is not None and pages[0].host_page is None
    if ratio:
        assert pages[1].host_page == 2 and pages[1].gpu_page is None
    future.set_result(None)
    pf.before_layer(0, NS(history=(0, 1, 2)))
    pf.finish_step()
    gpu, low, middle = ledger.pages.values()
    assert gpu.gpu_ready and not gpu.host_ready
    assert not low.gpu_ready and not low.host_ready
    assert middle.host_ready == bool(ratio)
    assert not pf.stats["history_d2h_pages"]
    assert not pf.manager.pending_windows and not ledger.tickets
    # Actual misses go straight to the GPU unless a ranked CPU copy is ready.
    pf.request.step += 1
    pf.prediction = lambda *_: (1, 2)
    pf.begin()
    pf._arm(0)
    assert pf.stats["rolling_ssd_candidates"] == 2 - int(bool(ratio))
    assert pf.stats["rolling_h2d_candidates"] == int(bool(ratio))
    assert all(r.gpu_page is not None for r in reads[1][0])
    reads[1][1].set_result(None)
    pf.finish_step()
    assert len(events) == int(bool(ratio))
    assert all(p.gpu_ready for p in ledger.pages.values())
    assert not ledger.tickets and not ledger.reservations
