"""Request retirement must include pending D2H, SSD publication and ownership."""

from concurrent.futures import Future
from types import SimpleNamespace as NS

import pytest
import torch

from sglang.srt.managers.schedule_batch import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage.granulekv.coordinator import GranuleKVCoordinator
from sglang.srt.mem_cache.utils import get_hash_str


def fixture(*, full_tokens=32, cpu_capacity=True, fail_ssd=False):
    events, pending, valid = [], [], set()
    root = NS(parent=None)
    prefix = NS(id=1, parent=root, key=RadixKey(list(range(16))), backuped=True)
    suffix = NS(
        id=2, parent=prefix, key=RadixKey(list(range(16, full_tokens))), backuped=False
    )
    nodes = {1: prefix, 2: suffix}
    obj = GranuleKVCoordinator.__new__(GranuleKVCoordinator)
    obj.finish_owners, obj.writes, obj.failed_loads, obj.hits = [], [], [], {}
    obj.last_finished = None

    def gpu_lock(n):
        events.append(("gpu_lock", n))
        return NS(to_dec_params=lambda: "gpu")

    def host_lock(n):
        events.append(("host_lock", n))
        return NS(to_dec_params=lambda: "host")

    def backup(action):
        events.append(("d2h_submit", action.node_ids[0]))
        if cpu_capacity:
            nodes[action.node_ids[0]].backuped = True
            pending.extend(action.node_ids)

    def submit_ssd(ids):
        for n in ids:
            events.append(("ssd_submit", n))
            done = Future()
            if fail_ssd:
                done.set_exception(OSError("write failed"))
            else:
                done.set_result(True)
                end = 16 if n == 1 else full_tokens
                valid.update(get_hash_str(list(range(end)), None, page_size=16))
            obj.writes.append((done, n, "write"))

    def acknowledge(**kwargs):
        events.append(("d2h_ack", tuple(pending)))
        submit_ssd(pending)
        pending.clear()

    obj.cache = NS(
        page_size=16,
        resolve_node_handle=nodes.__getitem__,
        inc_lock_ref=gpu_lock,
        inc_host_lock_ref=host_lock,
        dec_lock_ref=lambda n, _: events.append(("gpu_free", n)),
        dec_host_lock_ref=lambda n, _: events.append(("host_free", n)),
        _execute_and_commit_kv_backup=backup,
        cache_controller=NS(start_writing=lambda: events.append(("start_writing",))),
        writing_check=acknowledge,
    )
    obj.runtime = NS(
        check=lambda: None,
        drain=lambda: events.append(("ssd_drain",)),
        closed=False,
        fatal=None,
    )
    obj.runtime.close = lambda: (
        events.append(("dma_close",)),
        setattr(obj.runtime, "closed", True),
    )
    obj.storage = NS(exists=lambda key: key in valid)
    obj.backup = submit_ssd
    req = NS(rid="request", finished_reason=FINISH_LENGTH(length=512))
    return obj, req, events, pending, valid


def test_finished_suffix_is_backed_and_drained_before_releasing_owner():
    obj, req, events, pending, valid = fixture()
    pending.append(1)  # D2H predates request completion, SSD write not submitted yet.
    obj.finish_request(req, 2)
    assert obj.last_finished["computed_full_tokens"] == 32
    assert len(obj.last_finished["keys"]) == 2
    assert obj.last_finished["drain_complete"]
    assert not pending and not obj.writes and not obj.finish_owners
    assert events.index(("d2h_submit", 2)) < events.index(("ssd_submit", 2))
    assert events[-1] == ("gpu_free", 2)
    assert len(valid) == 2


@pytest.mark.parametrize("abort", [True, False])
def test_aborted_or_unfinished_request_does_not_publish(abort):
    obj, req, events, _, valid = fixture()
    req.finished_reason = FINISH_ABORT() if abort else None
    obj.finish_request(req, 2)
    assert not events and not valid and obj.last_finished is None


@pytest.mark.parametrize("capacity,io_failure", [(False, False), (True, True)])
def test_finish_failure_retains_gpu_and_host_owners(capacity, io_failure):
    obj, req, events, _, _ = fixture(cpu_capacity=capacity, fail_ssd=io_failure)
    with pytest.raises((RuntimeError, OSError)):
        obj.finish_request(req, 2)
    assert obj.finish_owners
    assert ("gpu_free", 2) not in events
    assert obj.last_finished is None


def test_normal_close_acknowledges_d2h_before_dma_teardown(monkeypatch):
    obj, _, events, pending, _ = fixture()
    pending.append(1)
    monkeypatch.setattr(
        torch.cuda, "synchronize", lambda: events.append(("cuda_sync",))
    )
    obj.close()
    assert (
        events.index(("ssd_submit", 1))
        < events.index(("ssd_drain",))
        < events.index(("dma_close",))
    )
    assert not obj.writes and not pending


def test_fatal_close_skips_new_io_and_retains_owners_if_dma_close_fails(monkeypatch):
    obj, _, events, pending, _ = fixture()
    obj.runtime.fatal = OSError("device failed")
    obj.runtime.close = lambda: (_ for _ in ()).throw(RuntimeError("DMA not quiesced"))
    obj.finish_owners.append((2, "gpu", [(1, "host")]))
    with pytest.raises(RuntimeError, match="quiesced"):
        obj.close()
    assert not events and obj.finish_owners


@pytest.mark.parametrize("granulekv", [True, False])
def test_cache_finish_uses_committed_aligned_tokens_before_free(granulekv):
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

    cache = UnifiedRadixCache.__new__(UnifiedRadixCache)
    events = []
    cache.linker = None
    cache.granulekv = (
        NS(
            release_request=lambda rid: None,
            finish_request=lambda req, nid: events.append(("finish", nid)),
        )
        if granulekv
        else None
    )
    cache.session = NS(try_cache_finished_req=lambda *a, **k: False)
    cache.tree_core = NS(is_eagle=False)
    cache.disable, cache.page_size, cache.enable_session_radix_cache = False, 16, False
    cache.req_to_token_pool = NS(req_to_token=torch.arange(64).reshape(1, 64))
    cache._components_tuple = []

    def insert(params):
        # There are 37 sampled tokens but only 36 KV rows committed;
        # the private 4-token tail must not become an SSD directory entry.
        assert len(params.key) == params.value.numel() == 32
        assert list(params.key) == list(range(32))
        events.append(("insert", 7))
        return NS(last_device_node=7)

    cache.insert = insert
    cache.free_kv_row = lambda row, ranges: events.append(("free", ranges))
    cache._dec_req_lock = lambda *a, **k: events.append(("unlock",))
    req = NS(
        rid="r",
        origin_input_ids=list(range(32)),
        output_ids=list(range(32, 37)),
        kv=NS(req_pool_idx=0, cache_protected_len=0, swa_prefix_lock_released=False),
        extra_key=None,
        cache_salt=None,
        swa_prefix_lock_released=False,
    )
    cache.cache_finished_req(req, kv_len_to_handle=36)
    assert ("free", [(32, 36)]) in events
    if granulekv:
        assert (
            events.index(("insert", 7))
            < events.index(("finish", 7))
            < events.index(("free", [(32, 36)]))
        )
    else:
        assert not any(e[0] == "finish" for e in events)
