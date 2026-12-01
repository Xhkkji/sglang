"""Test-process-only probes and idle GPU eviction; never imported by normal serving."""

import json
import os
import time
from array import array
from pathlib import Path

import torch

RUN = Path(os.environ.get("STRATA_CASE_DIR", Path(__file__).resolve().parent.parent))
RUN.mkdir(parents=True, exist_ok=True)
LABEL = None
FORWARD = 0
PERFORMANCE = os.environ.get("STRATA_PROBE_MODE") == "performance"
OBSERVATIONS = []
TRANSFERS = []


def emit(event, **data):
    if PERFORMANCE:
        OBSERVATIONS.append({"event": event, "label": LABEL, **data})
        return
    with (RUN / "diagnostic-events.jsonl").open("a") as out:
        out.write(
            json.dumps({"event": event, "label": LABEL, "time": time.time(), **data})
            + "\n"
        )


def install():
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.base_prefix_cache import EvictParams, MatchPrefixParams
    from sglang.srt.mem_cache.l2_transfer import L2TransferEngine
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.model_executor.model_runner import ModelRunner

    if getattr(Scheduler, "_strata_probes_installed", False):
        return
    Scheduler._strata_probes_installed = True

    def control(self, action, label=None, input_ids=None):
        global LABEL, FORWARD
        torch.cuda.synchronize()
        cache = self.tree_cache
        # Complete the experiment's own outstanding write-through acknowledgements.
        if cache.cache_controller is not None or cache.linker is not None:
            if cache.linker is not None:
                cache.linker.cache_linker.tasks.join()
            cache.writing_check()
            cache.loading_check()
            if cache.granulekv is not None:
                cache.granulekv.runtime.drain()
                cache.granulekv.poll()
        assert (
            self.is_fully_idle()
        ), "Control requires fully idle serving; retry after scheduler drains"
        if action == "label":
            LABEL, FORWARD = label, 0
        elif action == "begin_measure":
            OBSERVATIONS.clear()
            TRANSFERS.clear()
            LABEL = label
            torch.cuda.reset_peak_memory_stats()
        elif action == "end_measure":
            for name, ack in TRANSFERS:
                emit(
                    "transfer_timing",
                    direction=name,
                    elapsed_ms=(
                        ack.start_event.elapsed_time(ack.finish_event)
                        if ack.timing_enabled
                        else None
                    ),
                )
            (RUN / f"observations_{label}.json").write_text(
                json.dumps(
                    {
                        "events": OBSERVATIONS,
                        "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "gpu_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    },
                    indent=2,
                )
                + "\n"
            )
            LABEL = None
        elif action == "reset":
            assert self.flush_cache(), "Idle full reset failed"
        elif action in ("evict_gpu", "evict_ssd", "evict_tail"):
            assert cache.cache_controller is not None
            prefixes = input_ids if isinstance(input_ids[0], list) else [input_ids]
            befores = [
                cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", prefix))))
                for prefix in prefixes
            ]
            assert all(
                len(m.device_indices) == len(p) for m, p in zip(befores, prefixes)
            )
            freed = torch.cat([m.device_indices for m in befores]).unique()
            keep = 0
            if action == "evict_tail":
                assert len(prefixes) == 1
                keep = len(prefixes[0]) // 32 * 16
                cache.match_prefix(
                    MatchPrefixParams(key=RadixKey(array("q", prefixes[0][:keep])))
                )
                freed = befores[0].device_indices[keep:]
            eviction = cache.evict(
                EvictParams(
                    num_tokens=(
                        len(prefixes[0]) - keep if keep else cache.evictable_size()
                    )
                )
            )
            if action == "evict_tail":
                cache.evict_host(eviction.num_tokens_evicted)
            elif action == "evict_ssd":
                host = cache.host_pool_group.anchor_entry.host_pool
                cache.evict_host(host.size)
                # All prefixes have been demoted; poison the freed CPU storage
                # too. Live host ownership must be zero before this operation.
                assert host.available_size() == host.size
                host.kv_buffer.fill_(float("nan"))
            from types import SimpleNamespace

            afters = [
                cache.match_prefix(
                    MatchPrefixParams(
                        key=RadixKey(array("q", prefix)),
                        req=SimpleNamespace(rid="probe", session=None),
                    )
                )
                for prefix in prefixes
            ]
            if cache.granulekv is not None:
                cache.granulekv.release_request("probe")
            assert all(
                len(m.device_indices) == keep and m.host_hit_length >= len(p) - keep
                for m, p in zip(afters, prefixes)
            ), "Not a proven CPU-only prefix"
            # Poison the now-freed GPU slots, so surviving stale bytes cannot pass a restore check.
            pool = self.token_to_kv_pool_allocator.get_kvcache()
            if not PERFORMANCE:
                for k, v in zip(pool.k_buffer, pool.v_buffer):
                    k[freed] = float("nan")
                    v[freed] = float("nan")
            torch.cuda.synchronize()
            emit(
                "controlled_gpu_eviction",
                before_device_tokens=sum(len(m.device_indices) for m in befores),
                after_device_tokens=sum(len(m.device_indices) for m in afters),
                after_host_tokens=sum(m.host_hit_length for m in afters),
                evicted_tokens=eviction.num_tokens_evicted,
                freed_slots_poisoned=not PERFORMANCE,
            )
        elif action == "snapshot":
            match = cache.match_prefix(
                MatchPrefixParams(key=RadixKey(array("q", input_ids)))
            )
            record = {
                "granulekv_stats": (
                    dict(cache.granulekv.runtime.stats) if cache.granulekv else None
                ),
                "restore_complete": (
                    cache.granulekv.last_restore.complete
                    if cache.granulekv and cache.granulekv.last_restore
                    else None
                ),
                "cache_class": type(cache).__name__,
                "device_tokens": len(match.device_indices),
                "host_hit_tokens": match.host_hit_length,
                "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            }
            host = getattr(cache.cache_controller, "mem_pool_host", None)
            if host is not None and hasattr(host, "anchor_entry"):
                host = host.anchor_entry.host_pool
            if host is not None:
                record["host_pool"] = {
                    k: getattr(host, k, None)
                    for k in [
                        "size",
                        "page_num",
                        "size_per_token",
                        "page_size",
                        "layout",
                        "can_use_jit",
                        "can_use_write_back_jit",
                    ]
                }
                record["host_pool"]["allocated_kv_bytes"] = (
                    host.kv_buffer.numel() * host.kv_buffer.element_size()
                )
            assert len(match.device_indices) == len(input_ids), record
            pool = self.token_to_kv_pool_allocator.get_kvcache()
            indices = match.device_indices
            kv = torch.stack(
                [
                    torch.stack([k[indices], v[indices]])
                    for k, v in zip(pool.k_buffer, pool.v_buffer)
                ]
            ).cpu()
            torch.save(kv, RUN / f"kv_{label}.pt")
            (RUN / f"state_{label}.json").write_text(
                json.dumps(record, indent=2) + "\n"
            )
            emit("snapshot", **record)
        else:
            raise ValueError(action)
        torch.cuda.synchronize()
        cache.sanity_check()

    Scheduler.strata_control = control
    original_run = Scheduler.run_batch

    def run_batch(self, batch, *args, **kwargs):
        if LABEL:
            emit(
                "forward_batch",
                mode=str(batch.forward_mode),
                requests=len(batch.reqs),
                reqs=[
                    {
                        "rid": r.rid,
                        "device_prefix_tokens": len(r.prefix_indices),
                        "host_hit_length": r.host_hit_length,
                        "input_tokens": len(r.origin_input_ids),
                    }
                    for r in batch.reqs
                ],
            )
        return original_run(self, batch, *args, **kwargs)

    Scheduler.run_batch = run_batch
    original_forward = ModelRunner.forward

    def forward(self, batch, *args, **kwargs):
        global FORWARD
        positions = (
            batch.seq_lens[: batch.batch_size].detach().cpu().tolist()
            if LABEL and not PERFORMANCE
            else None
        )
        result = original_forward(self, batch, *args, **kwargs)
        if LABEL and not PERFORMANCE:
            logits = getattr(result.logits_output, "next_token_logits", None)
            if logits is not None:
                torch.save(
                    logits[: batch.batch_size].detach().cpu(),
                    RUN / f"logits_{LABEL}_{FORWARD:03d}.pt",
                )
                (RUN / f"positions_{LABEL}_{FORWARD:03d}.json").write_text(
                    json.dumps(positions) + "\n"
                )
                FORWARD += 1
        return result

    ModelRunner.forward = forward
    original_h2d = L2TransferEngine.submit_host_to_device

    def h2d(self, transfers, **kwargs):
        result = original_h2d(self, transfers, **kwargs)
        if LABEL:
            # Synchronization is deliberately confined to the correctness run.
            if not PERFORMANCE:
                result.finish_event.synchronize()
            else:
                TRANSFERS.append(("h2d", result))
            emit(
                "h2d_submitted" if PERFORMANCE else "h2d_completed",
                backend=self.io_backend,
                layers=kwargs["layer_num"],
                tokens=[t.host_indices.numel() for t in transfers],
                bytes=sum(
                    t.host_indices.numel() * t.host_pool.size_per_token
                    for t in transfers
                ),
                elapsed_ms=(
                    result.start_event.elapsed_time(result.finish_event)
                    if result.timing_enabled and not PERFORMANCE
                    else None
                ),
            )
        return result

    L2TransferEngine.submit_host_to_device = h2d
    original_d2h = L2TransferEngine.submit_device_to_host

    def d2h(self, transfers):
        result = original_d2h(self, transfers)
        if LABEL and PERFORMANCE:
            TRANSFERS.append(("d2h", result))
            emit(
                "d2h_submitted",
                backend=self.io_backend,
                bytes=sum(
                    t.host_indices.numel() * t.host_pool.size_per_token
                    for t in transfers
                ),
            )
        return result

    L2TransferEngine.submit_device_to_host = d2h
