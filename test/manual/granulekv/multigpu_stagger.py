"""Event-driven TP2 admission checks. No arrival-rate benchmark or timers."""

import asyncio


def install():
    """Count actual scheduler states during the diagnostic requests only."""
    from sglang.srt.mem_cache.storage.granulekv.multigpu.tp import TPCoordinator

    import hashlib
    import json
    import os
    from pathlib import Path

    import torch

    from sglang.srt.mem_cache.storage.granulekv.sparse_engine import SparseDispatchBackend
    from sglang.srt.mem_cache.storage.granulekv.sparse_session import SparseSession

    # A cancelled request and a normally finished one must leave the survivor
    # in the same actual batch shapes. Compare every layer, not just text.
    traces = {}
    metadata = SparseDispatchBackend.init_forward_metadata
    finish = SparseSession.finish_layer

    def begin(self, fb):
        result = metadata(self, fb)
        for rid in fb.rids:
            if rid in ("stagger-1-1", "stagger-2-1"):
                traces.setdefault(rid, []).append(
                    dict(batch=len(fb.rids), index=fb.rids.index(rid), layers=[])
                )
        return result

    def record(self, prepared, output):
        result = finish(self, prepared, output)
        rid = self.state.owner.request
        if rid in traces:
            step = traces[rid][-1]
            step["layers"].append([
                prepared.layer,
                hashlib.sha256(repr(prepared.selection.attention).encode()).hexdigest(),
                hashlib.sha256(output.detach().contiguous().view(torch.uint8).cpu().numpy()).hexdigest(),
            ])
            if prepared.layer == self.state.layers - 1:
                rank = self.resources.manager.tp_context.rank
                root = Path(os.environ["GRANULEKV_TP_GATE_RUN"])
                with (root / f"{rid}-rank{rank}.jsonl").open("a") as f:
                    f.write(json.dumps(step) + "\n")
        return result

    SparseDispatchBackend.init_forward_metadata = begin
    SparseSession.finish_layer = record
    original = TPCoordinator.prepare_restore_batch

    def observe(self, scheduler, running_batch):
        running = len(running_batch.reqs)
        batch, active = original(self, scheduler, running_batch)
        if running and batch is not None and any(
            req.rid.startswith("stagger-") for req in batch.reqs
        ):
            self.stats["stagger_admitted_during_decode"] += 1
        if running == scheduler.max_running_requests and any(
            req.rid == "stagger-0-2" for req in scheduler.waiting_queue
        ):
            self.stats["stagger_queue_full_steps"] += 1
        return batch, active

    TPCoordinator.prepare_restore_batch = observe


def run(engine, control, prompt, reference):
    from multigpu_performance import delta

    alternate = prompt[:-1] + [(prompt[-1] + 1) % 151000]
    expected = [item["output_ids"] for item in reference]

    async def episode(cancel, natural=None):
        events = []
        first = [asyncio.Event() for _ in range(3)]
        limits = [natural or (64 if cancel else 16), 20, 4]
        ids = [prompt, alternate if cancel else prompt, prompt]
        rids = [f"stagger-{2 if natural else int(cancel)}-{i}" for i in range(3)]

        async def generate(i):
            if i:
                await first[i - 1].wait()
            events.append(f"submit-{i}")
            stream = await engine.async_generate(
                input_ids=ids[i], rid=rids[i], stream=True,
                sampling_params=dict(temperature=0, max_new_tokens=limits[i], ignore_eos=True),
            )
            final = None
            async for item in stream:
                if item["output_ids"] and not first[i].is_set():
                    events.append(f"first-{i}")
                    first[i].set()
                    if cancel and i == 1 and not natural:
                        events.append("abort-0")
                        engine.tokenizer_manager.abort_request(rids[0])
                if item["meta_info"].get("finish_reason") is not None:
                    final = item
            events.append(f"end-{i}")
            assert final is not None and first[i].is_set(), (events, final)
            return final

        outputs = await asyncio.gather(*(generate(i) for i in range(2 if cancel else 3)))
        print("stagger order", events, flush=True)
        assert events.index("first-0") < events.index("submit-1")
        assert events.index("first-1") < events.index("end-0")
        if cancel and not natural:
            assert outputs[0]["meta_info"]["finish_reason"]["type"] == "abort"
            assert len(outputs[0]["output_ids"]) < limits[0]
        elif not cancel:
            assert events.index("submit-2") < events.index("end-0") < events.index("first-2")
        for i, item in enumerate(outputs):
            tokens = item["output_ids"]
            if not (cancel and i == 0 and not natural):
                assert len(tokens) == limits[i]
            if not cancel or i == 0:
                assert tokens == expected[0][:len(tokens)]
        return dict(events=events, outputs=outputs)

    rows = []
    for cancel in (False, True):
        before = control("cold")
        row = engine.loop.run_until_complete(episode(cancel))
        after = control("status")
        ranks = []
        for a, b in zip(before["ranks"], after["ranks"], strict=True):
            stats = delta(b["stats"], a["stats"])
            io = delta(b["io"], a["io"])
            assert stats["released"] == stats["restores"] == len(row["outputs"])
            assert stats["stagger_admitted_during_decode"] > 0
            if not cancel:
                assert stats["stagger_queue_full_steps"] > 0
            assert stats["attention_batch_size_2"] > 0
            assert stats["attention_batch_size_1"] > 0
            assert not b["layer_completion"]["pending"] and not b["layer_completion"]["failed"]
            assert io["gpu_read_bytes"] + io["cpu_read_bytes"] == (len(prompt) - 16) * 98304
            ranks.append(dict(stats=stats, io=io))
        row["ranks"] = ranks
        # Re-admit after retirement without a cold reset, including after abort.
        reuse = engine.generate(input_ids=prompt, sampling_params=dict(
            temperature=0, max_new_tokens=4, ignore_eos=True))
        assert reuse["output_ids"] == expected[0][:4]
        for a, b in zip(after["ranks"], control("status")["ranks"], strict=True):
            assert b["stats"]["released"] - a["stats"]["released"] == 1
            assert b["host_free"] == a["host_free"]
            for k in ("gpu_read_bytes", "cpu_read_bytes"):
                assert a["io"][k] == b["io"][k]
        if cancel:
            import json
            import os
            from pathlib import Path

            control("cold")
            length = len(row["outputs"][0]["output_ids"])
            replay = engine.loop.run_until_complete(episode(True, length))
            control("status")
            root = Path(os.environ["GRANULEKV_TP_GATE_RUN"])
            for rank in range(2):
                aborted, normal = [
                    [json.loads(line) for line in
                     (root / f"stagger-{case}-1-rank{rank}.jsonl").read_text().splitlines()]
                    for case in (1, 2)
                ]
                print("survivor batches", rank, [s["batch"] for s in aborted],
                      [s["batch"] for s in normal], flush=True)
                assert len(aborted) >= 20 and all(len(s["layers"]) == 48 for s in aborted)
                assert aborted == normal, "survivor batch, selected pages or Attention bytes differ"
            assert replay["outputs"][0]["meta_info"]["finish_reason"]["type"] == "length"
            assert [o["output_ids"] for o in row["outputs"]] == [
                o["output_ids"] for o in replay["outputs"]
            ]
            row["natural_finish"] = replay
            row["same_as_static_batch"] = row["outputs"][1]["output_ids"] == expected[1][:20]
        rows.append(row)
    for rank in control("cold")["ranks"]:
        assert rank["gpu_free"] == rank["gpu_size"] and rank["host_free"] == rank["host_size"]
    return rows
