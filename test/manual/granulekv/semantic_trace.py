"""Diagnostic-only TP2 capture. No reference data is used by serving."""

import json
import os
import random
from pathlib import Path
from time import perf_counter_ns

import numpy as np


def cohort(data):
    rows = data["requests"]
    out = []
    for i, doc in enumerate(data["documents"]):
        rng = random.Random(42 + i)
        choices = [r for r in rows if r["document"] == doc]
        rng.shuffle(choices)
        long = [r for r in choices if r["id"].startswith("longdep_qa")][:4]
        short = [r for r in choices if r["id"].startswith("shortdep_qa")]
        subset = long + short[: 8 - len(long)]
        assert len(subset) == 8
        rng.shuffle(subset)
        out.extend(dict(r, doc=i, seq=j) for j, r in enumerate(subset))
    return out


def install():
    import torch
    from sglang.srt.mem_cache.storage.granulekv.multigpu.tp import (
        TPCoordinator,
        TPSelector,
    )
    from sglang.srt.mem_cache.storage.granulekv.runtime import GranuleKVRuntime
    from sglang.srt.mem_cache.storage.granulekv.sparse_prefix import SparsePrefixCatalog
    from sglang.srt.mem_cache.storage.granulekv.sparse_session import SparseSession

    root = Path(os.environ["GRANULEKV_TP_GATE_RUN"])
    buffers, events = {}, []
    clock = perf_counter_ns
    original = TPSelector._selected_pages
    prepare = SparseSession.prepare_layer
    done = TPCoordinator.release
    read = GranuleKVRuntime.read_sparse_async

    def keys(self, record, layer, k):
        i = int(record.lease.rsplit(":", 1)[1])
        rank = torch.distributed.get_rank()
        if not layer:
            self.means = np.lib.format.open_memmap(
                root / f"mean-{i}-{rank}.npy",
                mode="w+",
                dtype="float16",
                shape=(48, record.tokens // 16, 4, 128),
            )
        self.means[layer] = k.view(-1, 16, 4, 128).float().mean(1).numpy()
        if layer == 47:
            self.means.flush()
            del self.means

    def demand(self, rid, reads, ready, *, speculative=False):
        t0 = clock()
        f = read(self, rid, reads, ready, speculative=speculative)
        row = [int(speculative), reads[0].layer, len(reads), t0, clock(), 0, 0]
        events.append(row)
        result = f.result

        def finish(*a, **kw):
            row[5] = clock()
            value = result(*a, **kw)
            row[6] = clock()
            return value

        f.result = finish
        return f

    def local(self, selected):
        self.local_mask = selected.clone()
        return original(self, selected)

    def capture(self, request, layer, selection, keys, query, new_k, new_v, *, rid):
        t = clock()
        key = request.owner.request
        # Before rolling feedback can use the same selector again.
        local_mask = self.selector.local_mask
        result = prepare(
            self, request, layer, selection, keys, query, new_k, new_v, rid=rid
        )
        end = clock()
        n = self.resources.max_tokens // 16 + 2
        actual = np.zeros(n, dtype=bool)
        actual[list(selection.history)] = True
        mask = torch.zeros(n, dtype=torch.bool, device=query.device)
        mask[: len(local_mask)] = local_mask
        buf = buffers.setdefault(key, [])
        buf.append(
            (
                np.packbits(actual),
                mask,
                new_k[-1].detach().clone(),
                (
                    layer,
                    selection.history_tokens,
                    selection.query_tokens,
                    result.gpu_hits,
                    result.cpu_reads,
                    result.ssd_reads,
                    t,
                    end,
                ),
            )
        )
        return result

    def release(self, req):
        rank = self.tp_context.rank
        key = req.rid
        rows = buffers.pop(key, [])
        result = done(self, req)
        if rows:
            if not key.startswith("sem-") or not key[4:].isdigit():
                raise ValueError("unexpected diagnostic request")
            path = root / f"{key}-{rank}.npz"
            actual, local, k, counts = zip(*rows)
            np.savez(
                path,
                actual=np.stack(actual),
                local=np.packbits(torch.stack(local).cpu().numpy(), axis=1),
                k=torch.stack(k).half().cpu().numpy(),
                counts=np.asarray(counts),
                io=np.asarray(events, dtype=np.int64),
            )
            events.clear()
        return result

    SparsePrefixCatalog.verified_keys = keys
    TPSelector._selected_pages = local
    SparseSession.prepare_layer = capture
    TPCoordinator.release = release
    GranuleKVRuntime.read_sparse_async = demand


def collect(engine, control, run, data):
    from loogle_data import MODEL, prompt_ids, token_digest
    from transformers import AutoTokenizer

    bundle = json.loads((data / "bundle.json").read_text())
    rows = cohort(bundle)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    (run / "cohort.json").write_text(json.dumps(rows))
    for i, r in enumerate(rows):
        if i % 32 == 0:
            control("corpus-group-" + r["group"])
        ids = prompt_ids(tokenizer, bundle["documents"][r["document"]], r["question"])
        assert token_digest(ids) == r["token_sha256"]
        reply = engine.generate(
            input_ids=ids,
            rid=f"sem-{i}",
            sampling_params={
                "temperature": 0,
                "ignore_eos": True,
                "max_new_tokens": 32,
            },
        )
        assert len(reply["output_ids"]) == 32
        with (run / "results.jsonl").open("a") as f:
            print(json.dumps({"i": i, "ids": reply["output_ids"]}), file=f)
        print("semantic trace", i + 1, "of", len(rows), flush=True)
        if i % 32 == 31:
            for report in control("status", "status-" + r["group"])["ranks"]:
                assert not report["layer_completion"]["pending"]
                assert not report["layer_completion"]["failed"]
