"""Observation only. Each npy record is one unchanged logical transfer, in submission order."""

import hashlib
import itertools
import os
from pathlib import Path

import numpy as np

FIELDS = [
    ("ssd", "<u8"),
    ("region", "<u4"),
    ("offset", "<u8"),
    ("size", "<u4"),
    ("gpu", "?"),
]


def phase(run, count, name):
    (run / "trace-phase").write_text(f"{count}-{name}")


def install():
    from sglang.srt.mem_cache.storage.granulekv.multigpu.connector import (
        MultiGPUConnector,
    )
    from sglang.srt.mem_cache.storage.granulekv.runtime import GranuleKVRuntime

    run = Path(os.environ["GRANULEKV_TP_GATE_RUN"])
    serial = itertools.count()
    pending = {}
    enqueue = GranuleKVRuntime._submit
    submit = MultiGPUConnector.submit

    def observe_priority(self, kind, *args, priority=0):
        if kind == "sparse_read":
            pending[id(args[0])] = "prefetch" if priority else "demand"
        return enqueue(self, kind, *args, priority=priority)

    def observe(self, descriptors):
        label = (run / "trace-phase").read_text()
        kind = pending.pop(
            id(descriptors), "write" if descriptors["operations"][0] else "other"
        )
        if not label.endswith("-reference"):
            host = self.host_tensor
            hr, _ = self.region(host.data_ptr(), host.untyped_storage().nbytes())
            rank = self.identity["rank"]
            batch = np.empty(len(descriptors["operations"]), dtype=FIELDS)
            batch["ssd"] = descriptors["ssd_byte_offsets"]
            batch["ssd"] -= self.config["ssd_offset"]
            batch["region"] = descriptors["region_ids"]
            batch["offset"] = descriptors["region_offsets"]
            batch["size"] = descriptors["lengths"]
            batch["gpu"] = batch["region"] != hr
            # For this TP2 geometry slot, layer, K/V are exactly recoverable from ssd.
            np.save(
                run / f"{label}-r{rank}-{next(serial):06}-{kind}.npy",
                batch,
                allow_pickle=False,
            )
        return submit(self, descriptors)

    GranuleKVRuntime._submit = observe_priority
    MultiGPUConnector.submit = observe


def measure(run, engine, control, ids, output, populated):
    n = len(ids)
    result = dict(
        tokens=n,
        populated=populated,
        input_sha256=hashlib.sha256(np.asarray(ids, dtype="<i8").tobytes()).hexdigest(),
        samples={},
    )
    reference = None
    for label, batch in [("reference", 2), ("cold1", 1), ("cold2", 2), ("hot2", 2)]:
        phase(run, n, label)
        hot = label == "hot2"
        before = control("hot" if hot else "cold")
        generated = engine.generate(
            input_ids=[ids] * batch,
            sampling_params=dict(temperature=0, max_new_tokens=output, ignore_eos=True),
        )
        after = control("status")
        assert len(generated) == batch
        if reference is None:
            reference = generated[0]["output_ids"]
        assert len(reference) == output and all(
            x["output_ids"] == reference for x in generated
        )
        ranks = []
        for a, b in zip(before["ranks"], after["ranks"], strict=True):
            held = a["sparse_reserved_gpu_tokens"] if hot else 0
            assert (
                a["gpu_free"] + held == a["gpu_size"]
                and (a["host_free"] < a["host_size"]) == hot
            )
            io = {k: v - a["io"].get(k, 0) for k, v in b["io"].items()}
            if hot:
                assert held == 65536 and io["history_h2d_bytes"] > 0
            expected = 0 if hot else ((n - 1) // 16) * 48 * 32768
            assert io["gpu_read_bytes"] + io["cpu_read_bytes"] == expected
            assert b["stats"]["released"] - a["stats"].get("released", 0) == batch
            assert (
                not b["layer_completion"]["pending"]
                and not b["layer_completion"]["failed"]
            )
            ranks.append(io)
        result["samples"][label] = dict(outputs=reference, ranks=ranks)
        print(n, label, ranks, flush=True)
    assert result["samples"]["cold2"] == result["samples"]["reference"]
    return result
