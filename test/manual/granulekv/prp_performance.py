"""Rotate IO variants at the existing idle TP2 boundary. One committed SSD prefix."""

import hashlib
import json
import os
from pathlib import Path


def install():
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.mem_cache.storage.granulekv.multigpu.readv import select_mode
    from sglang.srt.mem_cache.storage.granulekv.multigpu.tp import TPSelector

    original = Scheduler.granulekv_experiment
    selected = TPSelector._selected_pages
    control_file = Path(os.environ["GRANULEKV_TP_GATE_RUN"]) / "read-mode"
    digest = None

    def pages(self, mask):
        result = selected(self, mask)
        if digest is not None:
            digest.update(repr(result).encode())
        return result

    def report(self, action, report_path=None):
        nonlocal digest
        sparse = self.tree_cache.granulekv_sparse
        local = sparse.tp_context.in_control
        result = original(self, action, report_path)
        # Only after a successful idle check, drain, and clear on both ranks.
        if local and action in ("cold", "hot"):
            mode, check = control_file.read_text().split()
            connector = sparse.runtime.connector
            connector.read_limit = select_mode(mode, connector.read_capabilities)
            digest = hashlib.sha256() if check == "verify" else None
        elif local and action == "status" and digest is not None:
            Path(str(report_path) + ".selection").write_text(digest.hexdigest())
            digest = None
        return result

    Scheduler.granulekv_experiment = report
    TPSelector._selected_pages = pages


def run(engine, control, ids, output, directory, results, native):
    from multigpu_performance import check_rank
    from mix_performance import measure
    from mix_workloads import digest

    assert len(ids) == 131072 and output == 32 and results["overlap"]
    geometry = (48, 16, 98304)
    assert all(
        cap["kv_bytes_per_token_per_rank"] == geometry[-1]
        for cap in json.loads((directory / "preflight.json").read_text())
    )
    results.update(
        input_tokens=len(ids),
        input_sha256=digest(ids),
        geometry=geometry,
        seed=42,
        chunk=1024,
        cuda_graph=False,
        stream_interval=1,
        timing="Engine submission through status RPC with tail drain",
    )
    mode_file = directory / "read-mode"
    reference = []
    selection = None
    modes = ["16", "32", "auto"]
    # Outside timing, compare the actual selected sparse pages at every layer.
    for mode in modes:
        mode_file.write_text(mode + " verify")
        control("cold")
        replies = engine.generate(
            input_ids=[ids, ids],
            sampling_params=dict(temperature=0, max_new_tokens=2, ignore_eos=True),
        )
        control("status")
        traces = sorted(directory.glob("*-status.json.rank-0.json.selection"))
        path = traces[-1]
        hashes = [
            path.read_text(),
            path.with_name(path.name.replace("rank-0", "rank-1")).read_text(),
        ]
        if selection is None:
            selection = hashes[0]
            reference = replies[0]["output_ids"]
        assert all(x == selection and x != hashlib.sha256().hexdigest() for x in hashes)
        assert all(r["output_ids"] == reference for r in replies)
        results.setdefault("selection_checks", {})[mode] = hashes
        print("verified sparse selection", mode, hashes[0], flush=True)

    def sample(mode, repeat, n, batch, cache):
        nonlocal reference
        mode_file.write_text(mode + " timed")
        before = control(cache)
        row = measure(engine, control, ids, batch, n)
        after = row.pop("report")
        row["tpot_seconds"] = [
            (end - first) / (n - 1)
            for first, end in zip(row["ttft_seconds"], row["output_finished_seconds"])
        ]
        row["rank_deltas"] = [
            check_rank(b, a, batch, n, cache, geometry)
            for b, a in zip(before["ranks"], after["ranks"], strict=True)
        ]
        assert len(row["rank_deltas"]) == 2
        for delta in row["rank_deltas"]:
            io = delta["io"]
            count = 786336 if cache == "cold" else 0
            assert io["cpu_read_bytes"] + io["gpu_read_bytes"] == count * 16384
            assert io.get("readv_segments", 0) == (0 if mode == "16" else count)
            expected = {"16": 0, "32": count // 2, "auto": count // 8}
            assert io.get("readv_commands", 0) == expected[mode]
            assert io["gpu_read_bytes"] == (54 * 2**20 if cache == "cold" else 0)
        for reply in row["outputs"]:
            tokens = reply["output_ids"]
            assert tokens[:1] == native["output_ids"]
            assert tokens[: len(reference)] == reference
            reference = tokens
        row.update(mode=mode, repeat=repeat, n=n, cache=cache)
        results["cases"].append(row)
        (directory / "partial.json").write_text(json.dumps(results, indent=2) + "\n")
        print(
            "verified",
            n,
            repeat,
            mode,
            cache,
            batch,
            max(row["ttft_seconds"]),
            row["service_with_drain_seconds"],
            flush=True,
        )

    for repeat in range(5):
        shift = repeat % len(modes)
        for mode in modes[shift:] + modes[:shift]:
            for batch, cache in [(1, "cold"), (2, "cold"), (2, "hot")]:
                sample(mode, repeat, 32, batch, cache)
    # Prefer 32 KiB as on the fixed-slot curve unless four layers improve
    # median time to the last first-token of cold B2 by another 5% or more.
    from statistics import median

    def latency(mode):
        return median(
            max(row["ttft_seconds"])
            for row in results["cases"]
            if row["batch"] == 2 and row["cache"] == "cold" and row["mode"] == mode
        )

    candidate = "auto" if latency("auto") < latency("32") * 0.95 else "32"
    results["candidate"] = candidate
    for mode in ("16", candidate):
        for batch, cache in [(1, "cold"), (2, "cold"), (2, "hot")]:
            sample(mode, 0, 128, batch, cache)
