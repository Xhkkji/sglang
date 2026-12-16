"""Reproduce a final Decode / unrelated cold Extend at a known boundary.

Only installed in a separate diagnostic HTTP run, never in throughput trials.
"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from threading import Event
from time import monotonic

from loogle_http import ensure, events
import requests


def install():
    from sglang.srt.mem_cache.storage.granulekv.sparse_engine import (
        SparseEngineCoordinator,
    )

    original = SparseEngineCoordinator.prepare_restore_batch

    def controlled(self, scheduler, running_batch):
        if scheduler.waiting_queue and len(running_batch.reqs) == 1:
            current = running_batch.reqs[0]
            new = scheduler.waiting_queue[0]
            if (
                current.rid.startswith("check-terminal-")
                and new.rid == current.rid + "-new"
            ):
                if len(current.output_ids) < 31:
                    return None, running_batch
                if len(current.output_ids) != 31:
                    raise RuntimeError("missed diagnostic boundary")
        return original(self, scheduler, running_batch)

    SparseEngineCoordinator.prepare_restore_batch = controlled


def exercise(url, root, rows, control):
    def generate(i, rid, progress=None):
        body = dict(
            rid=rid,
            input_ids=rows[i].prompt,
            stream=True,
            sampling_params=dict(max_new_tokens=32, temperature=0, ignore_eos=True),
        )
        times = []
        with requests.post(url + "/generate", json=body, stream=True, timeout=180) as r:
            r.raise_for_status()
            for line in r.iter_lines(chunk_size=1):
                if line.startswith(b"data: ") and not line.endswith(b"[DONE]"):
                    msg = json.loads(line[6:])
                    ensure("error" not in msg, str(msg)[:180])
                    n = msg["meta_info"]["completion_tokens"]
                    if not times or n > times[-1][0]:
                        times.append((n, monotonic()))
                    if progress and n >= 8:
                        progress.set()
        ensure([t[0] for t in times[-2:]] == [31, 32], "missing terminal timestamps")
        return times

    pairs = []
    for trial in range(2):
        old = f"check-terminal-{trial}"
        new = old + "-new"
        control("corpus-group-A", old + "-before")
        ready = Event()
        with ThreadPoolExecutor(max_workers=2) as clients:
            a = clients.submit(generate, 0, old, ready)
            ensure(ready.wait(90), "missing old Decode")
            b = generate(2, new)
            times = a.result()
        report = control("status", old + "-after")["ranks"][0]
        if os.environ["GKV_TP1_DELIVERY"] == "1":
            (event,) = report["deliveries"]
            ensure(
                event["rids"] == [old]
                and event["rid"] == new
                and event["end"] < b[0][1],
                "terminal delivery at wrong boundary",
            )
        records = {r["rid"]: r for r in events(root, 0)}
        result = [records[i] for i in (old, new)]
        ensure(all(len(r["ids"]) == 32 for r in result), "request failed")
        ensure(records[new]["arrival"] < times[-2][1], "late injection")
        pairs.append(
            dict(
                old=times,
                new=b,
                records=result,
                gap_s=times[-1][1] - times[-2][1],
                elapsed_s=b[-1][1] - times[0][1],
            )
        )
    (root / "terminal.json").write_text(json.dumps(pairs, indent=2))
