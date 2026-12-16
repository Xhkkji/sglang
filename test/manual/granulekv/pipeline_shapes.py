"""Untimed HTTP controls for the batch-sensitive third question in group B."""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
import json
from time import monotonic

import requests

from loogle_http import ensure, events, load

# Reproduce the exact three observed transitions into the new Extend.
BOUNDARIES = {0: 31, 2: 30, 4: 28}


def pair_id(n):
    return f"check-shape-{n}"


def defer_pair(scheduler, running):
    if not scheduler.waiting_queue or len(running.reqs) != 1:
        return False
    old = running.reqs[0]
    for n, limit in BOUNDARIES.items():
        if (
            old.rid == pair_id(n) + "-old"
            and scheduler.waiting_queue[0].rid == pair_id(n) + "-new"
        ):
            return len(old.output_ids) < limit
    return False


def shape_factory(base):
    class FixedShape(base):
        def decide(self, c, batch, running, reads):
            # Only the diagnostic shapes pin admission and disable optional
            # Bubble. Their latency is NEVER part of the benchmark.
            if batch.reqs[0].rid.startswith("check-shape-"):
                return batch, running
            return super().decide(c, batch, running, reads)

    return FixedShape


def exercise_shapes(url, run, data, control, tok, *, delivery=False):
    from sglang.benchmark.datasets.frozen_prefix import FrozenPrefixDataset

    rows = FrozenPrefixDataset(str(data / "B-8.json"), 8).load(tok)
    ensure("2161aab4" in rows[2].extra_request_body["rid"], "wrong B question")

    def generate(index, rid, progress=None):
        body = dict(
            rid=rid,
            input_ids=rows[index].prompt,
            stream=True,
            sampling_params=dict(max_new_tokens=32, temperature=0, ignore_eos=True),
        )
        times = []
        with requests.post(url + "/generate", json=body, stream=True, timeout=180) as r:
            r.raise_for_status()
            for line in r.iter_lines(chunk_size=1):
                if line.startswith(b"data: ") and not line.endswith(b"[DONE]"):
                    msg = json.loads(line[6:])
                    ensure("error" not in msg, str(msg)[:200])
                    n = msg["meta_info"]["completion_tokens"]
                    if not times or n > times[-1][0]:
                        times.append([n, monotonic()])
                    if progress and n >= 8:
                        progress.set()
        ensure(times[-1][0] == 32, "incomplete shape control")
        return times

    out = {}
    (run / "read-mode").write_text("32 time")
    for n in BOUNDARIES:
        label = pair_id(n)
        old, new = label + "-old", label + "-new"
        control("corpus-group-B", label + "-before")
        ready = Event()
        with ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(generate, 1, old, ready)
            ensure(ready.wait(90), "missing control Decode")
            generate(2, new)
            times = a.result()
        control("status", label + "-after")
        for rank in (0, 1):
            trace = load(run / f"{label}-after.json.rank-{rank}.json.pipeline")
            forwards = [
                e for e in trace if e["event"] == "forward" and new in e["rids"]
            ]
            sizes = [len(e["rids"]) for e in forwards if e["mode"] == "DECODE"]
            ensure(
                len(sizes) >= 31
                and sizes[:n] == [2] * n
                and all(k == 1 for k in sizes[n:]),
                f"wrong controlled shape {label}: {sizes}",
            )
            if delivery and n == 0:
                handoff = [
                    e for e in trace if e["event"] == "delivery" and e["rid"] == new
                ]
                ensure(
                    len(handoff) == 1
                    and handoff[0]["rids"] == [old]
                    and handoff[0]["end"] <= forwards[0]["begin"]
                    and times[-1][1] < forwards[0]["begin"],
                    "terminal response delayed until new Extend",
                )
            item = next(e for e in events(run, rank) if e["rid"] == new)
            ensure(len(item["ids"]) == 32, "missing control tokens")
            result = dict(
                ids=item["ids"],
                selection=item["selection"],
                text=tok.decode(item["ids"], skip_special_tokens=True),
                decode_sizes=sizes,
                last_gap=times[-1][1] - times[-2][1],
            )
            if rank == 0:
                out[n] = result
            else:
                ensure(out[n] == result, "rank mismatch in controlled generation")
        (run / "shapes.json").write_text(json.dumps(out, indent=2))
        print("shape control PASS", label, flush=True)
