"""Out-of-band HTTP cancellation check. No scheduler decisions are forced."""

from concurrent.futures import ThreadPoolExecutor
import json
from threading import Event
from time import monotonic, sleep

import requests

from loogle_http import ensure, events


def cancel_held(url, root, rows, control, *, step=1):
    def generate(index, rid, progress):
        body = dict(
            rid=rid,
            input_ids=rows[index].prompt,
            stream=True,
            sampling_params=dict(max_new_tokens=20, temperature=0, ignore_eos=True),
        )
        with requests.post(url + "/generate", json=body, stream=True, timeout=180) as r:
            r.raise_for_status()
            for line in r.iter_lines(chunk_size=1):
                if not line.startswith(b"data: {"):
                    continue
                info = json.loads(line[6:]).get("meta_info", {})
                if progress and info.get("completion_tokens", 0) >= 8:
                    progress.set()

    for trial in range(2):
        label = f"held-cancel-{trial}" if step == 1 else f"held-cancel-step2-{trial}"
        control("corpus-group-A", label + "-before")
        progress = Event()
        first = label + "-running"
        second = label + "-restore"
        with ThreadPoolExecutor(max_workers=2) as pool:
            # The second-step abort is a separate, untimed coverage case.
            # Use the shorter independent 14,480-token Decode from group A.
            a = pool.submit(generate, 1 if step == 1 else 6, first, progress)
            ensure(progress.wait(60), "first request did not decode")
            b = pool.submit(generate, 2, second, None)
            deadline = monotonic() + 30
            while (
                not (root / second).exists() and not b.done() and monotonic() < deadline
            ):
                sleep(0.003)
            if (root / second).exists():
                requests.post(
                    url + "/abort_request",
                    json={"rid": second, "abort_all": False},
                    timeout=30,
                ).raise_for_status()
            a.result()
            b.result()
        after = control("status", label + "-after")
        cancelled = []
        for i, r in enumerate(after["ranks"]):
            trace = json.loads(
                (root / f"{label}-after.json.rank-{i}.json.pipeline").read_text()
            )
            log = {e["rid"]: e for e in events(root, i)}
            ensure(
                log[first]["output"] == 20
                and not r["layer_completion"]["pending"]
                and not r["layer_completion"]["failed"],
                "overlap cleanup failed",
            )
            held = sum(e.get("decision") == "hold" for e in trace) >= step
            if held:
                ensure(
                    any(e.get("decision") == "cancel" for e in trace)
                    and not any(second in e.get("rids", []) for e in trace)
                    and log[second]["output"] == 0,
                    "retained request ran despite abort",
                )
            cancelled.append(held)
        ensure(cancelled[0] == cancelled[1], "inconsistent held state")
        if all(cancelled):
            print("retained abort PASS", label, flush=True)
            return
    print("retained abort skipped: no eligible cold pair at step", step, flush=True)
