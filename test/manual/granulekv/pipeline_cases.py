"""Fixed D0-D5 workload; each run uses the same immutable corpus."""

import json
import math
import os
import re

from loogle_http import ensure, events, delta, replay, measure, request


def validate(task, cases, offset):
    seq = cases.split(",")
    if (
        task != "serve"
        or not all(
            re.fullmatch(r"D[0-5](-[1-9][0-9]*)?|(?:low|high|auto)-[ABC]", s)
            for s in seq
        )
        or len(set(seq)) != len(seq)
    ):
        raise ValueError("invalid or repeated pipeline case")
    if offset is not None and not (math.isfinite(offset) and 0 < offset < 120):
        raise ValueError("invalid injection time")
    if not offset and any(s.startswith("D") for s in seq) and seq[0] != "D0":
        raise ValueError("start with D0 or supply its frozen --offset")


def run_cases(url, run, data, control, tok):
    from sglang.benchmark.datasets.frozen_prefix import FrozenPrefixDataset

    cases = os.environ["GKV_CASES"].split(",")
    offset = float(os.environ["GKV_OFFSET"])
    spec = dict(
        version=os.environ["GKV_PIPELINE"],
        trace=os.environ["GKV_TRACE"] == "1",
        cases=cases,
        offset=offset,
    )
    (run / "pipeline.json").write_text(json.dumps(spec))
    for label in cases:
        auto = label.startswith(("D5", "auto"))
        (run / "read-mode").write_text(("auto" if auto else "32") + " time")
        if not label.startswith("D"):
            measure(
                url,
                run,
                data,
                control,
                tok,
                label[-1],
                8,
                0.08511664091559715 * (0.5 if label.startswith("low") else 0.9),
                label,
            )
            continue
        rows = FrozenPrefixDataset(str(data / "A-8.json"), 8).load(tok)
        kind = label.split("-")[0]
        indices = {
            "D0": [1],
            "D1": [1, 2],
            "D2": [1, 6],
            "D3": [1, 5],
            "D4": [1, 2],
            "D5": [1, 2],
        }[kind]
        selected = [rows[i] for i in indices]
        for i, row in enumerate(selected):
            row.timestamp = i * offset * 1000
            row.output_len = 32 if i else 128
            row.extra_request_body["rid"] = label + "-" + row.extra_request_body["rid"]
        before = control("corpus-group-A", label + "-before")
        ensure(
            all(
                r["gpu_free"] == r["gpu_size"] == 65536
                and r["host_free"] == r["host_size"] == 174768
                for r in before["ranks"]
            ),
            "cold budget mismatch",
        )
        if kind == "D4":
            request(url, rows[3].prompt, label + "-warm")
            control("status", label + "-warm")
            before = control("hot", label + "-hot")
            ensure(
                all(r["host_free"] < r["host_size"] for r in before["ranks"]),
                "hot control lost backing",
            )
        result = replay(url, run, tok, selected, 1, label)
        after = control("status", label + "-after")
        ensure(
            all(result["success"])
            and result["output_lens"] == [r.output_len for r in selected],
            "bad HTTP outputs",
        )
        ranks = []
        details = []
        ids = [r.extra_request_body["rid"] for r in selected]
        for rank, (a, b) in enumerate(
            zip(before["ranks"], after["ranks"], strict=True)
        ):
            stats = delta(a["stats"], b["stats"])
            io = delta(a["io"], b["io"])
            ensure(
                stats["restores"] == stats["released"] == len(ids)
                and not stats.get("rejected")
                and not b["layer_completion"]["pending"]
                and not b["layer_completion"]["failed"],
                "incomplete restore",
            )
            ev = {e["rid"]: e for e in events(run, rank)}
            for i, rid in enumerate(ids):
                e = ev[rid]
                ensure(
                    e["prefix"]
                    == [17664, 23152, 31200, 31200, 17664, 23152, 14480, 14480][
                        indices[i]
                    ]
                    and e["tokens"] == selected[i].prompt_len
                    and e["output"] == selected[i].output_len,
                    "wrong prefix or output",
                )
                if rank == 0:
                    details.append(
                        dict(
                            **e,
                            send=result["send_times"][i],
                            ttft=result["ttfts"][i],
                            e2e=result["latencies"][i],
                            text=result["generated_texts"][i],
                        )
                    )
                else:
                    details[i]["retired"] = max(details[i]["retired"], e["retired"])
            # One shared full template page. D4 warms the second document and that page.
            pages = sum(
                r["prefix"] // 16 for r in details[: 1 if kind in ("D3", "D4") else 2]
            ) - (kind != "D0" and kind != "D3")
            ensure(
                io["gpu_read_bytes"] + io["cpu_read_bytes"] == pages * 1572864,
                "unexpected read amplification",
            )
            ranks.append(dict(stats=stats, io=io, unique_bytes=pages * 1572864))
        if kind == "D0" and not offset:
            offset = result["ttfts"][0] + sum(result["itls"][0][:7])
            (run / "offset.json").write_text(json.dumps(offset))
        elapsed = max(x["send"] + x["e2e"] for x in details) - details[0]["send"]
        summary = dict(
            label=label,
            offset=offset,
            ranks=ranks,
            requests_detail=details,
            http_s=elapsed,
            through_release_s=max(
                elapsed, max(r["retired"] for r in details) - details[0]["send"]
            ),
        )
        (run / (label + ".json")).write_text(json.dumps(summary, indent=2))
        print(
            "HTTP PASS", label, elapsed, "max ITL", max(result["itls"][0]), flush=True
        )
