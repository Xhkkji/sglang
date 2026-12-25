"""Continuous multi-document trajectories. Only completed history enters the predictor."""

from equal_routes import RESIDUAL
import json
import os
from pathlib import Path

from loogle_data import make_trace
from semantic_index import digest, load, write
from semantic_trace import cohort


def trace(rows, kind):
    by_doc = [[x for x in rows if x["doc"] == i] for i in range(12)]
    if any(len(x) != 8 for x in by_doc):
        raise ValueError("incomplete cohort")
    if kind == "hot":
        seq = [x for d in by_doc[:2] for x in d] + [x[0] for x in by_doc[2:10]]
    elif kind == "return":
        seq = [d[i] for i in range(2) for d in by_doc]
    elif kind == "mixed":
        seq = [x for d in by_doc for x in d[:2]]
    elif kind in ("short8", "wide16"):
        from loogle_data import documents

        lengths = documents()
        ordered = sorted(by_doc, key=lambda d: -lengths[d[0]["document"]])
        unique = ordered[:4] if kind == "short8" else ordered
        seq = [d[0] for d in unique] + [d[1] for d in ordered[:4]]
    elif kind == "all":
        seq = rows
    else:
        raise ValueError(kind)
    result = make_trace(seq, 42, 1.0)
    if kind in ("return", "short8", "wide16"):
        for row, prompt in zip(result["requests"], seq, strict=True):
            row["id"] = prompt["id"]
    return result, len({x["doc"] for x in seq})


def matrix(trial, traffic):
    routes, traces = json.loads(os.environ["GKV_LIMIT_HTTP"])
    bundle = traffic / "bundle.json"
    rows = cohort(load(bundle))
    for kind in traces:
        schedule, count = trace(rows, kind)
        if os.getenv("GKV_LIMIT_DIAG"):
            schedule["requests"] = schedule["requests"][
                : int(os.environ["GKV_LIMIT_DIAG"])
            ]
            docs = {r["id"]: r["doc"] for r in rows}
            count = len({docs[r["id"]] for r in schedule["requests"]})
        n = len(schedule["requests"])
        schedule.update(
            bundle="bundle.json", bundle_sha256=digest(bundle), documents=count
        )
        write(traffic / f"all-{kind}.json", schedule)
        for arm in routes:
            label = f"{kind}-{arm}"
            rate = float(os.getenv("GKV_LIMIT_RATE", "0.08042"))
            if os.getenv("GKV_LIMIT_MATCH"):
                from residual_numeric import schedule_of

                schedule_of(
                    Path(os.environ["GKV_LIMIT_MATCH"]),
                    {r["id"] for r in schedule["requests"]},
                )
                rate = 0
            print("start", label, flush=True)
            t = trial(arm, "all", rate, label, n=n, trajectory=kind)
            print("complete", label, t, flush=True)


def fixed(engine, control, run, traffic, tok):
    """Recheck dynamic differences with simultaneous submissions and identical geometry."""
    from bounded_trial import check_metrics
    from loogle_data import prompt_ids, token_digest
    from loogle_http import delta
    from semantic_pressure import ARMS

    bundle = load(traffic / "bundle.json")
    by_id = {q["id"]: q for q in bundle["requests"]}
    rows = load(Path(os.environ["GKV_LIMIT_FIXED"]))
    report = []
    for i, row in enumerate(rows):
        if not 1 <= len(row["questions"]) <= 2 or len(set(row["questions"])) != len(
            row["questions"]
        ):
            raise ValueError("invalid fixed pair")
        pair = [by_id[q] for q in row["questions"]]
        ids = [
            prompt_ids(tok, bundle["documents"][q["document"]], q["question"])
            for q in pair
        ]
        assert all(
            token_digest(x) == q["token_sha256"] for x, q in zip(ids, pair, strict=True)
        )
        reference = None
        for route in dict.fromkeys(["ssd", *row["routes"]]):
            arm = os.environ["GKV_LIMIT_DYNAMIC"] if route in ("J", "R") else route
            if route in RESIDUAL:
                arm = "D4"
            if arm not in ("ssd", "LRU", "D1", "D2", "D3", "D4"):
                raise ValueError("invalid fixed route")
            rank, ratio = ARMS[arm]
            label = f"fixed-{i}-{route}"
            write(
                run / "trial.json",
                {
                    "rank": rank,
                    "ratio": ratio,
                    "name": arm,
                    "route": route,
                    "group": "all",
                    "label": label,
                    "check": True,
                },
            )
            before = control("corpus-group-all", label + "-before")
            batch = engine.generate(
                input_ids=ids,
                rid=[label + "-" + q["id"] for q in pair],
                sampling_params={
                    "temperature": 0,
                    "max_new_tokens": 32,
                    "ignore_eos": True,
                },
            )
            if isinstance(batch, dict):
                batch = [batch]
            after = control("bounded-audit", label + "-after")
            obs = [
                load(run / f"{label}-after.json.rank-{r}.json.metrics")
                for r in range(2)
            ]
            assert obs[0]["plans"] == obs[1]["plans"] and len(obs[0]["plans"]) == len(
                ids
            )
            for m, old, new in zip(obs, before["ranks"], after["ranks"], strict=True):
                check_metrics(m, delta(old["io"], new["io"]))
                stats = delta(old["stats"], new["stats"])
                assert stats["restores"] == stats["released"] == len(pair)
                assert (
                    stats[f"attention_batch_size_{len(pair)}"]
                    == stats["attention_batch_calls"]
                )
            assert obs[0]["selection"] == obs[1]["selection"]
            outputs = [r["output_ids"] for r in batch]
            assert len(outputs) == len(pair) and all(len(x) == 32 for x in outputs)
            entry = {"mask": obs[0]["selection"], "outputs": outputs}
            if reference is None:
                reference = entry
            report.append(
                dict(
                    label=label,
                    questions=row["questions"],
                    match=reference == entry,
                    **entry,
                )
            )
            write(run / "fixed.json", report)
            if reference != entry:
                raise RuntimeError(f"fixed geometry differs at {label}")
            print("completed", label, flush=True)
