"""Closed-loop history, open-loop arrivals. No trace labels are loaded by the server."""

from equal_routes import RESIDUAL, EQUAL
import os
from collections import defaultdict
from pathlib import Path

import numpy as np
from loogle_data import MODEL, make_trace
from semantic_index import digest, load, write
from semantic_replay import bm, feedback, load_index, positions, seed_score
from sglang.srt.mem_cache.storage.granulekv.semantic_policy import (
    PagePlan,
    distinct,
    graph,
    order,
    percentile,
)


def prior_plan(hist, similarity, query, states, ratio, mode):
    if mode == "history":
        return PagePlan(ratio, order(hist))
    seed = seed_score(hist, similarity, query)
    idx = positions(hist.shape[1])
    if states:
        prior = np.concatenate(states)
        for layer in range(len(hist)):
            rows = prior[:, layer, idx]
            if mode == "frequency":
                seed[layer, idx] = rows.mean(0)
            else:
                edges, weights = graph(rows, 8)
                seed[layer, idx] = feedback(seed[layer, idx], rows, edges, weights, 8)
    elif mode == "frequency":
        seed = hist
    return PagePlan(ratio, order(seed))


class Online:
    def __init__(self, index, root):
        from sglang.srt.mem_cache.storage.granulekv.multigpu.corpus import BANK

        self.index = index
        self.root = root
        data = Path(os.environ["GKV_LOOGLE_DATA"])
        self.docs = load(data / "prefixes.json")
        self.questions = {x["id"]: x for x in load(data / "bundle.json")["requests"]}
        self.loaded = {}
        self.active = {}
        self.bank = digest(BANK / "index.json")
        self.generation = load(BANK / "index.json")["generation"]

    def reset(self, trial):
        if self.active:
            raise RuntimeError("live observations at idle boundary")
        if not trial.get("retain_history"):
            self.history = defaultdict(list)
        elif (
            self.trial["group"] != trial["group"] or self.trial["name"] != trial["name"]
        ):
            raise RuntimeError("unrelated training cohort")
        self.decisions = {}
        self.trial = trial
        for i, doc in enumerate(self.docs):
            if trial.get("group") not in (doc["group"],"all") or i in self.loaded:
                continue
            folder = self.index / str(i)
            info = load_index(folder)
            if (
                info["model"],
                info["bank"],
                info["generation"],
                info["tp"],
                info["prefix"],
                info["document"],
                info["pages"],
            ) != (
                MODEL,
                self.bank,
                self.generation,
                2,
                doc["sha256"],
                doc["document"],
                len(doc["ids"]) // 16,
            ):
                raise ValueError("sidecar identity mismatch")
            h = np.load(folder / "history.npy")
            s = np.load(folder / "clusters-32.npz")["similarity"]
            if h.shape != s.shape or h.shape != (48, info["pages"]):
                raise ValueError("sidecar geometry")
            self.loaded[i] = (
                np.stack([percentile(x) for x in h]),
                np.stack([percentile(x) for x in s]),
                load(folder / "pieces.json"),
            )

    def shared(self, context, rid, record, history_tokens):
        # Rank 0 owns only the logical predictor. Native ledgers/IO stay per-rank.
        if self.trial["name"] == "full":
            return None
        message = None
        identity = (rid, record.lease, history_tokens, self.trial["name"])
        if context.rank == 0:
            try:
                plan = self.plan(rid, record, history_tokens)
                message = (
                    identity,
                    self.decisions[rid],
                    (plan.rankings.astype("<u2"), getattr(plan, "quotas", None),
                     getattr(plan, "groups", None)),
                    None,
                )
            except Exception as exc:  # noqa: BLE001 - send failure to peer before raising
                message = (identity, None, None, repr(exc))
        key, count, pages, error = context.group.broadcast_object(message, src=0)
        if error or key != identity:
            raise RuntimeError(f"invalid TP2 semantic proposal: {error or key}")
        self.decisions[rid] = count
        ranks, quotas, groups = pages
        if groups is not None:
            from sglang.srt.mem_cache.storage.granulekv.semantic_residual import ResidualPlan

            return ResidualPlan(self.trial["ratio"], ranks, quotas, groups)
        if quotas is not None:
            from sglang.srt.mem_cache.storage.granulekv.semantic_budget import (
                BudgetPlan,
            )

            return BudgetPlan(self.trial["ratio"], ranks, quotas)
        return PagePlan(self.trial["ratio"], ranks)

    def plan(self, rid, record, history_tokens):
        t = self.trial
        if t["name"] == "full":
            return None
        doc = int(record.lease.rsplit(":", 1)[-1])
        if record.lease != f"corpus:{self.generation}:{doc}":
            raise ValueError("stale generation")
        key = rid.removeprefix(t["label"] + "-")
        q = self.questions[key]
        if q["document"] != self.docs[doc]["document"] or history_tokens != len(
            self.docs[doc]["ids"]
        ):
            raise ValueError("unknown request identity")
        h, s, pieces = self.loaded[doc]
        n = h.shape[1]
        states = self.history[doc]
        self.decisions[rid] = len(states)
        if t["rank"] != "history":
            self.active[rid] = (doc, np.zeros((32, 48, n), bool))
        query = bm(pieces, q["question"], n) if t["rank"] in ("assoc", "demand") else 0
        if t["rank"] == "demand":
            from sglang.srt.mem_cache.storage.granulekv.semantic_reuse import placement

            return placement(
                h,
                seed_score(h, s, query),
                states,
                t["ratio"],
                self.settings["policy"],
                self.settings["cost"],
                common_seed=t.get("route") in EQUAL,
                residual=t.get("route") in RESIDUAL,
            )
        return prior_plan(h, s, query, states, t["ratio"], t["rank"])

    def observed(self, request, layer, selection):
        item = self.active.get(request.owner.request)
        if item is None or request.step > 32:
            return
        _, a = item
        row = a[request.step - 1, layer]
        idx = np.asarray(selection.history, dtype=np.intp)
        row[idx[idx < len(row)]] = True

    def complete(self, req):
        item = self.active.pop(req.rid, None)
        if (
            item is None
            or len(req.output_ids) != 32
            or req.finished_reason is None
            or req.finished_reason.to_json()["type"] != "length"
        ):
            return
        doc, a = item
        a[:, :, :2] = False
        a[0, :, -2:] = False
        self.history[doc].append(distinct(a))


def frozen(data, run):
    from semantic_trace import cohort

    out = run / "traffic"
    out.mkdir()
    src = data / "bundle.json"
    (out / "bundle.json").write_bytes(src.read_bytes())
    questions = cohort(load(src))
    for group in "ABC":
        selected = []
        for doc in range(12):
            subset = [r for r in questions if r["group"] == group and r["doc"] == doc]
            if subset:
                selected.extend(
                    [
                        subset[0],
                        next(
                            (
                                r
                                for r in subset[1:]
                                if r["id"].split(":")[0]
                                != subset[0]["id"].split(":")[0]
                            ),
                            subset[1],
                        ),
                    ]
                )
        assert len(selected) == 8
        trace = make_trace(selected, 42, 1.0)
        trace.update(bundle="bundle.json", bundle_sha256=digest(src))
        write(out / f"{group}-8.json", trace)
    return out


def serve(engine, control, run, data):
    from loogle_http import diagnostics, ensure, events, http, measure
    from semantic_pressure import ARMS
    from sglang.benchmark.datasets.frozen_prefix import FrozenPrefixDataset
    from transformers import AutoTokenizer

    traffic = frozen(data, run)
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    if os.getenv("GKV_LIMIT_FIXED"):
        from bounded_http import fixed
        return fixed(engine,control,run,traffic,tok)
    if os.getenv("GKV_SERIAL_CHECK"):
        return serial(
            engine, control, run, traffic, tok, os.environ["GKV_SERIAL_CHECK"]
        )
    rows = FrozenPrefixDataset(str(traffic / "A-8.json"), 8).load(tok)
    cases = []

    def trial(
        arm, group, rate, label, *, n=8, training=False, retain=False, cached=False, trajectory=None
    ):
        route=arm
        if arm in RESIDUAL:
            arm = "D4"
        if arm in ("J","R"):
            arm=os.environ["GKV_LIMIT_DYNAMIC"]
        rank, ratio = ARMS[arm]
        write(
            run / "trial.json",
            {
                "rank": rank,
                "ratio": ratio,
                "name": arm,
                "route":route,
                "group": group,
                "label": label,
                "check": bool(os.getenv("GKV_LIMIT_DIAG")),
                "retain_history": retain,
            },
        )
        item = measure(
            url,
            run,
            traffic,
            control,
            tok,
            group,
            n,
            rate,
            label,
            partial=arm != "full",
            retained=cached,
            trace_name="train" if training else trajectory,
            direct=route in ("LRU","ssd"),
        )
        suffix="after"
        if trajectory:
            suffix="audit"
            control("bounded-audit",label+"-audit")
        obs = [
            load(run / f"{label}-{suffix}.json.rank-{r}.json.metrics") for r in range(2)
        ]
        assert obs[0]["plans"] == obs[1]["plans"] and len(obs[0]["plans"]) == n
        assert obs[0]["decisions"] == obs[1]["decisions"]
        logs = [{ev["rid"]: ev for ev in events(run, r)} for r in range(2)]
        for q in item["requests_detail"]:
            rid = q["rid"]
            ids = logs[0][rid]["ids"]
            ensure(
                ids == logs[1][rid]["ids"] and len(ids) == 32, "different rank outputs"
            )
        if trajectory:
            from bounded_trial import check_metrics
            for m,rank in zip(obs,item["ranks"],strict=True):
                check_metrics(m,rank["io"])
        item.update(observations=obs, arm=route)
        write(run / f"{label}.json", item)
        if not training:
            cases.append(label)
        write(run / "cases.json", cases)
        return item["throughput"]

    with http(engine) as url:
        if os.getenv("GKV_LIMIT_HTTP"):
            from bounded_http import matrix
            return matrix(trial,traffic)
        diagnostics(url, control, run, rows)
        rate = trial("full", "A", 0, "calibration")
        if os.environ.get("GKV_DEMAND_POLICY"):
            from semantic_warmup_http import matrix

            matrix(trial, traffic, run, rate)
        else:
            arms = list(
                dict.fromkeys(
                    ["full", os.environ["GKV_SEMANTIC_HISTORY"], "history25", "assoc25"]
                )
            )
            write(run / "matrix.json", {"rate": rate, "arms": arms, "seed": 42})
            for factor in (50, 90):
                for j, group in enumerate("ABC"):
                    shift = (j + int(factor == 90)) % len(arms)
                    for arm in arms[shift:] + arms[:shift]:
                        trial(
                            arm, group, rate * factor / 100, f"t{factor}-{group}-{arm}"
                        )
    control("cold", "end-cold")
    for rank in control("verify", "end-verify")["ranks"]:
        assert rank["verified_pages"] == rank["catalog"]["pages"]


def serial(engine, control, run, traffic, tok, question):
    """Same document pair, same arrival order, no concurrent batch changes."""
    from loogle_data import prompt_ids, token_digest

    bundle = load(traffic / "bundle.json")
    by_id = {q["id"]: q for q in bundle["requests"]}
    targets = [by_id[key] for key in question.split(",")]
    group = targets[0]["group"]
    sequence = load(traffic / f"{group}-8.json")["requests"]
    docs = {q["document"] for q in targets}
    pair = [by_id[q["id"]] for q in sequence if by_id[q["id"]]["document"] in docs]
    if len(pair) != 2 * len(docs) or not all(q in pair for q in targets):
        raise ValueError("serial diagnostics need frozen questions from one group")
    paired = os.getenv("GKV_FIXED_PAIR") == "1"
    if paired:
        if len(targets) != 2 or not os.getenv("GKV_DEMAND_POLICY"):
            raise ValueError("two frozen diagnostic questions required")
        pair = targets
    records = {}
    from semantic_pressure import ARMS

    diagnostic = bool(os.getenv("GKV_DEMAND_POLICY"))
    names = (
        ("full", "D2", os.environ["GKV_DYNAMIC"]) if diagnostic else ("full", "assoc25")
    )
    for arm in names:
        rank, ratio = ARMS[arm]
        write(
            run / "trial.json",
            {
                "name": arm,
                "rank": rank,
                "ratio": ratio,
                "group": group,
                "label": arm,
                "check": True,
            },
        )
        control("corpus-group-" + group, arm + "-start")
        replies = []
        if paired:
            inputs = [prompt_ids(tok, bundle["documents"][q["document"]], q["question"]) for q in pair]
            assert all(token_digest(i) == q["token_sha256"] for i,q in zip(inputs,pair))
            batch = engine.generate(
                input_ids=inputs, rid=[arm+"-"+q["id"] for q in pair],
                sampling_params=dict(max_new_tokens=32, temperature=0, ignore_eos=True))
        for j, q in enumerate(pair):
            ids = prompt_ids(tok, bundle["documents"][q["document"]], q["question"])
            assert token_digest(ids) == q["token_sha256"]
            rid = arm + "-" + q["id"]
            reply = batch[j] if paired else engine.generate(
                input_ids=ids,
                rid=rid,
                sampling_params={
                    "max_new_tokens": 32,
                    "temperature": 0,
                    "ignore_eos": True,
                },
            )
            label = arm + f"-serial-{j}"
            result = control("status", label)
            obs = [load(run / f"{label}.json.rank-{r}.json.metrics") for r in range(2)]
            assert all(
                not r["layer_completion"]["pending"]
                and not r["layer_completion"]["failed"]
                for r in result["ranks"]
            )
            assert (
                obs[0]["plans"] == obs[1]["plans"]
                and obs[0]["selection"] == obs[1]["selection"]
            )
            if arm != "full":
                prior = 0 if paired else sum(prev["document"] == q["document"] for prev in pair[:j])
                assert obs[0]["decisions"][rid] == obs[1]["decisions"][rid] == prior
            assert len(reply["output_ids"]) == 32
            replies.append(
                {
                    "question": q["id"],
                    "ids": reply["output_ids"],
                    "selection": obs[0]["selection"],
                }
            )
        records[arm] = replies
        write(run / "serial.json", records)
    if diagnostic:
        from semantic_demand_capture import verify
        from semantic_demand_numeric import compare

        write(run / "source-summary.json", verify(run, names, len(pair)))

        differences = compare(run, names[1:], len(pair))
        write(run / "numeric.json", differences)
        if any(r["first_difference"] is not None for r in differences.values()):
            raise ValueError("fixed-shape KV/logit divergence")
    assert all(records["full"] == records[name] for name in names[1:]), (
        "fixed-shape selection or token divergence"
    )
    control("cold", "end-cold")
