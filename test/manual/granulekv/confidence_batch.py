"""TP1 paired multi-query runs, isolated from the original B1 study."""

from collections import Counter
import json
import time

from confidence_experiment import delta, save
from confidence_observer import Trace
from mix_performance import measure
from mix_workloads import digest

RATIOS = {"solid": 0, "confidence25": 0.25, "confidence50": 0.5, "dense": 1}
QUESTIONS = (
    "Describe the main characters and their motivations.",
    "Summarize the major conflicts and their consequences.",
    "Describe the setting and its significance.",
    "Explain how the story develops over time.",
)


def parse_trial(label, output):
    size, name = label.split("-")
    if size not in {"1024", "2048", "4096"} or name not in RATIOS:
        raise ValueError("unknown placement or budget")
    return dict(
        label=label, mode=name, ratio=RATIOS[name], pages=int(size), output=output
    )


def capacity(args):
    (n,) = args.tokens
    (b,) = args.batches
    docs = b if args.batch_layout.endswith("distinct") else 1
    required = (docs * (n // 16) + b * ((args.output + 31) // 16 + 1)) * 917504
    if required > 14 << 30:
        raise ValueError("prefixes and private tails exceed TP1 scratch")
    host_pages = 32776 if n > 1024 else 8200
    native = max(
        n + args.output + 32, (4096 + 16) * 16 if b == 4 or n > 1024 else 40048
    )
    return dict(
        host_pages=host_pages,
        host_gb=(16 * host_pages - 8) * 57344 / 1e9,
        native_tokens=native,
        ssd_bytes=required,
        documents=docs,
    )


def preflight_batch(args, parser, smoke):
    try:
        (b,) = args.batches
        (n,) = args.tokens
        if not args.trials or (args.batch_layout.startswith("serial") and b != 2):
            raise ValueError("require trials and B2 for serial pairs")
        cases = [parse_trial(label, args.output) for label in args.trials]
        dense = [c["mode"] == "dense" for c in cases]
        if any(dense) and (not all(dense) or args.output != 4 or smoke):
            raise ValueError("bounded Dense runs separately with four output tokens")
        if not smoke and (
            args.validate
            or n not in (61440, 122880, 131072)
            or (not any(dense) and args.output not in (64, 128, 512))
        ):
            raise ValueError("unsupported batch dimensions")
        cap = capacity(args)
        for case in cases:
            if not 965 * b <= case["pages"] <= cap["native_tokens"] // 16:
                raise ValueError("batch cannot fit GPU budget")
    except ValueError as error:
        parser.error(str(error))


def inputs(root, args):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(root / "models/Qwen2.5-7B-Instruct"), local_files_only=True
    )

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False)

    rows = [
        json.loads(line)["input"]
        for line in (root / "datasets/strata_sources/narrative_qa.jsonl")
        .read_text()
        .splitlines()
    ]
    (n,) = args.tokens
    order = [13] + sorted(
        (i for i in range(len(rows)) if i != 13), key=lambda i: (-len(rows[i]), i)
    )
    if args.batch_layout == "alternate":
        order = order[1:]
    bodies, sources, seen = [], [], set()
    for _ in range(capacity(args)["documents"]):
        body, ids = [], []
        while len(body) < n:
            if not order:
                raise ValueError("insufficient independent documents")
            i = order.pop(0)
            if rows[i][:1000] in seen:
                continue
            seen.add(rows[i][:1000])
            if body:
                body.extend(encode("\n\n"))
            body.extend(encode(rows[i]))
            ids.append(i)
        bodies.append(body[:n])
        sources.append(ids)
    assert len({tuple(body[:16]) for body in bodies}) == len(bodies)
    prompts = []
    for i in range(args.batches[0]):
        body = bodies[i % len(bodies)]
        tail = encode("\nQuestion: " + QUESTIONS[i] + "\nAnswer:")
        if not 1 <= len(tail) <= 16:
            raise ValueError("question must fit final page")
        prompts.append(body[: -len(tail)] + tail)
    assert len({tuple(p[-16:]) for p in prompts}) == len(prompts)
    return bodies, prompts, sources


class BatchTrace:
    """Per-owner selections and unique CPU placements by immutable prefix."""

    def __init__(self, case, tokens, prefixes, config):
        from sglang.srt.mem_cache.storage.granulekv.sparse_confidence_policy import (
            PartialBacking,
        )
        from sglang.srt.mem_cache.storage.granulekv.sparse_mix_policy import (
            initial_prediction,
        )

        self.case, self.owners, self.backing, self.placed = case, {}, {}, {}
        common = Trace(case["output"])
        self.counts, self.batches = common.counts, common.batches
        self.phase = "extend"
        count = tokens // 16 - 1
        gpu = set(initial_prediction(count, config))
        other = tuple(i for i in range(count) if i not in gpu)
        for lease, ranking in prefixes.items():
            policy = (
                None
                if case["mode"] == "dense"
                else PartialBacking(case["ratio"], ranking)
            )
            self.backing[lease] = policy
            self.placed[lease] = {
                layer: set(other if policy is None else policy.cpu_pages(layer, other))
                for layer in range(28)
            }

    def bind(self, owner, lease):
        assert owner not in self.owners
        t = Trace(self.case["output"])
        t.unused = {lid: pages.copy() for lid, pages in self.placed[lease].items()}
        t.total = sum(map(len, t.unused.values()))
        self.owners[owner] = lease, t
        return self.backing[lease]

    def observe(self, owner, step, layer, selection):
        _, t = self.owners[owner]
        t.selected(step, layer, selection, count_use=step <= self.case["output"])
        self.phase = t.phase
        c = self.counts[self.phase]
        c["layers"] += 1
        c["history_pages"] += len(selection.history)

    def summary(self):
        t = Trace(self.case["output"])
        t.batches, t.counts = self.batches, self.counts
        uses = Counter()
        leases = set()
        for lease, owner in self.owners.values():
            leases.add(lease)
            for lid, placed in self.placed[lease].items():
                uses.update((lease, lid, p) for p in placed - owner.unused[lid])
        report = t.summary()
        report.pop("selection_sha256")
        report.pop("cpu_complement_pages")
        report.pop("cpu_complement_used")
        return dict(
            report,
            owners=[
                dict(lease=lease, selection_sha256=o.digest.hexdigest())
                for lease, o in self.owners.values()
            ],
            documents=len(leases),
            unique_prefetched=sum(
                sum(map(len, self.placed[k].values())) for k in leases
            ),
            selected_excludes_lookahead=True,
            unique_selected=len(uses),
            shared_selected=sum(v > 1 for v in uses.values()),
            logical_selected=sum(uses.values()),
        )


def validate(s, cap, tokens):
    b, case = s["batch"], s["case"]
    before, after = s["initial"], s["report"]
    st, io = Counter(s["stats_delta"]), Counter(s["io_delta"])
    assert (
        before["host_free"] == before["host_size"]
        and before["gpu_free"] == before["gpu_size"]
    )
    assert (
        before["catalog"]["retained_kv_payload_bytes"]
        == before["sparse_reserved_gpu_tokens"]
        == 0
    )
    assert after["host_size"] == cap["host_pages"] * 16 and after["overlap"]
    assert after["sparse_reserved_gpu_tokens"] == case["pages"] * 16
    assert (
        not after["layer_completion"]["pending"]
        and not after["layer_completion"]["failed"]
    )
    assert st["released"] == st["discarded_lookahead_request_steps"] == b
    assert st["restore_extend_tokens"] == 16 * b
    calls = 28 * (case["output"] + 1)
    assert (
        st["attention_batch_calls"] == calls
        and st["attention_batch_requests"] == calls * b
    )
    assert st["attention_multi_request_calls"] == (calls if b > 1 else 0)
    trace = s["trace"]
    docs = min(cap["documents"], b)
    assert len(trace["owners"]) == b and trace["documents"] == docs
    cpu = int((tokens // 16 - 1 - 36) * case["ratio"]) * 28 * docs
    assert (
        st["mixed_ssd_cpu_pages"]
        == st["prefetch_cpu_complement_pages"]
        == trace["unique_prefetched"]
        == cpu
    )
    assert st["mixed_mixed_submissions"] == (7 * docs if cpu else 0)
    if case["mode"] != "dense":
        assert (
            st["mixed_ssd_gpu_pages"]
            == 36 * 28 * docs + st["ssd_reads"] + st["prefetch_rolling_ssd_candidates"]
        )
        assert (
            sum(c["demand_pages"] for c in trace["stages"].values()) == st["ssd_reads"]
        )
        assert all(
            c["demand_pages"] == c["ssd_pages"] for c in trace["stages"].values()
        )
        assert {k: v["layers"] for k, v in trace["stages"].items()} == dict(
            extend=28 * b, decode=28 * b * (case["output"] - 1), discarded=28 * b
        )
    else:
        assert st["dense_history_chunk_calls"] > 0
    if tokens == 1024:
        assert st["oracle_attention_layers"] == calls * b and st["oracle_ssd_pages"] > 0
    else:
        assert not st["oracle_attention_layers"] and not st["oracle_ssd_pages"]
        assert (
            io["cpu_read_bytes"] == cpu * 32768
            and io["gpu_read_bytes"] == st["mixed_ssd_gpu_pages"] * 32768
        )
        assert (
            io["readv_commands"] * 32768 == io["cpu_read_bytes"] + io["gpu_read_bytes"]
        )
        assert (
            io["readv_segments"] == 2 * io["readv_commands"]
            and io["cpu_write_bytes"] > 0
        )
        assert io["history_h2d_bytes"] == st["mixed_completed_h2d_pages"] * 32768


def run_batch(engine, control, args, bodies, prompts, sources, populate_s):
    run, n = args.run, args.tokens[0]
    cap = capacity(args)
    for body in bodies[1:]:
        control("cold")
        control("populate")
        start = time.perf_counter()
        engine.generate(
            input_ids=body,
            sampling_params=dict(temperature=0, max_new_tokens=1, ignore_eos=True),
        )
        assert control("status")["sparse_reserved_gpu_tokens"] == 0
        populate_s += time.perf_counter() - start
    control("cold")
    verified = control("verify")
    assert verified["verified_pages"] == len(bodies) * n // 16

    builds = json.loads((run / "build.json").read_text())
    assert len(builds) == len(bodies)
    data = dict(
        build=builds,
        sources=sources,
        layout=args.batch_layout,
        body_sha256=list(map(digest, bodies)),
        input_sha256=list(map(digest, prompts)),
        population_s=populate_s,
        verified=verified,
        samples=[],
        skipped=[],
        oracle=args.validate,
    )
    path = run / "progress.json"
    save(path, data)
    serial = args.batch_layout.startswith("serial")
    groups = [[p] for p in prompts] if serial else [prompts]
    if not args.validate:
        save(run / "current.json", parse_trial(args.trials[0], 2))
        control("cold")
        measure(engine, control, prompts[0], len(groups[0]), 2, prompts=groups[0])
    references = {}
    for label in args.trials:
        case = parse_trial(label, args.output)
        save(run / "current.json", case)
        for index, group in enumerate(groups):
            before = control("cold")
            start = time.monotonic_ns()
            s = measure(
                engine, control, group[0], len(group), args.output, prompts=group
            )
            end = time.monotonic_ns()
            trace = json.loads((run / "trace.json").read_text())
            after = s["report"]
            outputs = [digest(item["output_ids"]) for item in s["outputs"]]
            s.update(
                started_ns=start,
                finished_ns=end,
                initial=before,
                trace=trace,
                case=case,
                stats_delta=delta(after["stats"], before["stats"]),
                io_delta=delta(after["io"], before["io"]),
                output_sha256=outputs,
                validated=False,
                group=index,
            )
            data["samples"].append(s)
            save(path, data)
            validate(s, cap, n)
            identity = (outputs, trace["owners"])
            assert references.setdefault(index, identity) == identity, (
                "output or actual selection differs"
            )
            s["validated"] = True
            save(path, data)
            print(
                "validated", label, index, s["service_with_drain_seconds"], flush=True
            )

    if args.validate and len(prompts) == 4 and args.batch_layout == "shared":
        check_lifecycle(engine, control, prompts, run)


def check_lifecycle(engine, control, prompts, run):
    # Equal prompt lengths, distinct private tails. Compare surviving owners
    # against the same batched execution before injecting an abort.
    save(run / "current.json", parse_trial("4096-confidence50", 8))

    def generate(cancel):
        before = control("cold")
        final = {}
        aborted = False
        rids = [f"check-{int(cancel)}-{i}" for i in range(4)]
        for item in engine.generate(
            input_ids=prompts,
            rid=rids,
            stream=True,
            sampling_params=[
                dict(temperature=0, max_new_tokens=n, ignore_eos=True)
                for n in (8, 5, 6, 7)
            ],
        ):
            i = item["index"]
            if cancel and i == 0 and len(item["output_ids"]) >= 2 and not aborted:
                engine.tokenizer_manager.abort_request(rids[0])
                aborted = True
            if item["meta_info"].get("finish_reason") is not None:
                final[i] = item
        after = control("status")
        stats = delta(after["stats"], before["stats"])
        assert (
            len(final) == 4
            and stats["released"] == 4
            and stats["attention_batch_size_4"] > 0
        )
        assert (
            not after["layer_completion"]["pending"]
            and not after["layer_completion"]["failed"]
        )
        if cancel:
            assert aborted and final[0]["meta_info"]["finish_reason"]["type"] == "abort"
        else:
            assert len(final[0]["output_ids"]) == 8
        assert [len(final[i]["output_ids"]) for i in (1, 2, 3)] == [5, 6, 7]
        return [digest(final[i]["output_ids"]) for i in (1, 2, 3)]

    reference = generate(False)
    assert reference == generate(True)
    assert reference == generate(False)
    control("cold")
    save(run / "lifecycle.json", dict(survivors=reference, abort=True, restored=True))
