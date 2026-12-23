"""Dedicated paired 128K TP2 experimental matrix, one immutable scratch prefix."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = {
    "ssd": ("history", 0.0),
    "random25": ("random", 0.25),
    "history25": ("history", 0.25),
    "history50": ("history", 0.5),
    "full": ("history", 1.0),
    "semantic25": ("semantic", 0.25),
    "assoc25": ("assoc", 0.25),
    "cost25": ("cost", 0.25),
}


def verify_index(index, ids, model):
    from loogle_data import token_digest
    from semantic_index import digest, load

    info = load(index / "index.json")
    assert info["input_sha256"] == token_digest(ids)
    assert (
        info["model"],
        info["pages"],
        info["layers"],
        info["tp"],
        info["page_size"],
    ) == (model, 8191, 48, 2, 16)
    assert digest(Path(model) / "config.json") == info["config"]
    assert digest(Path(model) / "tokenizer.json") == info["tokenizer"]
    assert all(digest(index / name) == h for name, h in info["checksums"].items())
    return info


def benchmark(engine, control, ids, output, run, results, native):
    from mix_performance import measure
    from multigpu_performance import check_rank
    from semantic_index import load, write

    assert len(ids) == 131072 and output == 512 and results["overlap"]
    index = Path(os.environ["GKV_SEMANTIC_INDEX"])
    info = verify_index(index, ids, results["model"])
    assert all(
        c["kv_bytes_per_token_per_rank"] == 98304 for c in load(run / "preflight.json")
    )
    results.update(
        seed=42,
        chunk=1024,
        cuda_graph=False,
        input_tokens=len(ids),
        timing="Engine submit to idle status RPC including tail writeback",
        input_sha256=info["input_sha256"],
        recipe=info["recipe"],
    )
    winner = os.environ["GKV_ARM"]
    first = ["ssd", "random25", "history25", "history50", "full", winner]
    ablation = "assoc25" if winner == "cost25" else "semantic25"
    stop = os.environ["GKV_STOP"]
    refs = {}
    signatures = {}
    root = run / "samples"
    root.mkdir()
    prior = os.environ.get("GKV_PREVIOUS")
    if prior:
        prev = Path(prior)
        assert load(prev / "result.json")["status"] == "PASS"
        assert load(prev / "model-result.json")["input_sha256"] == info["input_sha256"]

    def sample(name, batch, n, rep=0, mode="32", check=False):
        label = f"{name}-b{batch}-n{n}-r{rep}-{mode}"
        out = root / (label + ".json")
        rank, ratio = ARMS[name]
        write(
            run / "trial.json",
            {"rank": rank, "ratio": ratio, "name": name, "check": check, "n": n},
        )
        (run / "read-mode").write_text(mode + " timed")
        print("start", label, flush=True)
        before = control("cold")
        row = measure(engine, control, ids, batch, n)
        after = row.pop("report")
        paths = sorted(run.glob("*-status.json.rank-0.json.metrics"))
        path = paths[-1]
        obs = [
            load(Path(str(path).replace("rank-0", "rank-" + str(r)))) for r in range(2)
        ]
        write(
            run / "latest.json",
            {
                "row": row,
                "before": before,
                "after": after,
                "observations": obs,
                "label": label,
            },
        )
        assert obs[0]["plans"] == obs[1]["plans"] and len(obs[0]["plans"]) == batch
        if check:
            assert (
                obs[0]["selection"]
                == obs[1]["selection"]
                != hashlib.sha256().hexdigest()
            )
            assert (
                signatures.setdefault(batch, obs[0]["selection"]) == obs[0]["selection"]
            )
        row.update(
            name=name,
            rep=rep,
            n=n,
            mode=mode,
            observations=obs,
            rank_deltas=[
                check_rank(
                    a, b, batch, n, "cold", (48, 16, 98304), ssd_only=name == "ssd"
                )
                for a, b in zip(before["ranks"], after["ranks"], strict=True)
            ],
        )
        for d, m in zip(row["rank_deltas"], obs):
            io = d["io"]
            st = d["stats"]
            total = io["gpu_read_bytes"] + io["cpu_read_bytes"]
            assert total == 16384 * io["readv_segments"]
            assert total == 32768 * (
                m["stats"].get("prefetch_pages", 0)
                + sum(
                    m["stats"].get(p + "_pages", 0)
                    for p in ("extend", "decode", "discarded")
                )
            )
            assert st.get("ssd_reads", 0) == sum(
                m["stats"].get(p + "_pages", 0)
                for p in ("extend", "decode", "discarded")
            )
            assert io["cpu_read_bytes"] == int(8155 * ratio) * 48 * 32768
            if mode == "32":
                assert io["readv_commands"] * 32768 == total
            if name == "full":
                assert st.get("ssd_reads", 0) == 0
        for reply in row["outputs"]:
            tokens = reply["output_ids"]
            assert tokens[:1] == native["output_ids"]
            assert refs.setdefault((batch, n), tokens) == tokens
        row["ttft"] = max(row["ttft_seconds"])
        row["decode"] = max(row["output_finished_seconds"]) - row["ttft"]
        row["service"] = row["service_with_drain_seconds"]
        write(out, row)
        print(
            "completed",
            label,
            *(round(row[k], 3) for k in ("ttft", "decode", "service")),
            flush=True,
        )
        results["cases"].append({"key": label, "name": name, "service": row["service"]})
        return row["service"]

    write(
        run / "trial.json",
        {"rank": "history", "ratio": 1.0, "name": "full", "check": False},
    )
    (run / "read-mode").write_text("32 timed")
    control("cold")
    assert all(r["verified_pages"] == 8192 for r in control("verify")["ranks"])
    for name in ("full", winner, "ssd"):
        sample(name, 2, 2, check=True)
    if stop == "probe":
        return
    short = {}
    for batch in (1, 2):
        for name in first + ([ablation] if batch == 2 else []):
            if prior:
                saved = load(prev / "samples" / f"{name}-b{batch}-n64-r0-32.json")
                short[batch, name] = saved["service"]
            else:
                short[batch, name] = sample(name, batch, 64)
    if stop == "short":
        return
    baseline = min(first[:-1], key=lambda x: short[2, x])
    medium = list(dict.fromkeys([winner, "history25", "history50", baseline]))
    scores = {name: sample(name, 2, 256) for name in medium}
    best = min(medium[1:], key=scores.get)
    results["baseline"] = best
    for rep in range(3):
        for name in [best, winner] if rep % 2 == 0 else [winner, best]:
            sample(name, 2, 512, rep)
    for name in ("history25", winner):
        sample(name, 2, 64, mode="auto")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("index", type=Path)
    p.add_argument("run", type=Path)
    p.add_argument("--arm", choices=("assoc25", "cost25"), required=True)
    p.add_argument("--previous", type=Path)
    p.add_argument("--stop", choices=("probe", "short", "all"), default="all")
    a = p.parse_args()
    from semantic_index import load
    from sglang.srt.mem_cache.storage.granulekv.persistent_prefix import weight_identity

    inf = load(a.index / "index.json")
    assert weight_identity(inf["model"]) == inf["weights"]
    env = dict(
        os.environ,
        GKV_SEMANTIC="pressure",
        GKV_ARM=a.arm,
        GKV_STOP=a.stop,
        GKV_PREVIOUS=str(a.previous.resolve()) if a.previous else "",
        GKV_SEMANTIC_INDEX=str(a.index.resolve()),
        GRANULEKV_TP_PERFORMANCE="1",
        GRANULEKV_TP_GATE_OVERLAP="1",
        GRANULEKV_TP_GATE_OUTPUT="512",
        GRANULEKV_TP_GATE_TOKENS="131072",
        GRANULEKV_TP_IO_MODE="32",
    )
    subprocess.run(
        [
            sys.executable,
            str(HERE / "run_multigpu_model_gate.py"),
            "--run",
            str(a.run.resolve()),
        ],
        check=True,
        env=env,
    )


if __name__ == "__main__":
    main()
