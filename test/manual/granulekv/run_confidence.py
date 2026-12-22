"""Run or resume exclusive A40 trials. Existing launcher's SSD and DMA gates stay authoritative."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import runpy
from pathlib import Path
import subprocess
import sys
import time

from confidence_experiment import save
from loogle_summary import daemon_batches

REPO = Path(__file__).resolve().parents[3]
DEPLOY = runpy.run_path(str(REPO / "scripts/cache_deployment.py"))


def matrix(primary=1024):
    a = ["full", "solid", "confidence25"]
    return [
        [f"{budget}-{m}" for m in modes]
        for budget, modes in (
            (primary, a),
            (2135, a[1:] + a[:1]),
            (4096, a[2:] + a[:2]),
            (primary, a[::-1]),
            (primary, ["confidence10", "confidence50"]),
        )
    ]


def read(path):
    return json.loads(path.read_text())


def available():
    def query(flag):
        return subprocess.check_output(
            ["nvidia-smi", "--format=csv,noheader,nounits", flag], text=True, timeout=15
        )

    cards = query("--query-gpu=name,uuid,memory.free,utilization.gpu")
    clients = query("--query-compute-apps=gpu_uuid,pid")
    for line in cards.splitlines():
        name, uuid, free, load = map(str.strip, line.split(","))
        if (
            name == "NVIDIA A40"
            and uuid not in clients
            and free.isdigit()
            and int(free) > 40000
            and load == "0"
        ):
            yield uuid


def checkout():
    heads = {}
    branches = []
    for repo in (REPO, REPO.parent / "GranuleKV"):

        def git(*args):
            return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

        branches.append(git("branch", "--show-current"))
        heads[repo.name] = git("rev-parse", "HEAD")
        if git("status", "--porcelain"):
            raise RuntimeError(
                f"commit validated sources before automatic runs in {repo}"
            )
    DEPLOY["check_pair"](*branches, confidence=True)
    return heads


def wait_device(preferred):
    while True:
        try:
            cards = list(available())
            if cards and Path("/sys/module/libnvm/refcnt").read_text().strip() == "0":
                return preferred if preferred in cards else cards[0]
        except (subprocess.SubprocessError, OSError) as error:
            print(error, flush=True)
        print(time.strftime("%F %T"), "waiting for an idle A40 and SSD49", flush=True)
        time.sleep(60)


def audit(directory):
    assert read(directory / "dma-closed.json")["dma_closed"] is True
    assert read(directory / "driver-before.json") == read(
        directory / "driver-after.json"
    )
    assert read(directory / "exit.json")["exit_code"] == 0
    report = read(directory / "result.json")
    assert report["status"] == "PASS" and report["real_ssd"]
    data = read(directory / "progress.json")
    assert not data["skipped"] and report["performance_eligible"] == (
        not data["oracle"]
    )
    spec = read(directory / "trials.json")
    repeats = 2 if (spec.get("layout") or "").startswith("serial") else 1
    assert [s["case"]["label"] for s in data["samples"]] == [
        name for name in spec["trials"] for _ in range(repeats)
    ]
    (log,) = directory.glob("granulekv-daemon-*/daemon.log")
    events = list(daemon_batches(log))
    for s in data["samples"]:
        assert s["validated"]
        io = s["io_delta"]
        local = [
            e
            for e in events
            if s["started_ns"] <= e["done_monotonic_ns"] <= s["finished_ns"]
        ]
        reads = [e for e in local if e["operation"] == "read"]
        assert (
            sum(e["transferred_bytes"] for e in reads)
            == io["gpu_read_bytes"] + io["cpu_read_bytes"]
        )
        assert (
            sum(e["transferred_bytes"] for e in local if e["operation"] == "write")
            == io["cpu_write_bytes"]
        )
        assert sum(e["physical_command_count"] for e in reads) == io["readv_commands"]
        assert sum(e["logical_fragment_count"] for e in reads) == io["readv_segments"]
    return data


def summarize(root, dirs):
    rows, identities = [], set()
    for name in dirs:
        directory = root / name
        data = audit(directory)
        if data["oracle"]:
            continue
        build = data["build"]
        for sample in data["samples"]:
            trace = sample["trace"]
            identities.add(
                (
                    data["input_sha256"],
                    sample["output_sha256"],
                    trace["selection_sha256"],
                    build["ranking_sha256"],
                    hashlib.sha256(
                        (directory / "source-snapshot/manifest.json").read_bytes()
                    ).hexdigest(),
                )
            )
            d = trace["stages"]["decode"]
            io = sample["io_delta"]
            rows.append(
                dict(
                    run=name,
                    gpu=read(directory / "deployment.json")["gpu"],
                    case=sample["case"]["label"],
                    prefill_and_control_s=build["native_prefill_and_control_s"],
                    rank_s=build["ranking_s"],
                    write_drain_publish_s=build["write_drain_publish_s"],
                    population_s=build["population_s"],
                    ttft_s=sample["ttft_seconds"][0],
                    decode_s=sample["decode_s"],
                    tpot_ms=sample["tpot_ms"],
                    drain_s=sample["after_last_output_seconds"],
                    service_s=sample["service_with_drain_seconds"],
                    with_population_s=sample["population_plus_service_s"],
                    cpu_read_bytes=io["cpu_read_bytes"],
                    gpu_read_bytes=io["gpu_read_bytes"],
                    history_h2d_bytes=io["history_h2d_bytes"],
                    cpu_complement_pages=trace["cpu_complement_pages"],
                    used_cpu_pages=trace["cpu_complement_used"],
                    extend_wait_s=trace["stages"]["extend"]["demand_wait_s"],
                    **{
                        k: d.get(k, 0)
                        for k in (
                            "demand_batches",
                            "demand_pages",
                            "demand_wait_s",
                            "small_wait_s",
                            "wait_p95_ms",
                            "evictions",
                            "gpu_hits",
                            "h2d_pages",
                        )
                    },
                )
            )
    if rows:
        if len(identities) != 1:
            raise RuntimeError(
                "input, output, ranking, actual selection or source mismatch between rounds"
            )
        with (root / "results.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
        save(root / "identity.json", list(identities)[0])
    return rows


def run(root, primary):
    state_file = root / "state.json"
    state = (
        read(state_file)
        if state_file.exists()
        else dict(commits=checkout(), primary=primary, passed=[], active=None, gpu=None)
    )
    if state["primary"] != primary:
        raise RuntimeError("use a fresh directory for a new matrix")
    if state["active"]:
        # Never retry after an interrupted launcher without proof of safe shutdown.
        audit(root / state["active"])
        state["passed"].append(state["active"])
        state["active"] = None
        save(state_file, state)
    groups = [["1024-full", "1024-solid", "1024-confidence25"]] + matrix(primary)
    for i in range(len(state["passed"]), len(groups)):
        trials = groups[i]
        name = f"group{i}"
        directory = root / name
        gpu = wait_device(state["gpu"])
        if checkout() != state["commits"]:
            raise RuntimeError("source revision changed; keep runs separate")
        state.update(active=name, gpu=gpu)
        save(state_file, state)
        args = [
            sys.executable,
            str(REPO / "scripts/bench_granulekv_mix.py"),
            "--stage",
            "confidence",
            "--gpu",
            gpu,
            "--run",
            str(directory),
            "--batches",
            "1",
            "--overlap",
            "--io-mode",
            "32",
            "--trials",
            *trials,
            *(
                ["--tokens", "1024", "--output", "4", "--validate"]
                if i == 0
                else ["--tokens", "131072", "--output", "512"]
            ),
        ]
        print(time.strftime("%F %T"), name, gpu, trials, flush=True)
        with (root / (name + ".log")).open("a") as log:
            code = subprocess.call(args, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
        if code and not directory.exists() and gpu not in list(available()):
            # Lost the GPU race before launcher setup. No MPS or device IO started.
            state.update(active=None, gpu=None)
            save(state_file, state)
            return run(root, primary)
        if code:
            raise RuntimeError(
                f"inspect {name}.log, console and DMA receipt before continuing"
            )
        assert checkout() == state["commits"]
        state["passed"].append(name)
        rows = summarize(root, state["passed"])
        state.update(active=None, completed=len(rows))
        save(state_file, state)
        print(time.strftime("%F %T"), "audited", name, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--primary", type=int, choices=(1024, 1152, 1280, 1536), default=1024
    )
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("safety assertions required")
    root = args.directory.resolve()
    root.mkdir(exist_ok=True, parents=True)
    with (root / "matrix.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(root, args.primary)
