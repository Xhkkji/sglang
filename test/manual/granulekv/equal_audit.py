"""Compare real HTTP read schedules by request, period and rank, independently of latency."""

from collections import Counter
import argparse
import json
from pathlib import Path

from residual_pairs import transitions
from residual_numeric import question


def ledger(obs, io):
    records = obs["periods"]
    schedule, counts, pages, batches = {}, Counter(), 0, 0
    total = 0
    for rid, row in records.items():
        key = question(rid)
        if key in schedule or not 0 <= row["end"] <= row["start"] <= row["target"]:
            raise ValueError("unpaired document credit")
        counts.update(row["counts"])
        full = row["cpu_batches"]
        total += sum(full)
        cycles = []
        for period in row["periods"]:
            stripe = period["batches"]
            if any(not 1 <= n <= 128 for n in stripe):
                raise ValueError("invalid submission cap")
            pages += sum(stripe)
            batches += len(stripe)
            cycles.append((period["step"], period["ceiling"], stripe))
        if sum(full) < sum(sum(c[2]) for c in cycles):
            raise ValueError("background traffic exceeds actual request reads")
        schedule[key] = (row["prior"], full, cycles)
    if (
        pages != obs["stats"].get("background_pages", 0)
        or batches != obs["stats"].get("background_batches", 0)
        or total * 32768 != io["cpu_read_bytes"]
        or set(schedule) != set(obs["demand_map"])
    ):
        raise ValueError("request and rank accounting disagree")
    if not (
        counts["timely_used_groups"]
        <= counts["timely_groups"]
        <= counts["submitted_groups"]
        <= counts["proposed_groups"]
    ):
        raise ValueError("invalid group lifecycle")
    return schedule, counts


def audit(root):
    def load(name):
        return json.loads((root / name).read_text())

    receipt = load("result.json")
    if receipt["status"] != "PASS" or not all(
        receipt.get(k)
        for k in ("dma_closed", "mps_stopped", "protected_prefix_untouched")
    ):
        raise ValueError("open run")

    def workload(sample):
        return sample["target_rps"], [
            (question(q["rid"]), q["planned_s"], q["document"])
            for q in sample["requests_detail"]
        ]

    result = {}
    for tag in load("cases.json"):
        label, arm = tag.split("-")
        if arm not in ("F1", "F2"):
            continue
        base = load(label + "-F0.json")
        trial = load(tag + ".json")
        if workload(base) != workload(trial):
            raise ValueError("unpaired workload")
        ranks = []
        for i in range(2):
            b = base["observations"][i]
            t = trial["observations"][i]
            ref, _ = ledger(b, base["ranks"][i]["io"])
            new, c = ledger(t, trial["ranks"][i]["io"])
            if ref.keys() != new.keys():
                raise ValueError("unpaired requests")
            same = [k for k in ref if ref[k] == new[k]]
            trans = transitions(b["demand_map"], t["demand_map"])
            ranks.append(
                dict(
                    matched_schedule=len(same),
                    requests=len(ref),
                    same_plan=b["plans"] == t["plans"],
                    cpu_page_delta=t["stats"]["spec_host_pages"]
                    - b["stats"]["spec_host_pages"],
                    batch_delta=t["stats"]["background_batches"]
                    - b["stats"]["background_batches"],
                    groups=c,
                    events=trans,
                )
            )
        result[tag] = dict(
            ranks=ranks,
            exact_schedule=all(
                r["matched_schedule"] == r["requests"] and r["same_plan"] for r in ranks
            ),
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    print(json.dumps(audit(p.parse_args().run), indent=2))
