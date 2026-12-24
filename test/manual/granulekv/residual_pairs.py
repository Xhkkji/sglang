"""Paired summaries for closed trials. Diagnostics and output changes stay separate."""

import argparse
import json
from pathlib import Path
from statistics import median
from bounded_summary import summarize
from semantic_index import load


def phase_totals(row, rank):
    demand = row["ranks"][rank]["demand"]
    return {
        key: sum(demand[p][key] for p in ("extend", "decode"))
        for key in ("pages", "batches", "wait_ns", "small_ns")
    }


def transitions(before, after):
    if not before or not after:
        return None
    if before.keys() != after.keys():
        raise ValueError("different question sets")
    saved = added = common = 0
    for key, hex_mask in before.items():
        if len(hex_mask) != len(after[key]):
            raise ValueError("different layer coverage")
        old, new = int(hex_mask, 16), int(after[key], 16)
        saved += (old & ~new).bit_count()
        added += (new & ~old).bit_count()
        common += (old & new).bit_count()
    return dict(
        eliminated=saved,
        introduced=added,
        remaining=common,
        eliminated_fraction=saved / (saved + common) if saved + common else None,
    )


def pair(base, trial, http):
    delta = []
    for rank in range(2):
        old, new = phase_totals(base, rank), phase_totals(trial, rank)
        change = {k: (new[k] / v - 1 if v else None) for k, v in old.items()}
        change["events"] = transitions(base["maps"][rank], trial["maps"][rank])
        delta.append(change)
    if http:
        t0, t1 = base["service"]["p50"], trial["service"]["p50"]
        ids = len(trial["differences"])
    else:
        t0, t1 = base["service"], trial["service"]
        ids = 0
    return dict(
        service_change=t1 / t0 - 1,
        demand_change=delta,
        differing_outputs=ids,
        eligible=not ids and t1 <= 1.05 * t0,
    )


def paired(roots):
    results = {}
    signatures = {}
    for root in roots:
        if any(root.glob("numeric-*.jsonl")):
            raise ValueError("diagnostic runs cannot enter timing results")
        reports = summarize([root])
        groups = {}
        for path, report in reports.items():
            sample = load(Path(path))
            report["maps"] = [obs.get("demand_map") for obs in sample["observations"]]
            http = "label" in sample
            key = (
                sample["label"].split("-")[0] + "/" + str(sample["target_rps"])
                if http
                else f"b{sample['batch']}/n{sample['n']}/{sample['mode']}"
            )
            arm = sample["arm" if http else "name"]
            if http:
                signature = [
                    (r["rid"].split("-", 2)[-1], r["planned_s"])
                    for r in sample["requests_detail"]
                ]
            else:
                signature = [r["output_ids"] for r in sample["outputs"]]
            if signatures.setdefault(key, signature) != signature:
                raise ValueError("unpaired cross-run workload or output")
            groups.setdefault((key, http), {})[arm] = report
        for (key, http), rows in groups.items():
            if "ssd" not in rows or "D4" not in rows:
                raise ValueError("missing paired ssd/D4 controls")
            for arm, row in rows.items():
                if arm in ("ssd", "D4"):
                    continue
                for baseline in ("ssd", "D4"):
                    delta = pair(rows[baseline], row, http)
                    if http and rows[baseline]["differences"]:
                        delta["eligible"] = False
                    label = f"{key}/{arm}-vs-{baseline}"
                    results.setdefault(label, []).append(dict(run=root.name, **delta))
    return {
        k: dict(
            pairs=v,
            eligible_pairs=sum(p["eligible"] for p in v),
            service_change_median=median(p["service_change"] for p in v),
        )
        for k, v in results.items()
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path, nargs="+")
    print(json.dumps(paired(p.parse_args().runs), indent=2))
