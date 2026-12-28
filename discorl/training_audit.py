"""Verify cycle accounting, gradient connectivity and matched exposure across a study."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from . import checkpoint
from .panel import modes_for
from .report import csv_table


def read_cycles(path, mode, steps):
    rows, episodes = [], []
    ticks = decisions = 0
    seen = {"support": set(), "query": set()}
    for index in range(1, steps + 1):
        p = path / "cycles" / f"{index:07d}.json"
        if not p.exists():
            break
        row = json.loads(p.read_text())
        eps = row.pop("episodes")
        support = row.pop("support_metrics")
        if (row["step"] != index or len(support) != len(eps) - 1
                or [e["role"] for e in eps] != ["support"] * len(support) + ["query"]):
            raise ValueError(f"Unexpected support/query order: {p}")
        if mode == "meta":
            if not row["meta_connected"] or not np.isfinite(row["meta_grad"]):
                raise ValueError(f"No finite meta-gradient: {p}")
        elif "meta_update" in row:
            raise ValueError(f"Unexpected rule update: {p}")
        for event in eps:
            if (event["ticks"] != event["end_frame"] - event["start_frame"]
                    or event["town"] == "Town13" or event["outcome"] == "running"):
                raise ValueError(f"Invalid training episode: {p}")
            ticks += event["ticks"]
            decisions += event["decisions"]
            seen[event["role"]].add((event["town"], event["route"]))
            episodes.append(dict(step=index, **event))
        if ticks != row["ticks"] or decisions != row["decisions"] or seen["support"] & seen["query"]:
            raise ValueError(f"Accounting failure or split leakage: {p}")
        rows.append(row)
    return rows, episodes


def summarize(rows, events, mode):
    roles = Counter(e["role"] for e in events)
    facts = dict(steps=len(rows), ticks=rows[-1]["ticks"], decisions=rows[-1]["decisions"],
                 roles=dict(roles), unique_routes=len({(e["town"], e["route"]) for e in events}),
                 maps=dict(Counter(e["town"] for e in events)),
                 families=dict(Counter(e["family"] for e in events)),
                 traffic=dict(Counter(e["traffic"] for e in events)),
                 multi=sum(e["multi_interaction"] for e in events),
                 substitutions=sum(e["requested"] != e["actual"] for e in events),
                 shortfalls=sum(e["actors"] != e["actors_expected"] for e in events),
                 max_rho_error=max(r["rho_error"] for r in rows),
                 max_tube_rate=max(r["tube_rate"] for r in rows),
                 positive_updates=sum(r["planner_update"] > 0 for r in rows),
                 seconds=sum(r["seconds"] for r in rows))
    keys = ["planner_update", "mode_generator_grad", "xy_generator_grad", "planner_grad"]
    if mode == "meta":
        keys.extend(["meta_grad", "meta_update"])
        facts.update(min_connected=min(r["meta_connected"] for r in rows),
                     meta_tensors=rows[0]["meta_tensors"])
    for key in keys:
        v = [r[key] for r in rows]
        facts[key] = dict(low=min(v), mean=float(np.mean(v)), high=max(v))
    return facts


def audit(root, save=True):
    plan = json.loads((root / "plan.json").read_text())
    result = {"models": {}, "pairing": {}}
    all_rows, all_eps = [], []
    for seed in plan["seeds"]:
        ref = None
        for mode in modes_for(plan):
            label = f"s{seed}_{mode}"
            path = root / f"s{seed}" / mode
            rows, events = read_cycles(path, mode, plan["steps"])
            if not rows:
                continue
            all_rows.extend(dict(model=label, **r) for r in rows)
            for event in events:
                entry = dict(model=label, **event)
                entry.update(entry.pop("reward_terms"))
                all_eps.append(entry)
            result["models"][label] = summarize(rows, events, mode)
            if mode == "meta":
                ref = events
            elif ref:
                keys = ["town", "route", "seed", "traffic", "scenario", "weather",
                        "actors", "bg_vehicles", "bg_walkers", "spawn_sha256"]
                result["pairing"][label] = dict(
                    compared=min(len(ref), len(events)),
                    mismatches={k: sum(a[k] != b[k] for a, b in zip(ref, events)) for k in keys})
    if save:
        folder = root / "analysis"
        folder.mkdir(exist_ok=True)
        checkpoint.write_json(folder / "training.json", result)
        csv_table(folder / "cycles.csv", all_rows)
        csv_table(folder / "training_episodes.csv", all_eps)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    results = audit(args.root)
    for label, x in results["models"].items():
        print(label, x["steps"], "cycles", x["ticks"], "ticks", x["decisions"], "decisions",
              x["multi"], "multi", x["substitutions"], "substitutions", x["shortfalls"], "shortfalls")
    for label, x in results["pairing"].items():
        print(label, "vs meta", x)
