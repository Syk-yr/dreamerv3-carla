#!/usr/bin/env python3
"""Paired analysis of verified full suites. Never used for model selection."""
import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from disco_eval import MANIFEST, RELEASE_MODEL, suite_path
from disco_runner import _sha256_file, write_json
from disco_metrics import read_records, summarize


def success(record):
    return record["status"] in ("Completed", "Perfect") and not any(
        v for k, v in record["infractions"].items() if k != "min_speed_infractions")


def collision(record):
    return any(v for k, v in record["infractions"].items() if k.startswith("collisions_"))


def paired_rows(reference, tuned):
    baseline = {r["route_id"]: r for r in reference}
    current = {r["route_id"]: r for r in tuned}
    if baseline.keys() != current.keys() or len(baseline) != len(reference) or len(current) != len(tuned):
        raise ValueError("Different or duplicate routes")
    for k, a in baseline.items():
        b = current[k]
        if any(a.get(field) != b.get(field) for field in ("town_name", "scenario_name", "weather_id", "skill")):
            raise ValueError(f"Different scenario/map/weather for {k}")
        before, after = success(a), success(b)
        ds = [r["scores"]["score_composed"] for r in (a, b)]
        completed = [r["status"] in ("Completed", "Perfect") for r in (a, b)]
        yield dict(route=k, skill=a["skill"], family=a["family"], town=a["town_name"],
                   original_status=a["status"], tuned_status=b["status"],
                   original_ds=ds[0], tuned_ds=ds[1], delta=round(ds[1]-ds[0], 6),
                   original_success=before, tuned_success=after,
                   recovered=not before and after, regressed=before and not after,
                   finished_after_failure=not completed[0] and completed[1],
                   lost_completion=completed[0] and not completed[1],
                   original_collision=collision(a), tuned_collision=collision(b),
                   original_infractions=" ".join(k for k, v in a["infractions"].items() if v),
                   tuned_infractions=" ".join(k for k, v in b["infractions"].items() if v))


def distribution(rows):
    return dict(routes=len(rows), original=fmean(r["original_ds"] for r in rows),
                tuned=fmean(r["tuned_ds"] for r in rows), delta=fmean(r["delta"] for r in rows),
                improved=sum(r["delta"] > 0 for r in rows), worsened=sum(r["delta"] < 0 for r in rows),
                tied=sum(r["delta"] == 0 for r in rows),
                **{k: sum(r[k] for r in rows) for k in
                   ("original_success", "tuned_success", "recovered", "regressed",
                    "finished_after_failure", "lost_completion", "original_collision", "tuned_collision")})


def stratified_interval(rows):
    # Paired route bootstrap conditional on this run. It does not capture
    # run-to-run simulator variance or test a published aggregate score.
    rng = np.random.default_rng(42)
    samples = np.zeros(10000, dtype=float)
    for skill in sorted({r["skill"] for r in rows}):
        diff = [r["delta"] for r in rows if r["skill"] == skill]
        samples += rng.choice(diff, size=(len(samples), len(diff))).sum(1)
    return np.percentile(samples / len(rows), [2.5, 97.5]).tolist()


def compare(reference, candidate, xml, folder, suite):
    rows = list(paired_rows(reference, candidate))
    if len(rows) != (220 if suite == "test220" else 20):
        raise ValueError("A partial run has no suite-level comparison")
    summary = distribution(rows)
    summary.update(suite=suite, routes_sha256=_sha256_file(xml),
                   original_summary=summarize(reference), tuned_summary=summarize(candidate),
                   recovered_ids=[r["route"] for r in rows if r["recovered"]],
                   regressed_ids=[r["route"] for r in rows if r["regressed"]])
    for key in ("family", "skill"):
        summary["by_" + key] = {str(k): distribution([r for r in rows if r[key] == k])
                                for k in sorted({r[key] for r in rows})}
    if suite == "test220":
        delta = summary["tuned"] - 73.27
        summary.update(published_driving_score=73.27, delta_from_published=delta,
                       meets_published_score=delta >= 0., paired_ds_interval_95=stratified_interval(rows))
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "paired_routes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path, help="directory with verified reference suite")
    parser.add_argument("candidate", type=Path, help="directory with verified candidate suite")
    parser.add_argument("--suite", choices=["test220", "dev20"], default="test220")
    args = parser.parse_args()
    suite = args.suite
    xml = suite_path(suite, json.loads(MANIFEST.read_text()))
    data, hashes = [], []
    for folder in (args.reference, args.candidate):
        report = json.loads((folder / "summary.json").read_text())
        path = folder / (suite + ".json")
        if report["result_sha256"] != _sha256_file(path) or report["routes_sha256"] != _sha256_file(xml):
            raise ValueError(f"Results or XML changed for {folder}")
        hashes.append(report["checkpoint_sha256"])
        data.append(read_records(path, xml))
    if hashes[0] != RELEASE_MODEL or hashes[0] == hashes[1]:
        raise ValueError("Expected a reference epoch-14 result and a different fine-tuned model")
    result = compare(*data, xml, args.candidate, suite)
    result.update(original_sha256=hashes[0], tuned_sha256=hashes[1])
    write_json(args.candidate / "comparison.json", result)
    print(json.dumps({k: v for k, v in result.items() if not isinstance(v, (list, dict))}, indent=2))


if __name__ == "__main__":
    main()
