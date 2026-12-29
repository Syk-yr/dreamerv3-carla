"""Aggregate disjoint Bench2Drive shards, rejecting duplicates and missing telemetry."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean


def report(split, shards, partial=False, include_skipped=False):
    expected = json.loads(split.read_text())["routes"]
    ids = {int(x) for x in expected}
    if len(ids) != len(expected):
        raise ValueError("duplicate split ID")
    records = {}
    reference = None
    for shard in shards:
        spec = json.loads((shard / "manifest.json").read_text())
        keys = (
            "sha256",
            "xml_sha256",
            "eval_agent",
            "eval_track",
            "quality",
            "no_rendering",
            "model_config",
            "seed",
            "route_align",
            "amp_dtype",
            "use_hr_teacher",
            "use_ema",
        )
        signature = [spec.get(k) for k in keys]
        if reference is not None and reference != signature:
            raise ValueError("different policies or evaluation protocols")
        reference = signature
        for path in (shard / "routes").glob("*.json"):
            rid = int(path.stem)
            if rid not in ids or rid in records:
                raise ValueError(f"unexpected or duplicate {rid}")
            data = json.loads(path.read_text())
            (r,) = data["_checkpoint"]["records"]
            metric = shard / "metrics" / r["save_name"] / "metric_info.json"
            if (
                r["route_id"] != f"RouteScenario_{rid}_rep0"
                or data["entry_status"] != "Finished"
                or (
                    r.get("scenario_status") != "initialized"
                    and not (include_skipped and r.get("scenario_status") == "skipped")
                )
                or not metric.is_file()
                or not metric.stat().st_size
                or not all(math.isfinite(x) for x in r["scores"].values())
            ):
                raise ValueError(f"invalid record {rid}")
            records[rid] = r
    if not partial and set(records) != ids:
        raise ValueError(f"missing routes {sorted(ids - set(records))}")
    rows = list(records.values())
    successes = sum(
        r["status"] in ("Completed", "Perfect")
        and not any(
            v for k, v in r["infractions"].items() if k != "min_speed_infractions"
        )
        for r in rows
    )
    return {
        "n": len(rows),
        "skipped": sorted(
            k for k, r in records.items() if r["scenario_status"] == "skipped"
        ),
        "success": successes,
        "sr": successes / len(rows),
        "ds": mean(r["scores"]["score_composed"] for r in rows),
        "rc": mean(r["scores"]["score_route"] for r in rows),
        "ip": mean(r["scores"]["score_penalty"] for r in rows),
        "status": dict(Counter(r["status"] for r in rows)),
        "violations": dict(
            Counter(k for r in rows for k, v in r["infractions"].items() for _ in v)
        ),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("split", type=Path)
    ap.add_argument("shards", type=Path, nargs="+")
    ap.add_argument("--partial", action="store_true")
    ap.add_argument(
        "--include-skipped",
        action="store_true",
        help="Match eval_bench2drive aggregation, explicitly report skipped IDs",
    )
    args = ap.parse_args()
    print(
        json.dumps(
            report(args.split, args.shards, args.partial, args.include_skipped),
            indent=2,
        )
    )
