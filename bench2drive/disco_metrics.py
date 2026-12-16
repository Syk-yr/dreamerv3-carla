"""Training JSONL and validated Bench2Drive route-level metrics."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import shutil
from statistics import fmean
import time
import xml.etree.ElementTree as ET

from bench2drive.tools.build_rl_train_routes import assign_skill_family, _sha256_file


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.time(), **row}, allow_nan=False) + "\n")


DRIVING_STATUSES = {"Perfect", "Completed", "Failed", "Failed - Agent timed out",
                    "Failed - Agent got blocked", "Failed - Agent deviated from the route",
                    "Failed - TickRuntime"}


def validate_record(r, route):
    scenario = route.find("scenarios/scenario")
    if (r.get("route_id") != f"RouteScenario_{route.get('id')}_rep0"
            or r.get("scenario_name") != scenario.get("name")
            or r.get("town_name") != route.get("town")):
        raise ValueError(f"Scenario or map mismatch on {r.get('route_id')}")
    if not all(math.isfinite(float(r["scores"][k])) for k in ("score_route", "score_composed")):
        raise ValueError(f"Non-finite score on {r['route_id']}")
    if r["status"] not in DRIVING_STATUSES:
        raise ValueError(f"Evaluator failure on {r['route_id']}: {r['status']}")


def read_records(result, routes):
    """Require a completed evaluator run. Driving failures are valid observations."""
    data = json.loads(Path(result).read_text())
    ck = data["_checkpoint"]
    records = ck["records"]
    expected = {f"RouteScenario_{r.attrib['id']}_rep0": r for r in ET.parse(routes).iterfind("route")}
    n = len(expected)
    if (data["entry_status"] != "Finished" or not n or ck["progress"] != [n, n]
            or len(records) != n or {r["route_id"] for r in records} != set(expected)):
        raise ValueError(f"Incomplete or mismatched results in {result}")
    for r in records:
        route = expected[r["route_id"]]
        scenario = route.find("scenarios/scenario")
        validate_record(r, route)
        r["skill"] = scenario.attrib["type"]
        r["family"] = assign_skill_family(r["skill"])
    ds = float(ck["global_record"]["scores_mean"]["score_composed"])
    mean = fmean(float(r["scores"]["score_composed"]) for r in records)
    if not math.isfinite(ds) or not math.isclose(ds, mean, abs_tol=1e-5):
        raise ValueError(f"Invalid Driving Score in {result}")
    return records


def summarize(records):
    def aggregate(group):
        violations = Counter()
        for rec in group:
            violations.update({k: len(v) for k, v in rec["infractions"].items()})
        return {
            "routes": len(group),
            "driving_score": round(fmean(float(r["scores"]["score_composed"]) for r in group), 6),
            "route_completion": round(fmean(float(r["scores"]["score_route"]) for r in group), 6),
            "completion_rate": fmean(r["status"] in ("Perfect", "Completed") for r in group),
            "perfect_rate": fmean(r["status"] == "Perfect" for r in group),
            # Explicit local success metric. Keep all low-speed reports in the histogram.
            "success_rate": fmean(
                r["status"] in ("Completed", "Perfect") and
                not any(v for k, v in r["infractions"].items() if k != "min_speed_infractions")
                for r in group
            ),
            "infractions": dict(violations),
            "statuses": dict(Counter(rec["status"] for rec in group)),
        }
    groups = defaultdict(list)
    for rec in records:
        groups[str(rec["family"])].append(rec)
    return {**aggregate(records), "by_family": {k: aggregate(g) for k, g in sorted(groups.items())}}


def select_best(folder, checkpoint, result, routes, manifest, step, epoch):
    """Only the exact, complete, hash-verified dev20 may promote a checkpoint."""
    if (_sha256_file(routes) != manifest["dev_sha256"]
            or len(manifest["dev_route_ids"]) != 20
            or [r.attrib["id"] for r in ET.parse(routes).iterfind("route")] != manifest["dev_route_ids"]):
        raise ValueError("Expected the complete dev20 XML recorded in the route manifest")
    rows = read_records(result, routes)
    metrics = summarize(rows)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    meta = folder / "best.json"
    best = folder / "best.ckpt"
    if meta.exists() and best.exists():
        previous = json.loads(meta.read_text())
        if previous["dev_sha256"] != manifest["dev_sha256"]:
            raise ValueError("Cannot compare checkpoints across different dev splits")
        if metrics["driving_score"] <= previous["driving_score"]:
            return False
    tmp = folder / "best.ckpt.tmp"
    shutil.copyfile(checkpoint, tmp)
    report = dict(metrics, step=step, epoch=epoch, dev_sha256=manifest["dev_sha256"],
                  checkpoint_sha256=_sha256_file(tmp), result=str(result))
    meta_tmp = folder / "best.json.tmp"
    meta_tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(best)
    meta_tmp.replace(meta)
    return True
