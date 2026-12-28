"""Summarize complete paired Town03 route blocks with explicit missing cases and slot counts."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from discorl import checkpoint
from tools.eval_dinodrift_t03 import ROOT, validate


def route_row(arm, record, native, modes, base):
    stats = record["stats"]
    terms, trace = stats["reward_terms"], record["trace"]
    actions = [step["selected"] for step in trace]
    if not actions or min(actions) < 0 or max(actions) >= modes:
        raise ValueError(f"Out-of-range action in {arm}")
    if base and any(t["selected"] != t["prior_best"] or t["selected"] >= native for t in trace):
        raise ValueError("Non-native or non-greedy base action")
    if any(t["ticks"] != len(t["controls"]) for t in trace):
        raise ValueError("Incomplete control history")
    if sum(t["ticks"] for t in trace) != stats["ticks"] or trace[-1]["outcome"] != stats["outcome"]:
        raise ValueError("Inconsistent trace and outcome")
    frame = stats["start_frame"]
    for step in trace:
        if step["frame"] != frame:
            raise ValueError("Non-contiguous CARLA frame")
        frame += step["ticks"]
    outcome = stats["outcome"]
    lane = terms["reward_outside_lane"] < 0 or terms["reward_wrong_lane"] < 0
    return dict(arm=arm, ix=record["ix"], **record["case"], spawn=stats["spawn_sha256"],
                outcome=outcome, rc=100.*stats["completion"], success=int(outcome == "completed"),
                clean=int(outcome == "completed" and not lane), collision=int(outcome == "collision"),
                stall=int(outcome in ("blocked", "timeout", "stuck")),
                violation=int(outcome in ("red_light", "stop_sign")), off_route=int(outcome == "off_route"),
                lane=int(lane), detour=int(any(a >= native + 1 for a in actions)),
                hold_frames=actions.count(native), side_frames=sum(a > native for a in actions),
                ticks=stats["ticks"], decisions=len(actions), mean_xy_shift=stats["mean_xy_shift"],
                flip_rate=stats["residual_flip_rate"], seconds=record["seconds"])


def load_arm(root, label, panel, *, partial=False):
    run = json.loads((root / label / "run.json").read_text())
    if run["panel"] != checkpoint.digest(root / "panel.json"):
        raise ValueError("Panel hash differs")
    results, skipped = {}, {}
    native = run.get("native_modes", 64)
    modes = run.get("modes", native+3)
    for ix, case in enumerate(panel["cases"]):
        path = root / label / f"{ix:03d}.json"
        if not path.exists():
            if not partial:
                raise FileNotFoundError(path)
            skipped[ix] = "pending"
            continue
        item = json.loads(path.read_text())
        validate(item, ix, case)
        if "missing" in item:
            skipped[ix] = item["missing"]
        else:
            results[ix] = route_row(label, item, native, modes, run["model"] is None)
    return run, results, skipped


def table(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def report(root, labels, out, partial=False):
    if len(set(labels)) != len(labels):
        raise ValueError("Duplicate comparison arm")
    panel = json.loads((root / "panel.json").read_text())
    data = {name: load_arm(root, name, panel, partial=partial) for name in labels}
    common = sorted(set.intersection(*(set(rows) for _, rows, _ in data.values())))
    if not common:
        raise ValueError("No common valid routes")
    base = data[labels[0]][1]
    result = dict(panel_sha256=checkpoint.digest(root / "panel.json"),
                  requested=len(panel["cases"]), paired=len(common), indices=common,
                  excluded={k: v[2] for k, v in data.items()}, arms={})
    summaries, route_rows = [], []
    for arm, (spec, rows, _) in data.items():
        chosen = [rows[i] for i in common]
        route_rows.extend(chosen)
        totals = {key: sum(row[key] for row in chosen) for key in (
            "clean", "success", "collision", "stall", "violation", "off_route", "lane",
            "detour", "side_frames", "hold_frames", "ticks", "decisions")}
        clean_diff = [rows[ix]["clean"] - base[ix]["clean"] for ix in common]
        row = dict(arm=arm, n=len(common), rc=mean(r["rc"] for r in chosen),
                   sr=100.*totals["success"]/len(common), clean_sr=100.*totals["clean"]/len(common),
                   **totals, same_spawn=sum(rows[i]["spawn"] == base[i]["spawn"] for i in common),
                   clean_wins=clean_diff.count(1), clean_losses=clean_diff.count(-1),
                   step=spec.get("step"), model=spec["model"])
        summaries.append(row)
        result["arms"][arm] = row
        print(f"{arm:30} n={len(common):2} RC={row['rc']:5.1f} SR={row['sr']:4.1f} "
              f"clean={row['clean']:2} ({row['clean_sr']:4.1f}%) collision={row['collision']:2} "
              f"stall={row['stall']:2} rule={row['violation']:2} lane={row['lane']:2} "
              f"detour={row['detour']:2} spawn={row['same_spawn']:2}")
    if out:
        out.mkdir(parents=True, exist_ok=True)
        checkpoint.write_json(out/"paired.json", result)
        table(out/"scores.csv", summaries)
        table(out/"routes.csv", route_rows)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels", nargs="+", help="Baseline first")
    p.add_argument("--root", default=ROOT, type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--partial", action="store_true", help="Diagnostic only, skip pending cases")
    args = p.parse_args()
    report(args.root, args.labels, args.out, args.partial)
