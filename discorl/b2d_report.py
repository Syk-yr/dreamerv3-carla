"""Paired Bench2Drive subset scores and integrity checks, without CARLA or GPU."""
from collections import Counter
import hashlib
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from .b2d_panel import OFFICIAL_XML
from .checkpoint import digest, write_json
from .panel import arms
from .report import bootstrap, csv_table

METRICS = ("ds", "success_pct", "completion_pct", "collision_pct", "stalled_pct",
           "off_route_pct", "outside_pct", "rule_pct", "scenario_timeout_pct", "finished_pct",
           "hold_10s_pct", "distance_m", "collision_count", "brake_pct", "side_pct", "hold_pct")
EXPOSURE = {"multi", "two_conflicts", "other"}
EMPTY_SPAWN = hashlib.sha256(repr([]).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def endpoint(record):
    """Match tools/merge_route_json.py and HR eval_bench2drive.aggregate for DS, RC and SR."""
    bad = record["infractions"]
    status = record["status"]
    finished = status in ("Completed", "Perfect")
    success = finished and not any(v for k, v in bad.items() if k != "min_speed_infractions")
    collisions = sum(len(bad[k]) for k in ("collisions_layout", "collisions_pedestrian", "collisions_vehicle"))
    stall = bool(bad["vehicle_blocked"] or bad["route_timeout"]
                 or any(k in status.lower() for k in ("timeout", "timed out", "blocked", "tickruntime")))
    rule = bool(bad["red_light"] or bad["stop_infraction"] or bad["yield_emergency_vehicle_infractions"])
    return dict(ds=record["scores"]["score_composed"], success_pct=100 * success,
                completion_pct=record["scores"]["score_route"], collision_pct=100 * (collisions > 0),
                collision_count=collisions, stalled_pct=100 * stall,
                off_route_pct=100 * bool(bad["route_dev"]), outside_pct=100 * bool(bad["outside_route_lanes"]),
                rule_pct=100 * rule, scenario_timeout_pct=100 * bool(bad["scenario_timeouts"]),
                finished_pct=100 * finished)


def actions(trace, native):
    choices = [t["selected"] for t in trace]
    holds = [sum(len(t["controls"]) for t in block)
             for key, block in groupby(trace, key=lambda t: t["selected"]) if key == native]
    longest = max(holds, default=0)
    commands = [cmd for t in trace for cmd in t["controls"]]
    return dict(hold_10s_pct=100 * (longest >= 100), longest_hold_s=longest / 10,
                brake_pct=100 * sum(c[2] > .1 for c in commands) / len(commands),
                side_pct=100 * sum(k > native for k in choices) / len(trace),
                hold_pct=100 * choices.count(native) / len(trace),
                hold=choices.count(native), left=choices.count(native + 1), right=choices.count(native + 2))


def verify(root, path, ix, case, label, signature):
    row = read(path)
    if (row["manifest"] != signature or row["case"] != case or row["arm"] != label or row["ix"] != ix
            or row["scene"] not in ("initialized", "not_reached")):
        raise ValueError(f"Invalid route identity or scenario at {path}")
    raw = root / row["raw"]
    source = root / "raw" / f"{ix:03}" / label
    trace_file = path.with_suffix(".trace.json")
    if (not raw.resolve().is_relative_to(source.resolve()) or digest(raw) != row["raw_sha256"]
            or digest(trace_file) != row["trace_sha256"]):
        raise ValueError(f"Missing or corrupt raw record at {path}")
    data = read(raw)
    record = row["statistics"]
    if (data["entry_status"] != "Finished" or data["_checkpoint"]["records"] != [record]
            or record["town_name"] != case["town"] or record["route_id"] != f"RouteScenario_{case['route']}_rep0"
            or not np.isfinite(list(record["scores"].values())).all()):
        raise ValueError(f"Invalid Leaderboard record at {path}")
    tel = row["telemetry"]
    trace = read(trace_file)
    # Published W4S has 64 native candidates. Never infer the native count from
    # the winner, since there is no reason all candidates will ever be chosen.
    native = tel.get("native_modes", 64)
    modes = tel.get("modes", native + 3)
    if (modes not in (native, native + 3) or not trace or len(trace) != tel["decisions"] or (tel["ticks_20hz"] + 1) // 2 != tel["steps"]
            or sum(len(t["controls"]) for t in trace) != tel["steps"]
            or any(t["tick"] != i * 5 or len(t["controls"]) != min(5, tel["steps"] - i * 5)
                   or not 0 <= t["selected"] < modes for i, t in enumerate(trace))
            or (label in ("base", "repeat") and
                any(t["selected"] != t["prior_best"] or t["selected"] >= native for t in trace))):
        raise ValueError(f"Trace and telemetry disagree at {path}")
    counts = {f"n_{k}": len(v) for k, v in record["infractions"].items()}
    return dict(ix=ix, model=label, **case, scene=row["scene"], status=record["status"],
                seconds=row["elapsed"], initial_empty=tel["spawn_sha256"] == EMPTY_SPAWN,
                **{k: v for k, v in tel.items() if k != "shadow"},
                **endpoint(record), **actions(trace, native), **counts), tel["shadow"]


def matched(root):
    run = read(root / "manifest.json")
    signature = digest(root / "manifest.json")
    panel = run["panel"]
    if (panel["xml_sha256"] != OFFICIAL_XML or panel["catalog_size"] != 220
            or panel["count"] not in (22, 44) or panel["count"] != len(panel["cases"])
            or len({x["route"] for x in panel["cases"]}) != panel["count"]
            or run["arms"] != arms(run["seeds"], run["modes"])):
        raise ValueError("Unexpected benchmark manifest")
    unavailable, incomplete, blocks, replay = {}, {}, [], []
    for ix, case in enumerate(panel["cases"]):
        folder = root / "results" / f"{ix:03}"
        omit = folder / "unavailable.json"
        if omit.exists():
            x = read(omit)
            if x["case"] != case or x["manifest"] != signature or not (root / x["log"]).is_file():
                raise ValueError(f"Unverified omission at {folder}")
            unavailable[str(case["route"])] = x["reason"]
            continue
        rows = {}
        shadow = None
        for model in run["arms"]:
            path = folder / (model + ".json")
            if path.exists():
                rows[model], extra = verify(root, path, ix, case, model, signature)
                if model == "base":
                    shadow = extra
        if len(rows) != len(run["arms"]):
            incomplete[str(case["route"])] = [k for k in run["arms"] if k not in rows]
            continue
        if set(shadow or {}) != set(run["arms"]) - {"repeat"}:
            raise ValueError(f"Incomplete paired replay at {folder}")
        replay.extend(dict(ix=ix, model=k, **case, decisions=rows["base"]["decisions"], **v)
                      for k, v in shadow.items())
        blocks.append((case, rows))
    status = dict(run=signature, planned=panel["count"], complete_cases=len(blocks),
                  complete_episodes=len(blocks) * len(run["arms"]), unavailable=unavailable, incomplete=incomplete)
    return run, blocks, replay, status


def groups(block):
    case, rows = block
    reference = rows["repeat"]
    names = ["all", "multi" if reference["multi_interaction"] else "other",
             "town12" if case["town"] == "Town12" else "other_towns"]
    if reference["peak_conflict"] >= 2:
        names.append("two_conflicts")
    if all(r["scene"] == "initialized" for r in rows.values()):
        names.append("initialized")
    if len({r["spawn_sha256"] for r in rows.values()}) == 1:
        names.append("same_spawn")
        if reference["spawn_sha256"] != EMPTY_SPAWN:
            names.append("same_populated")
    return names


def arrays(run, blocks):
    data = {k: np.array([[rows[k][m] for m in METRICS] for case, rows in blocks], dtype=float) for k in run["arms"]}
    for mode in run["modes"]:
        data[mode] = np.mean([data[f"s{s}_{mode}"] for s in run["seeds"]], axis=0)
    data["base_mean"] = (data["base"] + data["repeat"]) / 2
    return data


def interval(diff, weights):
    if weights is None:
        return [None] * len(METRICS), [None] * len(METRICS)
    lower, upper = np.quantile(weights @ diff, [.025, .975], axis=0).tolist()
    for j in np.flatnonzero(np.ptp(diff, axis=0) < 1e-10):
        lower[j] = upper[j] = None
    return lower, upper

def comparisons(run, blocks, name, samples=10000):
    data = arrays(run, blocks)
    roads = [c["road"] for c, _ in blocks]
    weights = bootstrap(roads, samples)
    index = dict(panel=name, n=len(blocks), roads=len(set(roads)))
    scores, effects = [], []
    dependent = name in EXPOSURE
    for label, x in data.items():
        if dependent and label in ("repeat", "base_mean"):
            continue
        avg = dict(zip(METRICS, x.mean(axis=0).tolist()))
        rate = 1.e5 * avg["collision_count"] / avg["distance_m"] if avg["distance_m"] else None
        scores.append(dict(**index, model=label, **avg, collisions_per_100km=rate))
    comparisons = [(m, "base") for m in run["modes"]] + [("meta", m) for m in run["modes"] if m != "meta"]
    if "aux" in run["modes"]:
        comparisons.append(("ac", "aux"))
    pairs = [(a, b, seed) for a, b in comparisons for seed in ["mean", *map(str, run["seeds"])]]
    if not dependent:
        pairs.extend([("repeat", "base", "mean"), ("meta", "base_mean", "mean")])
    for model, ref, seed in pairs:
        a = model if seed == "mean" else f"s{seed}_{model}"
        b = ref if seed == "mean" or ref not in run["modes"] else f"s{seed}_{ref}"
        diff = data[a] - data[b]
        low, high = interval(diff, weights)
        for j, metric in enumerate(METRICS):
            v = diff[:, j]
            effects.append(dict(**index, model=model, reference=ref, seed=seed, metric=metric,
                                delta=float(v.mean()), lower=low[j], upper=high[j],
                                positive=int((v > 1e-6).sum()), negative=int((v < -1e-6).sum()),
                                tied=int((abs(v) <= 1e-6).sum()), degenerate=low[j] is None))
    return scores, effects


def specificity(run, blocks, samples=10000):
    """Difference of paired changes between the exposure subset and its complement."""
    roads = np.array([c["road"] for c, _ in blocks])
    weights = bootstrap(roads, samples)
    results = []
    data = arrays(run, blocks)
    for name in ("multi", "two_conflicts", "other_towns"):
        mask = np.array([name in groups(b) for b in blocks])
        if mask.all() or not mask.any():
            continue
        both = weights is not None and min(len(set(roads[mask])), len(set(roads[~mask]))) >= 2
        if both:
            p, q = weights[:, mask], weights[:, ~mask]
            keep = (p.sum(1) > 0) & (q.sum(1) > 0)
            p, q = p[keep], q[keep]
            p, q = p / p.sum(1, keepdims=True), q / q.sum(1, keepdims=True)
        for ref in ("base", *(m for m in run["modes"] if m != "meta")):
            diff = data["meta"] - data[ref]
            first, second = diff[mask].mean(0), diff[~mask].mean(0)
            draw = p @ diff[mask] - q @ diff[~mask] if both else None
            for j, metric in enumerate(METRICS[:5]):
                low = high = None
                if both and len(draw) and np.ptp(draw[:, j]) > 1.e-10:
                    low, high = np.quantile(draw[:, j], [.025, .975]).tolist()
                results.append(dict(panel=name, reference=ref, metric=metric,
                                    n=int(mask.sum()), n_other=int((~mask).sum()),
                                    delta=float(first[j]), delta_other=float(second[j]),
                                    difference=float(first[j] - second[j]), lower=low, upper=high,
                                    valid_draws=len(draw) if both else 0))
    return results


def report(root):
    root = Path(root)
    run, blocks, replay, quality = matched(root)
    if not blocks:
        raise ValueError("No complete route blocks available")
    dest = root / "analysis"
    dest.mkdir(exist_ok=True)
    episodes = [row for _, block in blocks for row in block.values()]
    scores, effects = [], []
    names = sorted({name for b in blocks for name in groups(b)})
    quality["sizes"] = {}
    for name in names:
        subset = [b for b in blocks if name in groups(b)]
        quality["sizes"][name] = len(subset)
        rows, diffs = comparisons(run, subset, name)
        scores.extend(rows)
        effects.extend(diffs)
        if name in ("all", "multi", "two_conflicts", "other_towns"):
            print(name, "n =", len(subset))
            for row in rows:
                if row["model"] in ("base", "repeat", *run["modes"]):
                    print(f" {row['model']:6} DS={row['ds']:6.2f} SR={row['success_pct']:5.1f}% "
                          f"RC={row['completion_pct']:5.1f}% collision={row['collision_pct']:5.1f}% "
                          f"stall={row['stalled_pct']:5.1f}%")
    quality.update(
        different_spawns=[c["route"] for c, b in blocks if "same_spawn" not in groups((c, b))],
        empty_start=[c["route"] for c, b in blocks if all(r["spawn_sha256"] == EMPTY_SPAWN for r in b.values())],
        distinct_towns=len({c["town"] for c, _ in blocks}), distinct_types=len({c["scenario"] for c, _ in blocks}),
        scene=dict(Counter(r["scene"] for r in episodes)), gaps=sum(r["gaps"] for r in episodes),
        ticks=sum(r["ticks_20hz"] for r in episodes), decisions=sum(r["decisions"] for r in episodes),
        disagreement={m: sum(b["base"][m] != b["repeat"][m] for _, b in blocks) for m in METRICS[:5]},
        repeat_abs_difference={m: float(np.mean([abs(b["base"][m] - b["repeat"][m])
                                              for _, b in blocks])) for m in METRICS[:5]})
    for name, rows in (("episodes", episodes), ("scores", scores), ("effects", effects),
                       ("shadow", replay), ("specificity", specificity(run, blocks))):
        csv_table(dest / (name + ".csv"), rows)
    write_json(dest / "quality.json", quality)
    if quality["incomplete"]:
        print("Partial analysis only. Incomplete route blocks:", sorted(quality["incomplete"]))
    if quality["unavailable"]:
        print("Omitted for all policies:", quality["unavailable"])
    return quality
