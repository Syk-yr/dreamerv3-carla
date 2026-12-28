"""Matched comparisons on complete HR route blocks, including negative results."""
from collections import Counter
import csv
import json
from pathlib import Path

import numpy as np

from . import checkpoint
from .panel import MODES, arms, modes_for

METRICS = ("completion_pct", "success_pct", "collision_pct", "off_route_pct", "rule_pct",
           "stalled_pct", "low_ttc_pct", "raw_return", "distance_m", "brake_pct")
PAIRS = (("meta", "base"), ("frozen", "base"), ("ac", "base"), ("meta", "frozen"),
         ("meta", "ac"), ("repeat", "base"), ("meta", "base_mean"))
OUTCOMES = ("completed", "collision", "off_route", "red_light", "stop_sign",
            "blocked", "stuck", "timeout")


def measures(row):
    outcome = row["outcome"]
    if outcome not in OUTCOMES:
        raise ValueError(outcome)
    return np.asarray([100 * row["completion"], 100 * (outcome == "completed"),
                       100 * (outcome == "collision"), 100 * (outcome == "off_route"),
                       100 * (outcome in ("red_light", "stop_sign")),
                       100 * (outcome in ("blocked", "stuck", "timeout")),
                       100 * (row["min_ttc"] < 2.), row["raw_return"], row["distance_m"],
                       100 * row["brake_fraction"]], dtype=float)


def groups(block):
    case, rows = block
    reference = rows["repeat"]["stats"]
    names = ["all", case["traffic"]]
    if reference["multi_interaction"]:
        names.extend(["multi", case["traffic"] + "_multi"])
    if reference["peak_conflict"] >= 2:
        names.append("two_conflicts")
    if len({r["stats"]["spawn_sha256"] for r in rows.values()}) == 1:
        names.append("same_spawn")
    return names


def bootstrap(roads, samples=10000, seed=98123):
    """Resample connected road components, keep all policies on each route together."""
    _, ix = np.unique(roads, return_inverse=True)
    n = len(np.unique(ix))
    if n < 2:
        return None
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1. / n), samples)[:, ix]
    return weights / weights.sum(1, keepdims=True)


def comparisons(blocks, seeds, name, cohort, samples=10000, modes=MODES):
    data = {label: np.stack([measures(rows[label]["stats"]) for _, rows in blocks])
            for label in arms(seeds, modes)}
    seed_labels = {m: [f"s{s}_{m}" for s in seeds] for m in modes}
    for m, labels in seed_labels.items():
        data[m] = np.mean([data[k] for k in labels], 0)
    data["base_mean"] = (data["base"] + data["repeat"]) / 2
    roads = [case["road"] for case, _ in blocks]
    weights = bootstrap(roads, samples)
    index = dict(cohort=cohort, panel=name, n=len(blocks), roads=len(set(roads)))
    scores, effects = [], []
    selected_on_repeat = name.endswith("multi") or name == "two_conflicts"
    for label, values in data.items():
        if selected_on_repeat and label in ("repeat", "base_mean"):
            continue
        km = values[:, 8].sum() / 1000.
        rate = float(values[:, 2].sum() / km) if km > 0 else None
        scores.append(dict(**index, model=label, **dict(zip(METRICS, values.mean(0).tolist())),
                           collisions_per_100km=rate))
    comparisons_ = PAIRS
    if "aux" in modes:
        comparisons_ += (("aux", "base"), ("meta", "aux"), ("ac", "aux"))
    pairs = [(a, b, "mean") for a, b in comparisons_]
    for s in seeds:
        pairs.extend((a, b, str(s)) for a, b in comparisons_ if a != "repeat" and b != "base_mean")
    for a, b, seed in pairs:
        if selected_on_repeat and (a == "repeat" or b == "base_mean"):
            continue
        key_a = f"s{seed}_{a}" if seed != "mean" else a
        key_b = f"s{seed}_{b}" if seed != "mean" and b in modes else b
        diff = data[key_a] - data[key_b]
        if weights is not None:
            lo, hi = np.quantile(weights @ diff, [.025, .975], axis=0).tolist()
        else:
            lo = hi = [None] * len(METRICS)
        for j, metric in enumerate(METRICS):
            vector = diff[:, j]
            effects.append(dict(**index, model=a, reference=b, seed=seed, metric=metric,
                                delta=float(vector.mean()), lower=lo[j], upper=hi[j],
                                positive=int((vector > 1e-6).sum()), negative=int((vector < -1e-6).sum()),
                                tied=int((abs(vector) <= 1e-6).sum()),
                                degenerate=bool(np.ptp(vector) < 1e-12)))
    return scores, effects


def specificity(blocks, seeds, cohort, samples=10000):
    """Exploratory difference in treatment effects between disjoint sets of routes.

    Resample whole road components across both groups in each draw. Positive
    differences favor the first group on progress/success, negative on collisions.
    The repeat drive defines exposure and is never used to score its own subset.
    """
    roads = np.array([c["road"] for c, _ in blocks])
    weights = bootstrap(roads, samples)
    scores = {k: np.stack([measures(r[k]["stats"])[:3] for _, r in blocks])
              for k in arms(seeds)}
    for mode in MODES:
        scores[mode] = np.mean([scores[f"s{s}_{mode}"] for s in seeds], axis=0)
    results = []
    for panel in ("dense", "multi", "two_conflicts"):
        mask = np.array([panel in groups(b) for b in blocks])
        if not mask.any() or mask.all():
            continue
        both = min(len(set(roads[mask])), len(set(roads[~mask]))) >= 2
        if both:
            a, b = weights[:, mask], weights[:, ~mask]
            keep = (a.sum(1) > 0) & (b.sum(1) > 0)
            a, b = a[keep], b[keep]
            a, b = a / a.sum(1, keepdims=True), b / b.sum(1, keepdims=True)
        for reference in ("base", "frozen", "ac"):
            diff = scores["meta"] - scores[reference]
            first, other = diff[mask].mean(0), diff[~mask].mean(0)
            draws = a @ diff[mask] - b @ diff[~mask] if both else None
            for j, metric in enumerate(METRICS[:3]):
                lo, hi = None, None
                if both and len(draws) and np.ptp(draws[:, j]) > 1e-9:
                    lo, hi = np.quantile(draws[:, j], [.025, .975]).tolist()
                results.append(dict(cohort=cohort, panel=panel, reference=reference, metric=metric,
                                    n=int(mask.sum()), n_other=int((~mask).sum()),
                                    delta=float(first[j]), delta_other=float(other[j]),
                                    difference=float(first[j] - other[j]), lower=lo, upper=hi,
                                    valid_draws=len(draws) if both else 0))
    return results


def csv_table(path, rows):
    if not rows:
        return
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def read_study(root):
    from .study import check_record, record_path
    def load(name):
        return json.loads((root / name).read_text())
    plan, panel, models = (load(k + ".json") for k in ("plan", "panel", "models"))
    run = checkpoint.digest(root / "models.json")
    if (models["plan_sha256"] != checkpoint.digest(root / "plan.json")
            or plan["panel_sha256"] != checkpoint.digest(root / "panel.json")
            or plan["arms"] != arms(plan["seeds"], modes_for(plan))):
        raise ValueError("Experiment inputs differ from those used during evaluation")
    complete, partial, missing = [], {}, []
    for ix, case in enumerate(panel["cases"]):
        rows = {}
        for label in plan["arms"]:
            path = record_path(root, ix, label)
            if not path.exists():
                continue
            row = json.loads(path.read_text())
            check_record(row, ix, case, label, run)
            if checkpoint.digest(path.with_suffix(".trace.json")) != row["trace_sha256"]:
                raise ValueError(f"Corrupt episode trace: {path}")
            rows[label] = row
        if len(rows) == len(plan["arms"]):
            complete.append((case, rows))
        elif rows:
            partial[str(case["route"])] = list(rows)
        elif ix < panel["primary_cases"]:
            missing.append(case["route"])
    return plan, panel, complete, partial, missing


def quality(blocks):
    baseline = [rows["base"]["stats"] for _, rows in blocks]
    repeat = [rows["repeat"]["stats"] for _, rows in blocks]
    mismatched = [c["route"] for c, r in blocks if "same_spawn" not in groups((c, r))]
    bg = [len({row["stats"]["bg_vehicles"] for row in rows.values()}) for _, rows in blocks]
    return dict(n=len(blocks), different_spawns=mismatched,
                different_vehicle_count=sum(n > 1 for n in bg),
                outcome_disagreement=sum(a["outcome"] != b["outcome"] for a, b in zip(baseline, repeat)),
                success_disagreement=sum((a["outcome"] == "completed") != (b["outcome"] == "completed")
                                         for a, b in zip(baseline, repeat)),
                completion_abs_diff_pct=float(100 * np.mean([abs(a["completion"] - b["completion"])
                                                             for a, b in zip(baseline, repeat)])),
                real_multi=sum(b["multi_interaction"] for b in repeat),
                two_conflicts=sum(b["peak_conflict"] >= 2 for b in repeat),
                bg_mean=float(np.mean([a["bg_vehicles"] for a in baseline])),
                family_counts=dict(Counter(c["family"] for c, _ in blocks)))


def report(root):
    root = Path(root)
    from .study import unavailable
    plan, panel, complete, partial, missing = read_study(root)
    failures = unavailable(root, panel, checkpoint.digest(root / "models.json"))
    excluded = {row["case"]["route"] for row in failures.values()}
    complete = [b for b in complete if b[0]["route"] not in excluded]
    if not complete:
        raise ValueError("No complete matched route blocks yet")
    out = root / "analysis"
    out.mkdir(exist_ok=True)
    scores, effects, rows, replay, differences = [], [], [], [], []
    meta = dict(run=checkpoint.digest(root / "models.json"), planned_main=panel["primary_cases"],
                complete_cases=len(complete), complete_episodes=len(complete) * len(plan["arms"]),
                partial=partial, missing_main=missing, summaries={},
                unavailable={str(r["case"]["route"]): r["reason"] for r in failures.values()})
    for case, variants in complete:
        for label, record in variants.items():
            stats = dict(record["stats"])
            stats.update(stats.pop("reward_terms"))
            rows.append(dict(ix=record["ix"], model=label, seconds=record["seconds"],
                             road=case["road"], stage=case["stage"], **stats))
        for label, diagnostics in variants["base"]["shadow"].items():
            replay.append(dict(ix=variants["base"]["ix"], model=label, **case, **diagnostics))
    main = [block for block in complete if block[0]["stage"] == "main"]
    sets = {"main": main}
    if len(main) != len(complete):
        sets["expanded"] = complete
        sets["reserve"] = [b for b in complete if b[0]["stage"] != "main"]
    for cohort, entries in sets.items():
        if not entries:
            continue
        differences.extend(specificity(entries, plan['seeds'], cohort))
        names = sorted({k for block in entries for k in groups(block)})
        for name in names:
            matched = [b for b in entries if name in groups(b)]
            summary = quality(matched)
            summary.update(outcomes={k: dict(Counter(r[k]["stats"]["outcome"] for _, r in matched))
                                     for k in plan["arms"]})
            meta["summaries"][f"{cohort}/{name}"] = summary
            s, e = comparisons(matched, plan["seeds"], name, cohort, modes=modes_for(plan))
            scores.extend(s)
            effects.extend(e)
            if name in ("all", "standard", "dense", "multi", "dense_multi", "two_conflicts"):
                print(f"{cohort} {name} n={len(matched)}")
                for row in s:
                    if row["model"] in ("base", "repeat", *modes_for(plan)):
                        print(f"  {row['model']:6} progress={row['completion_pct']:5.1f}% "
                              f"success={row['success_pct']:5.1f}% collision={row['collision_pct']:5.1f}%")
    checkpoint.write_json(out / "quality.json", meta)
    for name, table in (("episodes", rows), ("scores", scores), ("effects", effects),
                        ("shadow", replay), ("specificity", differences)):
        csv_table(out / f"{name}.csv", table)
    return meta
