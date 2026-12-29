"""Strict paired estimates for fixed route sets, including failures and ties."""
from collections import defaultdict
from itertools import combinations

import numpy as np

from .checkpoint import write_json
from .report import bootstrap, csv_table


def describe(cases, arms, metrics, trained=("Town12", "Town15"), dev=("Town03",)):
    """cases contains (case, {arm: row}). The arm order determines contrast signs."""
    cells = defaultdict(list)
    seen = set()
    for case, rows in cases:
        if case["route"] in seen or set(rows) != set(arms):
            raise ValueError("Duplicated route or unpaired observations")
        seen.add(case["route"])
        town = case["town"]
        bucket = "train_towns" if town in trained else "cross_town"
        groups = ["all", bucket, "town_" + town, "scenario_" + case["scenario"]]
        if case.get("family"):
            groups.append("family_" + case["family"])
        if town in dev:
            groups.append("dev_town")
        elif town not in trained:
            groups.append("unseen_towns")
        if all("spawn_sha256" in r for r in rows.values()) and len({
                r["spawn_sha256"] for r in rows.values()}) == 1:
            groups.append("same_spawn")
        for group in groups:
            cells[group].append((case, rows))

    tables = {}
    for name, values in cells.items():
        data = {arm: np.array([[rows[arm][m] for m in metrics] for _, rows in values], dtype=float)
                for arm in arms}
        if any(not np.isfinite(x).all() for x in data.values()):
            raise ValueError("Nonfinite paired observations")
        averages = {arm: dict(zip(metrics, x.mean(axis=0).tolist())) for arm, x in data.items()}
        components = [case.get("road", case["route"]) for case, _ in values]
        weights = bootstrap(components)
        contrasts = []
        for a, b in combinations(arms, 2):
            delta = data[b] - data[a]
            diff = dict(zip(metrics, delta.mean(0).tolist()))
            gain = dict(zip(metrics, (delta > 0).sum(0).tolist()))
            loss = dict(zip(metrics, (delta < 0).sum(0).tolist()))
            ci = None
            if weights is not None:
                ci = dict(zip(metrics, np.quantile(weights @ delta, [.025, .975], axis=0).T.tolist()))
            contrasts.append(dict(model=b, reference=a, delta=diff, positive=gain, negative=loss,
                                  paired_bootstrap_95=ci))
        tables[name] = dict(n=len(values), roads=len(set(components)), means=averages, pairs=contrasts)
    return tables


def export(folder, cases, arms, metrics, status, **kwargs):
    folder.mkdir(parents=True, exist_ok=True)
    tables = describe(cases, arms, metrics, **kwargs)
    write_json(folder / "paired.json", dict(status=status, groups=tables))
    csv_table(folder / "routes.csv", [{**c, **rows[a], "arm": a} for c, rows in cases for a in arms])
    csv_table(folder / "scores.csv", [dict(group=k, n=g["n"], arm=a, **r)
                                      for k, g in tables.items() for a, r in g["means"].items()])
    return tables
