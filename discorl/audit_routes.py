"""Offline route audit. Run python -m discorl.audit_routes [--cache PATH]."""
import argparse
from collections import Counter
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree

from envs.carla_gym.envs.bench2drive.catalog import scenario_family
from .config import ROOT, settings
from .routes import split_tasks, windows


def matching_routes(reference, candidates, metres=15, radius=2.5):
    """Flag any same-direction run close to a single reference for the full window."""
    out = []
    if not reference:
        return out
    bank = np.concatenate([windows(xy, metres) for xy in reference])
    tree = cKDTree(bank[:, 0])
    for route, xy in candidates.items():
        w = windows(xy, metres)
        for segment, indices in zip(w, tree.query_ball_point(w[:, 0], radius)):
            if indices and np.any(np.all(((bank[indices] - segment)**2).sum(-1) <= radius**2, axis=1)):
                out.append(route)
                break
    return sorted(out)


def xy(point):
    return float(point.get("x")), -float(point.get("y"))


def catalog(path):
    tasks, tracks, distances = [], {}, []
    missing_weather = 0
    for route in ET.parse(path).getroot().findall("route"):
        key = int(route.get("id"))
        track = np.array([xy(p) for p in route.findall("waypoints/position")])
        if key in tracks:
            raise ValueError("Expected unique route IDs in each HR v2 split")
        tracks[key] = track
        event = route.find("scenarios/scenario")
        family = scenario_family("LaneFollow" if event is None else event.get("type"))
        scenario = "LaneFollow" if event is None else event.get("type")
        tasks.append(dict(route_id=key, family=family, scenario=scenario))
        missing_weather += route.find("weathers/weather") is None
        if event is not None and event.find("trigger_point") is not None:
            k = np.linalg.norm(track - xy(event.find("trigger_point")), axis=1).argmin()
            distances.append(np.linalg.norm(np.diff(track[:k+1], axis=0), axis=1).sum())
    stats = dict(routes=len(tracks), families=dict(Counter(t["family"] for t in tasks)),
                 missing_xml_weather=missing_weather, explicit_triggers=len(distances),
                 within_5m=int((np.array(distances) <= 5.).sum()),
                 trigger_median_m=round(float(np.median(distances)), 2) if distances else None)
    return tasks, tracks, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="optional math-frame npz with clip, xy and off arrays")
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    _, cfg = settings([] if args.seed is None else [f"seed={args.seed}"])
    results = dict(seed=cfg.seed)
    for env in cfg.train_envs:
        tasks, tracks, stats = catalog(env.env_configs.route_file)
        for name, paths in (("id", None), ("road", tracks)):
            support, query = split_tasks(tasks, cfg.seed, paths)
            reference = [tracks[tasks[i]["route_id"]] for i in support]
            check = {tasks[i]["route_id"]: tracks[tasks[i]["route_id"]] for i in query}
            stats[name] = dict(support=len(support), query=len(query),
                               support_types=len({tasks[i]["scenario"] for i in support}),
                               query_types=len({tasks[i]["scenario"] for i in query}),
                               query_matching_support=matching_routes(reference, check))
        results[env.env_configs.carla_map] = stats
    _, held_out, stats = catalog(ROOT / "envs/carla_gym/envs/v2_routes/eval.xml")
    if args.cache:
        with np.load(args.cache, allow_pickle=False) as cache:
            names, points, offsets = cache["clip"], cache["xy"], cache["off"]
            reference = [points[a:b] for name, a, b in zip(names, offsets, offsets[1:])
                         if "_Town13_" in name]
        stats.update(cache_clips=len(reference), routes_matching_cache=matching_routes(reference, held_out))
    results["Town13_eval"] = stats
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
