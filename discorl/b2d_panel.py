"""Freeze a reproducible subset of Bench2Drive 0.0.4 before loading a planner."""
from collections import defaultdict
from pathlib import Path
import random
from xml.etree import ElementTree

import numpy as np

from envs.carla_gym.envs.bench2drive.catalog import scenario_family
from .checkpoint import digest
from .panel import interleave
from .routes import road_groups
from .traffic import DYNAMIC

OFFICIAL_XML = "885debbc3d87f14351b521d8da0dc9d25fcee1f0d926ed1c92cc9ff62504ca45"


def candidates(xml):
    if digest(xml) != OFFICIAL_XML:
        raise ValueError("Expected the official Bench2Drive 0.0.4 validation XML")
    routes = {}
    for row in ElementTree.parse(xml).getroot().findall("route"):
        rid = int(row.get("id"))
        event, = row.findall("scenarios/scenario")
        if rid in routes:
            raise ValueError(f"Duplicate Bench2Drive ID {rid}")
        points = np.asarray([(float(p.get("x")), float(p.get("y")))
                             for p in row.findall("waypoints/position")])
        routes[rid] = (row.get("town"), event.get("type"), points)
    if len(routes) != 220 or len({s for _, s, _ in routes.values()}) != 42:
        raise ValueError("Unexpected Bench2Drive catalogue")
    return routes


def build(xml, count=44, seed=33473):
    if count not in (22, 44):
        raise ValueError("Select 22 or 44 routes")
    routes = candidates(Path(xml))
    roads, by_type = {}, defaultdict(list)
    for town in sorted({t for t, _, _ in routes.values()}):
        tracks = {k: v[2] for k, v in routes.items() if v[0] == town}
        for component in road_groups(tracks):
            for rid in component:
                roads[int(rid)] = int(min(component))
    for rid, (_, name, _) in routes.items():
        by_type[name].append(rid)
    rng = random.Random(seed)
    groups = defaultdict(list)
    used = set()

    def draw(name):
        ids = by_type[name]
        rng.shuffle(ids)
        rid = next((i for i in ids if roads[i] not in used), ids[0])
        ids.remove(rid)
        used.add(roads[rid])
        town = routes[rid][0]
        family = scenario_family(name)
        groups[family].append(dict(route=rid, town=town, scenario=name, family=family,
                                   road=roads[rid], seed=0, stage="main"))

    for name in sorted(by_type, key=lambda s: (len(by_type[s]), s)):
        draw(name)
    for dynamic in (True, False):
        eligible = sorted(k for k, ids in by_type.items() if ids and
                          (scenario_family(k) in DYNAMIC if dynamic else k.endswith("TwoWays"))
                          and any(roads[i] not in used for i in ids))
        draw(rng.choice(eligible))
    cases = interleave(groups, rng)[:count]
    return dict(catalog_size=220, count=count, seed=seed, cases=cases, xml_sha256=OFFICIAL_XML,
                selection="Seeded by type, one per class then one dynamic and one two-way. Prefer distinct directed road components.",
                protocol="Bench2Drive 0.0.4, local MAP, HR camera rig and tracker. Same seed within each route. No training updates.",
                metrics=["DS", "RC", "SR", "collisions", "stalled", "outside_route_lanes", "red_light", "stop_infraction"],
                grouping="The independent repeat defines multi and two_conflicts. Use the other base run for scoring.",
                unavailable="Only a documented scene generation error or skipped scene is omitted for all arms. Keep driving failures and not-reached cases. Never substitute routes.")
