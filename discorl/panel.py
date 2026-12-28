"""Prespecify an HR panel without access to any planner predictions or outcomes."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import random
import xml.etree.ElementTree as ET

import numpy as np

from envs.carla_gym.envs.bench2drive.catalog import scenario_family
from .routes import road_groups
from .traffic import DYNAMIC

MODES = ("meta", "frozen", "ac")


def modes_for(plan):
    return MODES + ("aux",) if plan.get("include_aux") else MODES


def arms(seeds, modes=MODES):
    return ["base", "repeat"] + [f"s{s}_{m}" for s in seeds for m in modes]


def interleave(groups, rng):
    """Mix families, then traffic levels, with roughly proportional prefixes."""
    queues = []
    for key in sorted(groups):
        values = list(groups[key])
        rng.shuffle(values)
        if values:
            queues.append(values)
    rng.shuffle(queues)
    merged = [(float(i + .5) / len(q), j, x) for j, q in enumerate(queues)
              for i, x in enumerate(q)]
    return [x for _, _, x in sorted(merged)]


def build_panel(xml, exclude=(), seed=28121):
    """One standard route per eligible type, one stress route per dynamic/two-way type.

    Two fixed reserve rounds can increase precision if the simulation budget allows.
    No repeated route ID. Prefer a new directed 15 m road component when available.
    """
    rng = random.Random(seed)
    excluded = set(map(int, exclude))
    types, tracks, catalogue = defaultdict(list), {}, set()
    for r in ET.parse(xml).getroot().findall("route"):
        rid = int(r.get("id"))
        if r.get("town") != "Town13" or len(r.findall("scenarios/scenario")) != 1 or rid in catalogue:
            raise ValueError("Expected a unique Town13 route and a single scenario per case")
        catalogue.add(rid)
        name = r.find("scenarios/scenario").get("type")
        types[name]  # Keep types for which all routes were explicitly excluded.
        if rid not in excluded:
            types[name].append(rid)
            tracks[rid] = np.asarray([(float(p.get("x")), float(p.get("y")))
                                      for p in r.findall("waypoints/position")])
    if excluded - catalogue or not tracks:
        raise ValueError("Invalid or exhaustive exclusions")
    for ids in types.values():
        rng.shuffle(ids)
    roads = {int(r): int(min(group)) for group in road_groups(tracks) for r in group}
    used = set()
    result = []

    def draw(traffic, stage):
        groups = defaultdict(list)
        for name, ids in sorted(types.items(), key=lambda pair: (len(pair[1]), pair[0])):
            family = scenario_family(name)
            dynamic = family in DYNAMIC or name.endswith("TwoWays")
            if not ids or (traffic == "dense" and not dynamic):
                continue
            r = next((k for k in ids if roads[k] not in used), ids[0])
            used.add(roads[r])
            ids.remove(r)
            groups[family].append(dict(route=r, traffic=traffic, seed=(seed * 10007 + r) % 2**31,
                                       stage=stage, family=family, scenario=name, road=roads[r]))
        return interleave(groups, rng)

    standard, dense = draw("standard", "main"), draw("dense", "main")
    # Merge without reshuffling the balanced family orders.
    order = [(float(i + .5) / len(q), j, x) for j, q in enumerate([standard, dense])
             for i, x in enumerate(q)]
    result.extend(x for _, _, x in sorted(order))
    result.extend(draw("dense", "extra_dense"))
    result.extend(draw("standard", "extra_standard"))
    return dict(version=1, seed=seed, xml_sha256=hashlib.sha256(Path(xml).read_bytes()).hexdigest(),
                catalog_size=len(catalogue), excluded=sorted(excluded),
                excluded_types=sorted({k for k in types} - {x["scenario"] for x in result}),
                primary_cases=len(standard) + len(dense), cases=result,
                comparisons=["meta - base", "frozen - base", "ac - base", "meta - frozen",
                             "meta - ac", "repeat - base"],
                primary="Route completion and successful finish. Monitor collisions, rules and stalls.",
                populations=["standard", "dense", "multi", "dense_multi", "two_conflicts", "all"],
                multi="Select using repeat only. >=2 moving actors simultaneously including >=1 threat, "
                      "all sustained for >=3 ticks. Use base, not repeat, for the paired effect.",
                two_conflicts="repeat.peak_conflict >= 2",
                estimand="Average training seeds within a route, then average paired route differences. "
                         "Bootstrap directed road components. Report seeds separately.",
                stopping="Fixed main panel. Extend only by prespecified reserves in order, based on time. "
                         "Count completed pairs. Report missing and partial cases, never substitute routes.")


def schedule(panel, seeds, modes=MODES):
    """An independent randomized order per route balances time and reset effects."""
    labels = arms(seeds)
    rng = random.Random(panel["seed"] + 17)
    extra = [label for label in arms(seeds, modes) if label not in labels]
    insert = random.Random(panel["seed"] + 19)
    for ix, case in enumerate(panel["cases"]):
        order = rng.sample(labels, len(labels))
        # Additional controls keep the original ordering between all primary arms.
        for label in extra:
            order.insert(insert.randrange(len(order) + 1), label)
        for label in order:
            yield ix, case, label


def exclusions(report, omit):
    removed = set(omit)
    if report:
        data = json.loads(Path(report).read_text(encoding="utf-8"))
        removed.update(data["Town13_eval"]["routes_matching_cache"])
    return sorted(removed)
