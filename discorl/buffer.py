"""Provenance and route-disjoint folds shared by collection and offline training."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from .checkpoint import identity


def cache_contract(cfg):
    """A new rule may change the behavior distribution, never the cache interpretation."""
    spec = identity(cfg)
    for key in ("mode", "rule_sha256"):
        spec.pop(key)
    for key in ("reward_scale", "discount", "credit_profile", "cf_v5_lane_check",
                "cf_v5_yield_margin", "use_maneuvers", "guided_exploration"):
        spec[key] = cfg.get(key)
    if cfg.get("v5_balanced_reward", False):
        spec["v5_balanced_reward"] = True
    return spec


def check_source(source, expected, town, ordinal, *, strict=True):
    if source is None and not strict:  # Legacy World4Scorer buffers have no manifest.
        return
    if not source or source.get("contract") != expected:
        raise ValueError("Buffer does not match the planner, motion space, rewards or frozen weights")
    if (source.get("town"), source.get("ordinal")) != (town, ordinal):
        raise ValueError("Wrong town or ordinal in the episode provenance")


def route_key(stats):
    return (stats["town"], int(stats["route"]))


def _stratified_take(pool, size, families, rng):
    """Allocate an exact number of whole routes by largest remainder, then sample."""
    if not 0 <= size <= len(pool):
        raise ValueError("Previous split cannot match the new fractions without leakage")
    if not size:
        return set()
    buckets = defaultdict(list)
    for key in sorted(pool):
        buckets[(key[0], families[key])].append(key)
    counts = {k: len(v) * size // len(pool) for k, v in buckets.items()}
    rank = list(buckets)
    rng.shuffle(rank)
    rank.sort(key=lambda k: len(buckets[k]) * size % len(pool), reverse=True)
    for k in rank[:size - sum(counts.values())]:
        counts[k] += 1
    chosen = set()
    for k, xs in buckets.items():
        chosen.update(rng.sample(xs, counts[k]))
    return chosen


def assign_routes(families, seed, val_frac=.20, query_frac=.25, previous=None):
    """Freeze previous assignments across refreshes. Fractions count distinct routes."""
    if not (0 < val_frac < 1 and 0 < query_frac < 1 - val_frac):
        raise ValueError("Need non-empty support, query and held-out fractions")
    rng = random.Random(seed)
    free = set(families)
    names = ("support", "query", "val")
    groups = {name: set() for name in names}
    if previous is not None:
        for name in names:
            pinned = [tuple(row) for row in previous["routes"][name]]
            if len(pinned) != len(set(pinned)) or not set(pinned) <= free:
                raise ValueError("Missing, duplicated or overlapping routes in the previous split")
            groups[name].update(pinned)
            free.difference_update(pinned)
    for name, frac in (("val", val_frac), ("query", query_frac)):
        new = _stratified_take(free, round(len(families) * frac) - len(groups[name]), families, rng)
        groups[name].update(new)
        free.difference_update(new)
    groups["support"].update(free)
    if min(map(len, groups.values())) == 0 or len(groups["val"]) < 3:
        raise ValueError("Need non-empty training sets and at least three distinct validation routes")
    return {name: sorted(group) for name, group in groups.items()}


def partition_buffer(files, contract, seed, val_frac, previous=None, strict=True):
    import torch
    index, families, sources, skipped = defaultdict(list), {}, {}, []
    for path in sorted(files):
        raw = torch.load(path, map_location="cpu", weights_only=False)
        st = raw["stats"]
        key = route_key(st)
        ordinal = int(path.stem.rsplit("_", 1)[-1])
        src = raw.get("source")
        check_source(src, contract, key[0], ordinal, strict=strict)
        if src is not None:
            group = (path.parent, key[0])
            sig = {k: v for k, v in src.items() if k != "ordinal"}
            if sources.setdefault(group, sig) != sig:
                raise ValueError(f"Mixed behavior checkpoints or seeds in {path.parent}/{key[0]}")
        if st.get("decisions", 0) < 4:
            skipped.append(str(path))
            continue
        if raw.get("cf_scores") is None:
            raise ValueError(f"V5 expects counterfactual labels for all cached decisions: {path}")
        fam = st.get("family", "other")
        if families.setdefault(key, fam) != fam:
            raise ValueError(f"Scenario family mismatch on route {key}")
        index[key].append(path)
    prior = json.loads(Path(previous).read_text()) if previous is not None else None
    if prior and prior.get("contract") != contract:
        raise ValueError("Cannot inherit the split of an incompatible buffer")
    groups = assign_routes(families, seed, val_frac, previous=prior)
    ordered = {name: [p for key in keys for p in index[key]] for name, keys in groups.items()}
    manifest = dict(seed=seed, routes=groups, contract=contract, skipped=skipped,
                    by_family={k: dict(Counter(families[t] for t in v)) for k, v in groups.items()},
                    episodes={k: list(map(str, v)) for k, v in ordered.items()},
                    sources=[dict(directory=str(d), **s) for (d, town), s in sources.items()])
    return ordered, manifest


def validation_folds(episodes, seed):
    """Use two other held-out routes for adaptation. Score every validation route once."""
    groups = defaultdict(list)
    for episode in episodes:
        groups[route_key(episode.stats)].append(episode)
    keys = sorted(groups)
    if len(keys) < 3:
        raise ValueError("Two adaptation routes and an unseen validation query are required")
    rng = random.Random(seed)
    rng.shuffle(keys)
    for i in range(min(4, len(keys))):
        queries = keys[i::4]
        pool = [k for k in keys if k not in queries]
        supports = [rng.choice(groups[k]) for k in rng.sample(pool, 2)]
        yield supports, [groups[k] for k in queries]
