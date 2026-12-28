"""HR server lifecycle, episode scheduling and independent evaluation outputs."""
from collections import Counter
import math
import xml.etree.ElementTree as ET
from datetime import datetime
import time

from . import checkpoint
from .environment import simulator
from .learner import Learner
from .rollout import UnavailableScene, collect, collect_eval


def town_schedule(cfg):
    """Interleave blocks in proportion to the square root of the catalog sizes."""
    if cfg.sampler == "uniform" or len(cfg.towns) == 1:
        return list(range(len(cfg.towns)))
    sizes = [len(ET.parse(s.env_configs.route_file).getroot().findall("route"))
             for s in cfg.train_envs]
    if min(sizes) == 0:
        raise ValueError("Empty HR training catalog")
    weights = [max(1, round(math.sqrt(n / min(sizes)))) for n in sizes]
    debt = [0] * len(weights)
    order = []
    total = sum(weights)
    for _ in range(total):
        debt = [a + b for a, b in zip(debt, weights)]
        i = max(range(len(weights)), key=debt.__getitem__)
        order.append(i)
        debt[i] -= total
    return order


def local_episode(ordinal, span, schedule):
    block, offset = divmod(ordinal, span)
    epochs, slot = divmod(block, len(schedule))
    index = schedule[slot]
    visited = epochs * schedule.count(index) + schedule[:slot].count(index)
    return visited * span + offset


def train(policy, cfg):
    with checkpoint.training_directory(cfg) as (path, spec):
        learner = Learner(policy, cfg)
        latest = path / "latest.pt"
        if latest.exists():
            checkpoint.resume(latest, learner, spec)
        print(f"DiscoRL {cfg.mode}  {path}  starting at cycle {learner.step}/{cfg.steps}", flush=True)
        schedule = town_schedule(cfg)
        while learner.step < cfg.steps:
            block = learner.step // cfg.town_cycles
            index = schedule[block % len(schedule)]
            # Consecutive blocks on the same map share their owned server.
            end = cfg.steps if len(cfg.towns) == 1 else min(cfg.steps, (block + 1) * cfg.town_cycles)
            while end < cfg.steps and schedule[(end // cfg.town_cycles) % len(schedule)] == index:
                end = min(cfg.steps, end + cfg.town_cycles)
            with simulator(cfg, policy.planner, index) as env:
                def get_episode(ordinal, params):
                    # Number each town's episodes independently for cycle-accurate resume.
                    span = cfg.town_cycles * (cfg.support_episodes + 1)
                    local = local_episode(ordinal, span, schedule)
                    for _ in range(3):
                        episode = collect(env, local, policy, params, cfg)
                        if episode is not None:
                            row = episode.stats
                            role = "query" if (ordinal + 1) % (cfg.support_episodes + 1) == 0 else "support"
                            print(f"{role} {row['town']} route={row['route']} {row['outcome']} "
                                  f"ticks={row['ticks']} completion={row['completion']:.3f} "
                                  f"return={row['raw_return']:.2f}", flush=True)
                            return episode
                        print(f"Discarded incomplete episode {ordinal}. Restarting from reset.", flush=True)
                    raise RuntimeError("Lost three consecutive HR episodes")

                while learner.step < end:
                    start = time.monotonic()
                    result = learner.cycle(get_episode)
                    result["seconds"] = time.monotonic() - start
                    if learner.step % cfg.save_every == 0 or learner.step == end:
                        checkpoint.save(latest, learner, spec)
                        if ((learner.step in cfg.snapshot_steps) if "snapshot_steps" in cfg else
                                (cfg.credit_profile != "legacy" and learner.step % 12 == 0)):
                            # latest.pt is replaced atomically. A hard link preserves
                            # the exact cycle for independent development evaluation.
                            snapshot = path / f"step_{learner.step:07d}.pt"
                            if not snapshot.exists():
                                try:
                                    snapshot.hardlink_to(latest)
                                except OSError:
                                    # Shared filesystems can disallow hardlinks.
                                    import shutil
                                    temporary = snapshot.with_suffix(".tmp")
                                    shutil.copyfile(latest, temporary)
                                    temporary.replace(snapshot)
                    checkpoint.write_json(path / "cycles" / f"{learner.step:07d}.json", result)
                    print(f"cycle {learner.step}/{cfg.steps} {cfg.towns[index]}  "
                          f"decisions={learner.decisions} ticks={learner.ticks} "
                          f"generator_update={result['planner_update']:.4g} "
                          f"meta_update={result.get('meta_update', 0.):.4g} "
                          f"query={result['episodes'][-1]['outcome']} "
                          f"seconds={result['seconds']:.1f}", flush=True)


def summarize(rows):
    if not rows:
        return dict(episodes=0, outcomes={}, success=None, completion=None, mean_return=None,
                    distance_km=0., collisions_per_100km=None, actor_shortfalls=0)
    outcomes = Counter(row["outcome"] for row in rows)
    km = sum(row["distance_m"] for row in rows) / 1000.
    return dict(episodes=len(rows), outcomes=dict(outcomes),
                success=outcomes["completed"] / len(rows),
                completion=sum(row["completion"] for row in rows) / len(rows),
                mean_return=sum(row["raw_return"] for row in rows) / len(rows),
                distance_km=km,
                collisions_per_100km=100. * outcomes["collision"] / km if km > 0. else None,
                actor_shortfalls=sum(r["actors"] < r["actors_expected"] for r in rows))


def evaluate(policy, cfg, baseline):
    root = checkpoint.run_directory(cfg)
    model_id, trained_with = "baseline", None
    expected = checkpoint.identity(cfg)
    if not baseline:
        state = checkpoint.read(root / "latest.pt", expected)
        checkpoint.restore_policy(policy, state)
        model_id = f"cycle_{state['step']:07d}"
        trained_with = checkpoint.training_metadata(state)
        del state
    path = root / "evaluation" / model_id / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    path.mkdir(parents=True, exist_ok=False)
    print(f"HR validation {model_id}  {path}", flush=True)
    split = cfg.train_envs[0].env_configs.route_file
    spec = checkpoint.training_spec(cfg)
    environment = {k: spec[k] for k in ("actors", "train_envs", "carla_quality", "carla_extra_args",
                                        "traffic", "protocol")}
    if cfg.credit_profile == "maneuver":
        environment["calibrated"] = cfg.calibrated
    checkpoint.write_json(path / "run.json", dict(
        identity=expected, weights=model_id, trained_with=trained_with, seed=cfg.seed,
        requested=cfg.episodes, route_sha256=checkpoint.digest(split), environment=environment))
    params = policy.parameters_for_update()
    size = len(ET.parse(split).getroot().findall("route"))
    count = cfg.episodes or size
    if not 0 < count <= size:
        raise ValueError("Requested more episodes than distinct validation routes")
    results, skipped = [], []
    with simulator(cfg, policy.planner, evaluation=True) as env:
        for ordinal in range(count):
            try:
                ep, trace = collect_eval(env, ordinal, policy, params, cfg)
            except UnavailableScene as exc:
                # Advance the fixed catalog position. Never fill a gap with another route.
                skipped.append(dict(ordinal=ordinal, **exc.info))
                checkpoint.write_json(path / "unavailable.json", skipped)
                print(f"{ordinal+1}/{count} route={exc.info['route']} unavailable. {exc}", flush=True)
                continue
            row = ep.stats
            if size != row["tasks"]:
                raise ValueError("HR validation task count differs from the fixed route catalog")
            results.append(row)
            checkpoint.write_json(path / f"route_{row['route']}.json", dict(stats=row, trace=trace))
            print(f"{ordinal+1}/{count} route={row['route']} {row['scenario']} "
                  f"{row['outcome']} completion={row['completion']:.3f}", flush=True)
    summary = dict(model=model_id, requested=count, skipped=[r["route"] for r in skipped],
                   scored_routes=[r["route"] for r in results], **summarize(results))
    print(summary, flush=True)
    summary["by_scenario"] = {
        name: summarize([row for row in results if row["scenario"] == name])
        for name in sorted({row["scenario"] for row in results})
    }
    checkpoint.write_json(path / "summary.json", summary)
    return summary
