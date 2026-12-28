"""Frozen Town03 development panel shared with the World4Scorer study.

Run from the HR root with PYTHONPATH=. . All workers must use the same immutable
model label. Restart a worker with its original --first and --stride.
"""
import argparse
from collections import defaultdict
import fcntl
import json
from pathlib import Path
import random
import time
import xml.etree.ElementTree as ET

import numpy as np
import torch

from discorl import checkpoint
from discorl.config import settings
from discorl.environment import simulator
from discorl.panel import interleave, scenario_family
from discorl.planner import build_planner
from discorl.policy import Policy
from discorl.rollout import collect_eval, UnavailableScene
from discorl.study import pin


ROOT = Path("/root/autodl-fs/HR-discorl-dinodrift/eval_t03")


def panel(xml):
    seed = 94732
    rng = random.Random(seed)
    types = defaultdict(list)
    for r in ET.parse(xml).getroot().findall("route"):
        scenario = r.find("scenarios/scenario")
        if scenario is not None:
            types[scenario.get("type")].append(int(r.get("id")))
    for ids in types.values():
        rng.shuffle(ids)
    cases = []
    for rep in range(3):
        groups = defaultdict(list)
        for i, (name, ids) in enumerate(sorted(types.items())):
            family = scenario_family(name)
            if not ids or (rep == 2 and family == "none"):
                continue
            rid = ids.pop()
            dense = (rep + i) % 2 if rep < 2 else 1
            groups[family].append(dict(route=rid, traffic="dense" if dense else "standard",
                                       seed=seed * 3769 + rid, family=family, scenario=name))
        cases.extend(interleave(groups, rng))
    if len(cases) != 37 or len({c["route"] for c in cases}) != 37:
        raise ValueError("Expected 37 distinct Town03 cases")
    return dict(town="Town03", seed=seed, xml=checkpoint.digest(xml), cases=cases)


def validate(data, ix, case):
    if data["ix"] != ix or data["case"] != case:
        raise ValueError(f"Changed Town03 case {ix}")
    if "missing" in data:
        return
    row, trace = data["stats"], data["trace"]
    if row["town"] != "Town03" or any(row[k] != v for k, v in case.items()):
        raise ValueError(f"Unexpected route or seed for case {ix}")
    if row["actual"] != row["requested"] or row["actors_expected"] != row["actors"]:
        raise ValueError(f"Scenario replacement or actor shortfall on case {ix}")
    if (len(trace) != row["decisions"] or row["sampled_xy_noise"] != 0 or
            row["ticks"] != row["end_frame"] - row["start_frame"]):
        raise ValueError(f"Invalid greedy trace on case {ix}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("label")
    p.add_argument("port", type=int)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--weights", type=Path)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--stop", type=int, default=37)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--check", action="store_true")
    args, extra = p.parse_known_args()
    if args.stride < 1 or args.first < 0 or Path(args.label).name != args.label or args.label == "..":
        p.error("Invalid label or shard")
    path = args.root / args.label
    path.mkdir(parents=True, exist_ok=True)
    _, cfg = settings([*extra, "towns=[Town03]", "seed=94732", f"port={args.port}"])
    data = panel(cfg.train_envs[0].env_configs.route_file)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    planner = build_planner(cfg.agent[cfg.planner], cfg.device)
    policy = Policy(planner, cfg).to(cfg.device).eval()
    identity = checkpoint.identity(cfg)
    model, step = None, 0
    if args.weights:
        model = checkpoint.digest(args.weights)
        state = checkpoint.read(args.weights, identity)
        if model != checkpoint.digest(args.weights):
            raise ValueError("Checkpoint changed during restore. Use a snapshot.")
        if any(t["env_configs"]["carla_map"] == "Town03" for t in state["training"]["train_envs"]):
            raise ValueError("Town03 appeared in training")
        checkpoint.restore_policy(policy, state)
        step = state["step"]
        del state
    with (args.root / ".panel.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sha = pin(args.root / "panel.json", data)
        pin(path / "run.json", dict(identity=identity, panel=sha, model=model, step=step,
                                    native_modes=planner.modes, modes=policy.modes))
    params = policy.parameters_for_update()
    cases = data["cases"]
    needed = []
    for ix in range(args.first, min(args.stop, len(cases)), args.stride):
        out = path / f"{ix:03d}.json"
        if out.exists():
            validate(json.loads(out.read_text()), ix, cases[ix])
        else:
            needed.append(ix)
    print(args.label, len(needed), "pending of", len(cases), sha, flush=True)
    if args.check or not needed:
        return
    with simulator(cfg, planner, evaluation=True, panel=cases) as env:
        for ix in needed:
            case = cases[ix]
            out = path / f"{ix:03d}.json"
            print("begin", ix, case["route"], case["scenario"], case["traffic"], flush=True)
            t = time.monotonic()
            try:
                ep, trace = collect_eval(env, ix, policy, params, cfg)
            except UnavailableScene as exc:
                checkpoint.write_json(out, dict(ix=ix, case=case, missing=exc.info))
                print("skip", exc, flush=True)
                continue
            row = ep.stats
            elapsed = time.monotonic() - t
            record = dict(ix=ix, case=case, stats=row, trace=trace, seconds=elapsed)
            validate(record, ix, case)
            checkpoint.write_json(out, record)
            print(f"done {ix} {row['outcome']} rc={row['completion']:.3f} "
                  f"ticks={row['ticks']} seconds={elapsed:.1f}", flush=True)
            del ep


if __name__ == "__main__":
    main()
