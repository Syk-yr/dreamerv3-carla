"""Reproducible planner comparisons with isolated checkpoints and matched HR episodes.

Run "python -m discorl.study prepare", then "train", "eval" and "report".
Use --root for a separate study. The single-policy HR entry point is unchanged.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import random
import subprocess
import sys
import time

import numpy as np
import torch

from . import checkpoint
from .config import ROOT, settings
from .core import utils
from .panel import arms, build_panel, exclusions, modes_for, schedule
from .planner import build_planner
from .policy import Policy


@contextmanager
def exclusive(root, *, wait=False):
    import fcntl
    root.mkdir(exist_ok=True, parents=True)
    with (root / ".study.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def pin(path, value):
    """Create once and reject conflicting resumes."""
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Study manifest changed: {path}. Choose a new study directory.")
    else:
        checkpoint.write_json(path, value)
    return checkpoint.digest(path)


def training_args(root, seed, mode, steps, planner, profile="legacy"):
    return ["--steps", str(steps), "--logdir", str(root / f"s{seed}" / mode),
            f"seed={seed}", f"mode={mode}", "traffic=mixed", f"planner={planner}", f"discorl={profile}"]


def load_arms(policy, root, cfg, plan):
    """Every variant overrides *all* trainable tensors on the immutable base model."""
    base = {k: v.detach().clone() for k, v in policy.parameters_for_update().items()}
    params = {"base": base, "repeat": base}
    identity = checkpoint.identity(cfg)
    manifest = dict(plan_sha256=checkpoint.digest(root / "plan.json"), identity=identity, models={})
    spec = checkpoint.training_spec(cfg)
    manifest["evaluation"] = {k: spec[k] for k in (
        "actors", "train_envs", "carla_quality", "carla_extra_args", "discount", "protocol")}
    if cfg.credit_profile == "maneuver":
        manifest["evaluation"]["calibrated"] = cfg.calibrated
    for seed in plan["seeds"]:
        for mode in modes_for(plan):
            label = f"s{seed}_{mode}"
            _, trained = settings(training_args(root, seed, mode, plan["steps"], plan["planner"], plan.get("profile", "legacy")))
            path = Path(trained.logdir) / "latest.pt"
            expected = dict(identity, mode=mode)
            sha = checkpoint.digest(path)
            state = checkpoint.read(path, expected)
            if (state["step"] != plan["steps"] or checkpoint.digest(path) != sha
                    or checkpoint.training_metadata(state) != checkpoint.training_spec(trained)):
                raise ValueError(f"Training data, update count or weights mismatch: {path}")
            weights = state["weights"]
            if weights.keys() != base.keys() or any(
                    w.shape != base[k].shape or w.dtype != base[k].dtype or not torch.isfinite(w).all()
                    for k, w in weights.items()):
                raise ValueError(f"Invalid policy tensors: {path}")
            params[label] = {k: w.to(cfg.device, copy=True) for k, w in weights.items()}
            manifest["models"][label] = dict(file=str(path.relative_to(root)), sha256=sha,
                                               step=state["step"], decisions=state["decisions"],
                                               ticks=state["ticks"])
            del state, weights
    return params, manifest


@torch.no_grad()
def shadow(policy, episode, params, comparisons=None):
    """Replay frozen baseline observations, not the future outcomes of other actions."""
    # Keep batch sizes small and report any change caused by batched recomputation.
    records = {label: [] for label in params if label != "repeat"}
    # Optional within-seed contrasts reuse the same forward passes. These
    # diagnostics never affect an action, the frozen weights, or group membership.
    comparisons = comparisons or {}
    needed = set(comparisons) | set(comparisons.values())
    if not needed <= records.keys():
        raise ValueError("A replay contrast refers to an unknown policy")
    contrasts = {label: [] for label in comparisons}
    for first in range(0, len(episode.actions), 16):
        sl = slice(first, min(len(episode.actions), first + 16))
        batch = {k: v[sl] for k, v in episode.cache.items()}
        base_action = episode.actions[sl]
        selected = episode.sampled[sl, :, :2]
        original = episode.means[sl, ..., :2]
        views = {}
        for label, results in records.items():
            plans, output = policy.run(params[label], batch, acting=True)
            logits = output["logits"]
            action = logits.argmax(-1)
            prediction = utils.batch_lookup(plans.means, action)[..., :2]
            chosen = utils.batch_lookup(plans.means, base_action)[..., :2]
            change = (prediction - selected).norm(dim=-1)
            p = episode.behavior[sl].log_softmax(-1)
            metrics = torch.stack([
                (action != base_action).float(),
                (plans.prior.argmax(-1) != base_action).float(),
                (plans.means[..., :2] - original).norm(dim=-1).mean((1, 2)),
                (chosen - selected).norm(dim=-1).mean(1), change.mean(1),
                change[:, 0], change[:, -1], (change.mean(1) > .5).float(),
                (p.exp() * (p - logits.log_softmax(-1))).sum(-1).clamp_min(0.)
            ], -1)
            results.append(metrics)
            if label in needed:
                views[label] = (action, plans.prior.argmax(-1), chosen, prediction)
        for label, ref in comparisons.items():
            a, prior, same, plan = views[label]
            b, other_prior, other_same, other_plan = views[ref]
            diff = (plan - other_plan).norm(dim=-1)
            contrasts[label].append(torch.stack([
                (a != b).float(), (prior != other_prior).float(), (a != prior).float(),
                (same - other_same).norm(dim=-1).mean(1), diff.mean(1), diff[:, 0]
            ], -1))
    fields = ("switch", "prior_switch", "all_xy_m", "same_slot_xy_m", "selected_xy_m",
              "first_xy_m", "last_xy_m", "above_50cm", "kl")
    output = {k: dict(zip(fields, torch.cat(v).mean(0).tolist())) for k, v in records.items()}
    extra = ("pair_switch", "pair_prior_switch", "residual_switch", "pair_same_slot_xy_m",
             "pair_selected_xy_m", "pair_first_xy_m")
    for label, parts in contrasts.items():
        output[label].update(pair_reference=comparisons[label], **dict(
            zip(extra, torch.cat(parts).mean(0).tolist())))
    return output


def check_row(row, case):
    if (any(row[k] != case[k] for k in ("route", "scenario", "seed", "traffic", "family"))
            or row["town"] != "Town13" or row["actual"] != row["requested"]
            or row["actors"] != row["actors_expected"] or row["ticks"] < 1
            or row["end_frame"] - row["start_frame"] != row["ticks"]
            or row["outcome"] == "running" or row["sampled_xy_noise"] != 0.):
        raise RuntimeError(f"Invalid held-out episode for {case}")


def record_path(root, ix, label):
    return root / "results" / f"{ix:03d}" / f"{label}.json"


def check_record(row, ix, case, label, run):
    if (row["ix"] != ix or row["case"] != case or row["label"] != label
            or row["manifest_sha256"] != run):
        raise ValueError(f"Mismatched record for {ix} {label}")
    check_row(row["stats"], case)


def unavailable(root, panel, run):
    omitted = {}
    for f in (root / "unavailable").glob("*.json"):
        record = json.loads(f.read_text())
        ix = record["ix"]
        if (not 0 <= ix < len(panel["cases"]) or record["manifest_sha256"] != run
                or record["case"] != panel["cases"][ix]
                or not record["reason"].startswith(("SceneActorSpawnError ", "EgoVehicleSpawnError "))):
            raise ValueError(f"Mismatched scene failure: {f}")
        if record_path(root, ix, record["label"]).exists():
            raise ValueError(f"Failed scene also has a score: {f}")
        omitted[ix] = record
    return omitted


def save_failure(root, run, ix, case, label, info):
    if not info["unavailable"].startswith(("SceneActorSpawnError ", "EgoVehicleSpawnError ")):
        raise ValueError("Only exhausted actor spawn failures may be omitted")
    if info["route"] != case["route"] or info["seed"] != case["seed"]:
        raise ValueError("Failure was not on the requested route")
    path = root / "unavailable" / f"{ix:03d}.json"
    path.parent.mkdir(exist_ok=True)
    record = dict(ix=ix, case=case, label=label, manifest_sha256=run, reason=info["unavailable"])
    pin(path, record)
    return record


def pending(root, panel, plan, run, count, indices=None):
    for ix, case, label in schedule(panel, plan["seeds"], modes_for(plan)):
        if ix >= count:
            break
        if indices is not None and ix not in indices:
            continue
        path = record_path(root, ix, label)
        if not path.exists():
            yield ix, case, label
            continue
        row = json.loads(path.read_text())
        check_record(row, ix, case, label, run)
        if checkpoint.digest(path.with_suffix(".trace.json")) != row["trace_sha256"]:
            raise ValueError(f"Mismatched trace for {ix} {label}")


def worker_cases(first, count, rank, workers):
    """Assign complete route blocks. Rank never changes the per-case RNG or arm order."""
    if not 0 <= first < count or not 0 <= rank < workers or workers > count - first:
        raise ValueError("Invalid route block or worker count")
    return range(first + rank, count, workers)


def available_steps(steps, omitted):
    """Recheck exclusions after every reset, including other traffic levels on that route."""
    for ix, case, label in steps:
        if all(r["case"]["route"] != case["route"] for r in omitted.values()):
            yield ix, case, label


def evaluate(root, panel, plan, count, hours, first=0, rank=0, workers=1, port=None, shadow_pairs=None):
    from .environment import simulator
    from .rollout import collect_eval, UnavailableScene
    stop = time.monotonic() + hours * 3600 if hours else None
    indices = worker_cases(first, count, rank, workers)
    options = [] if port is None else [f"port={port}"]
    _, cfg = settings(["eval", f"seed={panel['seed']}", "planner=" + plan["planner"],
                       "discorl=" + plan.get("profile", "legacy"), *options])
    if cfg.port + rank * 10 > 59535:
        raise ValueError("Invalid worker CARLA port")
    cfg.port += rank * 10
    if checkpoint.digest(cfg.train_envs[0].env_configs.route_file) != panel["xml_sha256"]:
        raise ValueError("Evaluation XML has changed")
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    if torch.device(cfg.device).type == "cuda":
        torch.cuda.set_device(torch.device(cfg.device).index or 0)
    planner = build_planner(cfg.agent[cfg.planner], cfg.device)
    policy = Policy(planner, cfg).to(cfg.device).eval()
    params, manifest = load_arms(policy, root, cfg, plan)
    with exclusive(root / '.model_manifest', wait=True):
        run = pin(root / 'models.json', manifest)
    omitted = unavailable(root, panel, run)
    remaining = list(pending(root, panel, plan, run, count, indices))
    todo = list(available_steps(remaining, omitted))
    if omitted:
        print('Unavailable route IDs', [r['case']['route'] for r in omitted.values()], flush=True)
    total = len(indices) * len(params)
    print(f"Study {root}  worker={rank} port={cfg.port}  {len(todo)}/{total} pending  run={run}", flush=True)
    if not todo:
        return
    with simulator(cfg, planner, evaluation=True, panel=panel["cases"]) as env:
        done = total - len(remaining)
        for ix, case, label in available_steps(todo, omitted):
            if stop and time.monotonic() >= stop:
                print("Time budget reached between episodes. Re-run to continue.", flush=True)
                return
            start = time.monotonic()
            path = record_path(root, ix, label)
            path.parent.mkdir(exist_ok=True, parents=True)
            print(f"start {ix} {label} route={case['route']} {case['traffic']}", flush=True)
            try:
                ep, trace = collect_eval(env, ix, policy, params[label], cfg)
            except UnavailableScene as exc:
                omitted[ix] = save_failure(root, run, ix, case, label, exc.info)
                print(f"Unavailable case {ix} route={case['route']}. No substitution. {exc}", flush=True)
                continue
            row = ep.stats
            check_row(row, case)
            replay = shadow(policy, ep, params, shadow_pairs) if label == "base" else None
            del ep
            if len(trace) != row["decisions"] or sum(t["ticks"] for t in trace) != row["ticks"]:
                raise ValueError("Incomplete trace")
            trace_path = path.with_suffix(".trace.json")
            checkpoint.write_json(trace_path, trace)
            elapsed = time.monotonic() - start
            record = dict(ix=ix, case=case, label=label, manifest_sha256=run, stats=row,
                          carla_port=cfg.port, worker=rank,
                          shadow=replay, seconds=elapsed, trace_sha256=checkpoint.digest(trace_path))
            checkpoint.write_json(path, record)
            done += 1
            print(f"done {done}/{total} case={ix} arm={label} ticks={row['ticks']} "
                  f"seconds={elapsed:.1f} vehicles={row['bg_vehicles']} "
                  f"multi={row['multi_ticks']} spawn={row['spawn_sha256'][:10]}", flush=True)


def run_evaluations(root, panel, plan, count, hours, first=0, workers=1, port=None):
    """Independent HR servers share a pinned model manifest and disjoint output files."""
    import multiprocessing as mp
    if workers == 1:
        return evaluate(root, panel, plan, count, hours, first, port=port)
    owners = {}
    for i in range(first, count):
        route = panel["cases"][i]["route"]
        if owners.setdefault(route, i % workers) != i % workers:
            raise ValueError("All traffic conditions on a route must share one worker")
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as pool:
        jobs = [pool.submit(evaluate, root, panel, plan, count, hours, first, i, workers, port)
                for i in range(workers)]
        for task in jobs:
            task.result()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "train", "eval", "report"])
    parser.add_argument("--root", default="/root/autodl-tmp/HR-discorl/paired")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1002, 2003], help="prepare only")
    parser.add_argument("--steps", type=int, help="prepare only, defaults to 12 for guided and 24 otherwise")
    parser.add_argument("--profile", choices=("credit", "maneuver", "aligned", "guided", "legacy"), default="legacy", help="prepare only")
    parser.add_argument("--include-aux", action="store_true", help="prepare only: add a labels-only control")
    parser.add_argument("--planner", default="world4scorer", help="prepare only")
    parser.add_argument("--exclude", help="prepare only: optional audit_routes JSON report")
    parser.add_argument("--omit", nargs="+", type=int, default=[], help="prepare only: route IDs")
    parser.add_argument("--limit", type=int, help="eval only: use a fixed prefix including any reserves")
    parser.add_argument("--hours", type=float, help="eval only: pause at an episode boundary")
    parser.add_argument("--workers", type=int, default=1, help="eval only: parallel HR servers")
    parser.add_argument("--start", type=int, default=0, help="eval only: first case index (zero-based)")
    parser.add_argument("--port", type=int, help="eval only: first CARLA port, spacing 10")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    if args.command == "report":
        from .report import report
        report(root)
        return
    with exclusive(root):
        if args.command == "prepare":
            if args.steps is None:
                args.steps = 12 if args.profile == "guided" else 24
            if args.steps < 1 or len(set(args.seeds)) != len(args.seeds) or not all(
                    0 <= s < 2**31 for s in args.seeds):
                parser.error("Use a positive step count and distinct valid training seeds")
            if args.include_aux and args.profile == "legacy":
                parser.error("Label-only control requires the credit or maneuver profile")
            _, cfg = settings(["eval", f"planner={args.planner}", f"discorl={args.profile}"])
            panel = build_panel(cfg.train_envs[0].env_configs.route_file, exclusions(args.exclude, args.omit))
            sha = pin(root / "panel.json", panel)
            plan = dict(steps=args.steps, seeds=args.seeds, planner=args.planner, panel_sha256=sha)
            if args.profile != "legacy":
                plan["profile"] = args.profile
            if args.include_aux:
                plan["include_aux"] = True
            pin(root / "plan.json", dict(**plan, arms=arms(args.seeds, modes_for(plan))))
            print(root, sha, Counter((c["stage"], c["traffic"]) for c in panel["cases"]))
            return
        plan = json.loads((root / "plan.json").read_text())
        panel = json.loads((root / "panel.json").read_text())
        if plan["panel_sha256"] != checkpoint.digest(root / "panel.json") or plan["arms"] != arms(plan["seeds"], modes_for(plan)):
            raise ValueError("Panel or treatment list changed")
        if args.command == "train":
            for seed in plan["seeds"]:
                for mode in modes_for(plan):
                    args_ = training_args(root, seed, mode, plan["steps"], plan["planner"], plan.get("profile", "legacy"))
                    subprocess.run([sys.executable, "-u", "train_discorl.py", *args_], cwd=ROOT, check=True)
        else:
            count = panel["primary_cases"] if args.limit is None else args.limit
            if not 0 < count <= len(panel["cases"]) or (args.hours is not None and args.hours <= 0):
                parser.error("Use a valid evaluation prefix and positive time budget")
            if not 0 <= args.start < count or not 1 <= args.workers <= count - args.start:
                parser.error("Need at least one distinct case per worker")
            if (args.port or 34200) + (args.workers - 1) * 10 > 59535:
                parser.error("CARLA port range exceeds available ports")
            run_evaluations(root, panel, plan, count, args.hours, args.start, args.workers, args.port)


if __name__ == "__main__":
    main()
