"""Collect a reusable multi-town real CARLA episode buffer for GPU batched DiscoRL meta-training."""
import argparse
from contextlib import contextmanager
import fcntl
import os
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .buffer import cache_contract
from .checkpoint import digest, identity, read, restore_policy, write_json
from .config import settings
from .environment import simulator
from .planner import build_planner
from .policy import Policy
from .rollout import collect


def compress_episode(ep):
    """Store compact CPU tensors (fp16 for large feature caches) for fast GPU batched replay."""
    cache = {}
    for k, v in ep.cache.items():
        t = v.detach().cpu()
        # Quantize high-dimensional activations only. Keep motion, slot identities,
        # recurrent control, route geometry and CLIV/CF targets at source precision.
        if t.is_floating_point() and t.numel() > 256 and k not in (
                "reference", "prior_poses", "route", "continuity") and not k.startswith("cliv_"):
            t = t.half()
            if not torch.isfinite(t).all():
                raise FloatingPointError(f"Cache overflow after quantizing {k}")
        cache[k] = t
    return dict(
        cache=cache,
        actions=ep.actions.detach().cpu(),
        sampled=ep.sampled.detach().cpu(),
        behavior=ep.behavior.detach().cpu(),
        means=ep.means.detach().cpu(),
        rewards=ep.rewards.detach().cpu(),
        terminal=ep.terminal.detach().cpu(),
        discounts=ep.discounts.detach().cpu(),
        used_knots=ep.used_knots.detach().cpu() if ep.used_knots is not None else None,
        safe_speed=ep.safe_speed.detach().cpu() if ep.safe_speed is not None else None,
        occupancy=ep.occupancy.detach().cpu() if ep.occupancy is not None else None,
        cf_scores=ep.cf_scores.detach().cpu() if ep.cf_scores is not None else None,
        stats=ep.stats,
    )


@contextmanager
def claim(path):
    with path.open("a+") as file:
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


def check_destination(directory, town, source):
    # All ports in one town write the same seed, base, rule and policy.
    manifest = directory / f"{town}.json"
    with claim(directory / f".{town}.lock"):
        if manifest.exists():
            if json.loads(manifest.read_text()) != source:
                raise ValueError(f"Refusing a different behavior policy in {directory}/{town}")
        elif any(directory.glob(f"ep_{town}_*.pt")):
            raise ValueError("Unversioned episodes already exist. Use a new output directory")
        else:
            write_json(manifest, source)


def main():
    p = argparse.ArgumentParser(description="Collect real CARLA episodes for batched offline DiscoRL meta-training.")
    p.add_argument("--out", required=True, help="Output directory for .pt episodes")
    p.add_argument("--town", required=True, choices=["Town12", "Town15"])
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--start", type=int, default=0, help="First episode ordinal")
    p.add_argument("--count", type=int, default=20, help="Number of episodes to collect")
    p.add_argument("--stride", type=int, default=1, help="Ordinal stride across parallel workers")
    p.add_argument("--seed", type=int, default=1002)
    p.add_argument("--planner", default="world4scorer")
    p.add_argument("--discorl-cfg", default="v4")
    p.add_argument("--weights", help="Frozen policy checkpoint for on-policy refresh")
    p.add_argument("--rule-from", help="Training rule used to produce --weights")
    p.add_argument("--override", action="append", default=[], metavar="KEY=VALUE")
    args = p.parse_args()
    if args.count < 1 or args.stride < 1 or args.start < 0:
        p.error("Expect a non-negative start and positive count and stride")
    if args.rule_from and not args.weights:
        p.error("A rule alone does not change an untrained behavior policy. Supply --weights")

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    _, cfg = settings([
        "train", f"planner={args.planner}", f"discorl={args.discorl_cfg}", "mode=frozen",
        f"towns=[{args.town}]", f"port={args.port}", f"seed={args.seed}",
        "traffic=mixed", *args.override,
        *([f"rule_from={args.rule_from}"] if args.rule_from else []),
    ])
    # Worker assignment must not change initial heads. collect() seeds exploration by scene.
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(2)

    planner = build_planner(cfg.agent[cfg.planner], cfg.device)
    policy = Policy(planner, cfg).to(cfg.device).eval()
    spec = identity(cfg)
    source = dict(contract=cache_contract(cfg), seed=cfg.seed, town=args.town,
                  sampler=cfg.sampler, traffic=cfg.traffic, split=cfg.route_split,
                  support_episodes=cfg.support_episodes, rule_sha256=spec["rule_sha256"],
                  route_sha256=digest(cfg.train_envs[0].env_configs.route_file),
                  weights_sha256=None, step=0)
    if args.weights:
        before = digest(args.weights)
        payload = read(args.weights, spec)
        if before != digest(args.weights):
            raise RuntimeError("Behavior checkpoint changed during restore")
        restore_policy(policy, payload)
        source.update(step=int(payload["step"]), weights_sha256=before)
        del payload
    check_destination(out_dir, args.town, source)
    params = policy.parameters_for_update()
    collected = 0
    with simulator(cfg, planner, 0, evaluation=False) as env:
        for i in range(args.count):
            ordinal = args.start + i * args.stride
            path = out_dir / f"ep_{args.town}_{ordinal:04d}.pt"
            with claim(path.with_suffix(".lock")):
                if path.exists():
                    old = torch.load(path, map_location="cpu", weights_only=False)
                    if old.get("source") != dict(source, ordinal=ordinal):
                        raise ValueError(f"Incompatible existing episode {path}")
                    collected += 1
                    del old
                    continue
                t0 = time.monotonic()
                for _ in range(3):
                    ep = collect(env, ordinal, policy, params, cfg, greedy=False)
                    if ep is not None:
                        break
                if ep is None:
                    print(f"[skip] {args.town} ordinal={ordinal} failed 3x", flush=True)
                    continue
                if (ep.stats["town"] != args.town or ep.stats["actors"] != ep.stats["actors_expected"]
                        or ep.stats["end_frame"] - ep.stats["start_frame"] != ep.stats["ticks"]):
                    raise ValueError("Incomplete actor set, wrong town or lost CARLA ticks")
                payload = compress_episode(ep)
                payload["source"] = dict(source, ordinal=ordinal)
                tmp = path.with_suffix(".pt.tmp")
                torch.save(payload, tmp)
                os.replace(tmp, path)
                del payload
            collected += 1
            st = ep.stats
            print(
                f"[{collected}/{args.count}] {args.town} ord={ordinal} route={st['route']} "
                f"{st['scenario']} {st['outcome']} rc={st['completion']:.2f} "
                f"dec={st['decisions']} ret={st['raw_return']:.1f} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )
            del ep
    if collected != args.count:
        raise RuntimeError(f"Missing {args.count - collected} episodes. Rerun this worker to resume")
    print(f"DONE {args.town} start={args.start}: {collected}/{args.count} episodes in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
