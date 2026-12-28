"""Collect a reusable multi-town real CARLA episode buffer for GPU batched DiscoRL meta-training."""
import argparse
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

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
        if t.is_floating_point() and t.numel() > 256:
            t = t.half()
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


def main():
    p = argparse.ArgumentParser(description="Collect real CARLA episodes for batched offline DiscoRL meta-training.")
    p.add_argument("--out", required=True, help="Output directory for .pt episodes")
    p.add_argument("--town", required=True, choices=["Town12", "Town15"])
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--start", type=int, default=0, help="First episode ordinal")
    p.add_argument("--count", type=int, default=20, help="Number of episodes to collect")
    p.add_argument("--stride", type=int, default=1, help="Ordinal stride across parallel workers")
    p.add_argument("--seed", type=int, default=1002)
    args = p.parse_args()

    out_dir = Path(args.out).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    _, cfg = settings([
        "train", "discorl=v4", "mode=frozen",
        f"towns=[{args.town}]", f"port={args.port}", f"seed={args.seed}",
        "traffic=mixed",
    ])
    random.seed(cfg.seed + args.start)
    np.random.seed(cfg.seed + args.start)
    torch.manual_seed(cfg.seed + args.start)
    torch.set_num_threads(2)

    planner = build_planner(cfg.agent[cfg.planner], cfg.device)
    policy = Policy(planner, cfg).to(cfg.device).eval()
    params = policy.parameters_for_update()

    collected = 0
    with simulator(cfg, planner, 0, evaluation=False) as env:
        for i in range(args.count):
            ordinal = args.start + i * args.stride
            path = out_dir / f"ep_{args.town}_{ordinal:04d}.pt"
            if path.exists():
                collected += 1
                continue
            t0 = time.monotonic()
            ep = None
            for _ in range(3):
                ep = collect(env, ordinal, policy, params, cfg, greedy=False)
                if ep is not None:
                    break
            if ep is None:
                print(f"[skip] {args.town} ordinal={ordinal} failed 3x", flush=True)
                continue
            payload = compress_episode(ep)
            tmp = path.with_suffix(".pt.tmp")
            torch.save(payload, tmp)
            os.replace(tmp, path)
            collected += 1
            st = ep.stats
            print(
                f"[{collected}/{args.count}] {args.town} ord={ordinal} route={st['route']} "
                f"{st['scenario']} {st['outcome']} rc={st['completion']:.2f} "
                f"dec={st['decisions']} ret={st['raw_return']:.1f} ({time.monotonic()-t0:.1f}s)",
                flush=True,
            )
            del ep
    print(f"DONE {args.town} start={args.start}: {collected}/{args.count} episodes in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
