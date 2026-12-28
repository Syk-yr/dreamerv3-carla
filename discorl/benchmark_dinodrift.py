"""Profile a resident DinoDrift-HR policy. Includes real perception but no CARLA or disk I/O."""
import json
import statistics
import time

import torch

from .config import settings
from .planner import build_planner
from .policy import Policy


def latency_ms(run, n=30):
    for _ in range(4):
        run()
    elapsed = []
    torch.cuda.synchronize()
    for _ in range(n):
        t0 = time.perf_counter()
        run()
        torch.cuda.synchronize()
        elapsed.append((time.perf_counter() - t0) * 1000.)
    return {"median": statistics.median(elapsed), "p95": sorted(elapsed)[int(.95 * n)], "n": n}


def main():
    import sys
    _, cfg = settings(["check", "planner=dinodrift", "discorl=v5_dinodrift", *sys.argv[1:]])
    torch.manual_seed(1002)
    torch.cuda.set_device(cfg.device)
    torch.cuda.reset_peak_memory_stats()
    planner = build_planner(cfg.agent[cfg.planner], cfg.device)
    policy = Policy(planner, cfg).to(cfg.device).eval()
    image = torch.randn(1, 4, 3, 672, 1148, device=cfg.device)
    status = image.new_zeros(1, 13)
    status[:, [3, 8, 11]] = status.new_tensor([4., 1., 20.])
    route = image.new_zeros(1, 32, 2)
    route[..., 0] = torch.arange(32, device=cfg.device)
    controls = [[.17, -.04, 0.]] * 5

    def encode():
        return planner.encode_inputs(image, status, route, route[..., 0] < 31, prev_controls=controls)

    cache = encode()
    batch = {k: v.repeat((100,) + (1,) * (v.ndim - 1)) for k, v in cache.items()}
    with torch.no_grad():
        before = policy(cache)
        online = latency_ms(lambda: policy(encode(), acting=True))
        after = policy(cache)
    for i, j in [(before[0].means, after[0].means), (before[1]["logits"], after[1]["logits"])]:
        torch.testing.assert_close(i, j, atol=1e-6, rtol=0.)
    # Keep autograd on for a realistic replay forward. No backward is included.
    replay = latency_ms(lambda: planner(batch))
    full = latency_ms(lambda: policy(batch))
    stats = dict(modes=policy.modes, scope=cfg.agent[cfg.planner].kwargs.tune_scope,
                 cliv_horizon=cfg.agent[cfg.planner].kwargs.cliv_horizon,
                 online_preprocessed_ms=online, planner_replay_100_ms=replay, policy_replay_100_ms=full,
                 cache_bytes=sum(v.numel() * v.element_size() for v in cache.values()),
                 generator_params=sum(p.numel() for p in planner.model.planner.generator.parameters() if p.requires_grad),
                 trainable_params=sum(p.numel() for p in policy.parameters_for_update().values()),
                 peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                 peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    print(json.dumps(stats, sort_keys=True))


if __name__ == "__main__":
    main()
