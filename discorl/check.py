"""No CARLA, no files written. Real planner and rule, synthetic transitions."""
import torch

from .learner import Learner
from .rollout import Episode


@torch.no_grad()
def sample_episode(policy, params, cache, ordinal, terminal=True):
    plans, output = policy.run(params, cache)
    logits = output["logits"][:-1]
    means = plans.means[:-1]
    actions = torch.multinomial(logits.softmax(-1), 1).squeeze(-1)
    selected = means[torch.arange(len(actions), device=actions.device), actions].clone()
    selected[..., :2] += (torch.randn_like(selected[..., :2]) * policy.std).cumsum(-2)
    n = len(actions)
    rewards = torch.linspace(.3, -.4, n, device=logits.device)
    rewards[-1] = -1. if terminal else .75
    end = torch.zeros(n, dtype=torch.bool, device=logits.device)
    end[-1] = terminal
    episode = Episode(cache, actions, selected, logits, means, rewards, end,
                   torch.full_like(rewards, .997 ** 5),
                   dict(town="synthetic", route=ordinal, ticks=n * 5, decisions=n))
    if policy.expanded or getattr(policy, "signed", False):
        episode.safe_speed = torch.linspace(8., 0., n, device=logits.device)
    if policy.expanded:
        episode.occupancy = (cache["patches"][:-1, :, 0] > 1.).float()
    if getattr(policy, "v3", False):
        episode.cf_scores = torch.linspace(-1.0, 1.2, logits.shape[-1], device=logits.device)[None].expand_as(logits).clone()
    return episode


def probe_meta_xy(learner, cache):
    """A fast XY-only objective excludes the selector and all auxiliary heads."""
    policy = learner.policy
    params = policy.parameters_for_update()
    example = sample_episode(policy, params, cache, 0)
    fast, _, _, _ = learner.inner_update(params, learner.rule_state, learner.inner_state, example)
    plans, _ = policy.run(fast, cache)
    objective = plans.means[..., :2].square().mean()
    gradient, = torch.autograd.grad(objective, learner.rule.meta_net.pi_head.weight, allow_unused=True)
    if gradient is None or not torch.isfinite(gradient).all() or gradient.norm().item() == 0.:
        raise AssertionError("No Disco103 pi target gradient through the updated XY generator")
    return gradient.norm().item()


def check(policy, cfg):
    learner = Learner(policy, cfg)
    factory = getattr(policy.planner, "example_cache", None)
    if factory is None:
        raise ValueError("Optional check command requires planner.example_cache(batch_size)")
    with torch.no_grad():
        cache = factory(4)
        before, _ = policy(cache)
        torch.testing.assert_close(before.means, before.reference)
    result = learner.cycle(lambda i, p: sample_episode(policy, p, factory(4), i, i % 2 == 0))
    with torch.no_grad():
        after, _ = policy(cache)
        torch.testing.assert_close(after.reference, before.reference)
        result["probe_xy_change"] = (after.means[..., :2] - before.means[..., :2]).abs().max().item()
    if result["probe_xy_change"] <= 0 or result["planner_update"] <= 0:
        raise AssertionError("Planner did not move")
    if learner.meta and (result["meta_grad"] <= 0 or result["meta_update"] <= 0):
        raise AssertionError("Disco103 did not receive a meta-gradient")
    if learner.meta:
        result["meta_xy_probe_grad"] = probe_meta_xy(learner, cache)
    if getattr(cfg, "planner", None) == "dinodrift":
        if result["rho_error"] >= 1e-4 or result["generator_update"] <= 0:
            raise AssertionError("DinoDrift replay or generator check failed")
        if learner.meta and result["meta_connected"] != result["meta_tensors"]:
            raise AssertionError("Some meta parameters have no gradient path")
        if policy.std.is_cuda:
            result["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
            result["peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 2**20
            if result["peak_reserved_mib"] >= 6 * 1024:
                raise AssertionError("DiscoRL check exceeded the 6 GiB allocator budget")
    return result
