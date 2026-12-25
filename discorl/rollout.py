"""Fresh variable-length HR episodes. No padding, replay, or cross-reset bootstrap."""
from dataclasses import dataclass
import math

import torch

from .core import utils
from .planner import Cache


@dataclass
class Episode:
    cache: Cache                 # [T+1, ...], includes the true final observation
    actions: torch.Tensor        # [T]
    sampled: torch.Tensor        # [T,H,3], input to the controller
    behavior: torch.Tensor       # [T,K], actual collection logits
    means: torch.Tensor          # [T,K,H,3] for action-identity checks
    rewards: torch.Tensor        # [T], discounted within each action
    terminal: torch.Tensor       # [T], truncations remain non-terminal
    discounts: torch.Tensor      # [T], gamma**actual_ticks
    stats: dict
    used_knots: torch.Tensor | None = None  # number of influential increments per decision

    def validate(self):
        t = len(self.rewards)
        if t == 0 or self.rewards.ndim != 1 or self.terminal[:-1].any():
            raise ValueError("Expected a single non-empty episode")
        if (any(len(x) != t + 1 for x in self.cache.values())
                or any(len(x) != t for x in (self.actions, self.sampled, self.behavior,
                                              self.means, self.terminal, self.discounts))):
            raise ValueError("Inconsistent T transitions and T+1 observations")
        if self.used_knots is not None and (self.used_knots.shape != (t,) or
                not ((1 <= self.used_knots) & (self.used_knots <= self.sampled.shape[1])).all()):
            raise ValueError("Invalid controller-dependent plan prefix")
        if not (torch.isfinite(self.rewards).all() and torch.isfinite(self.sampled).all()
                and torch.isfinite(self.behavior).all() and (self.discounts > 0).all()
                and (self.discounts <= 1.).all()):
            raise ValueError("Invalid reward, action, behavior or discount")

    def check_policy(self, plans, outputs):
        # Updating a moving candidate slot with an old transition is invalid.
        torch.testing.assert_close(plans.means[:-1].detach(), self.means, atol=1e-4, rtol=1e-4,
                                   msg="Proposal drift between collection and update")
        torch.testing.assert_close(outputs["logits"][:-1].detach().log_softmax(-1),
                                   self.behavior.log_softmax(-1), atol=5e-4, rtol=1e-4,
                                   msg="Behavior distribution changed before update")


class UnavailableScene(RuntimeError):
    """A panel reset failed to create the requested scenario before any action."""
    def __init__(self, info):
        super().__init__(info["unavailable"])
        self.info = info


class LostEpisode(RuntimeError):
    """A simulator fault prevented recording a complete action interval."""


def collect_eval(env, ordinal, policy, params, cfg):
    """Retry the whole case after a lost frame. Never reuse partial control traces."""
    for attempt in range(3):
        trace = []
        try:
            episode = collect(env, ordinal, policy, params, cfg, greedy=True, trace=trace)
            return episode, trace
        except LostEpisode:
            if attempt == 2:
                raise
            print(f"Discarding incomplete evaluation case {ordinal}. "
                  f"Retrying the same route ({attempt + 1}/2).", flush=True)


@torch.no_grad()
def collect(env, ordinal, policy, params, cfg, *, greedy=False, trace=None):
    """Collect exactly one completed episode. Drop the entire episode on a lost tick."""
    frame = env.reset(global_step=ordinal)()
    if "unavailable" in frame:
        raise UnavailableScene(frame)
    stats = dict(frame["episode"], start_frame=frame["frame"], ticks=0, raw_return=0.,
                 min_ttc=99., distance_m=0., reward_terms={})
    generator = torch.Generator(device=policy.std.device)
    # Keep later exploration paired even if another agent ended the prior episode early.
    generator.manual_seed(int(stats["seed"]) * 1000003 + int(stats["route"]))
    caches, actions, samples, behavior, means = [], [], [], [], []
    rewards, terminals, discounts, flips, shifts, entropy = [], [], [], [], [], []
    peak, noise, tracking, used, brake_ticks = [], [], [], [], 0
    while True:
        cache = policy.planner.encode(frame)
        action, sample, logits, plans = policy.act(params, cache, greedy, generator)
        trajectory = sample[0].cpu().numpy()
        transition = env.step_train(trajectory, ordinal)()
        if transition is None:
            if greedy:
                raise LostEpisode("Lost a frame during evaluation. No partial score recorded.")
            return None
        next_frame, reward, done, info = transition
        if next_frame["frame"] != frame["frame"] + info["ticks"]:
            raise RuntimeError("Non-contiguous observations")
        if not math.isfinite(reward):
            raise FloatingPointError("Non-finite HR reward")
        used.append(info["used_knots"])
        selected = utils.batch_lookup(plans.means, action)
        noise.append((sample[..., :2] - selected[..., :2]).norm(dim=-1).mean())
        peak.append(logits.softmax(-1).amax(-1))
        brake_ticks += sum(control[2] > .05 for control in info["controls"])
        if info["full_interval"]:
            # The first knot, unlike the rest of the plan, has a matching observed pose.
            x, y, yaw = frame["pose"]
            dx, dy = next_frame["pose"][:2] - [x, y]
            c, s = math.cos(yaw), math.sin(yaw)
            tracking.append(math.hypot(c * dx + s * dy - trajectory[0, 0],
                                       c * dy - s * dx - trajectory[0, 1]))
        if trace is not None:
            trace.append(dict(frame=frame["frame"], pose=frame["pose"].tolist(),
                              selected=int(action.item()), prior_best=int(plans.prior.argmax().item()),
                              top1_prob=float(peak[-1].item()), plan=trajectory.tolist(),
                              next_pose=next_frame["pose"].tolist(), ticks=info["ticks"],
                              controls=info["controls"], min_ttc=info["ttc"],
                              used_knots=info["used_knots"], multi_ticks=info["traffic_stats"]["multi_ticks"],
                              reward=info["raw"], outcome=info["outcome"]))
        caches.append(cache)
        actions.append(action)
        samples.append(sample)
        behavior.append(logits)
        means.append(plans.means)
        rewards.append(float(reward) * cfg.reward_scale)
        terminals.append(info["terminal"])
        discounts.append(cfg.discount ** info["ticks"])
        flips.append((logits.argmax(-1) != plans.prior.argmax(-1)).float())
        shifts.append((plans.means[..., :2] - plans.reference[..., :2]).norm(dim=-1).mean())
        entropy.append(utils.entropy(logits))
        stats["ticks"] += info["ticks"]
        stats["distance_m"] += info["distance_m"]
        stats["raw_return"] += info["raw"]
        stats["min_ttc"] = min(stats["min_ttc"], info["ttc"])
        for name, value in info["terms"].items():
            stats["reward_terms"][name] = stats["reward_terms"].get(name, 0.) + value
        frame = next_frame
        if done:
            break
    caches.append(policy.planner.encode(frame))
    stats.update(info["traffic_stats"])
    stats.update(end_frame=frame["frame"], decisions=len(rewards), completion=info["completion"],
                 outcome=info["outcome"], terminal=info["terminal"], timeout=info["timeout"],
                 residual_flip_rate=torch.cat(flips).mean().item(),
                 mean_xy_shift=torch.stack(shifts).mean().item(),
                 top1_prob=torch.cat(peak).mean().item(), mean_used_knots=sum(used) / len(used),
                 sampled_xy_noise=torch.stack(noise).mean().item(),
                 brake_fraction=brake_ticks / stats["ticks"],
                 tracking_error_m=sum(tracking) / len(tracking) if tracking else None,
                 entropy=torch.cat(entropy).mean().item())
    episode = Episode(
        {k: torch.cat([c[k] for c in caches]) for k in caches[0]},
        torch.cat(actions), torch.cat(samples), torch.cat(behavior), torch.cat(means),
        logits.new_tensor(rewards), logits.new_tensor(terminals, dtype=torch.bool),
        logits.new_tensor(discounts), stats, actions[0].new_tensor(used))
    episode.validate()
    return episode
