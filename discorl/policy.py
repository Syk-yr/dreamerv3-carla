"""Planner-independent action distribution and the five Disco103 outputs."""
import math

import torch
from torch import nn
from torch.func import functional_call

from .core import utils
from .planner import Plans


def bounded_target(meta_logits, prior, temperature, cap):
    """Relative Disco preferences in utility units on the same candidate set.

    Only the frozen prior is detached. Detaching the target would break the
    meta-gradient through the learner's update. A flat rule preserves the prior.
    """
    anchor = prior.detach() / temperature
    center = (anchor.softmax(-1) * meta_logits).sum(-1, keepdim=True)
    shift = cap * torch.tanh((meta_logits - center) * temperature / cap)
    return anchor + shift / temperature


class Heads(nn.Module):
    def __init__(self, width, modes, temperature, cap):
        super().__init__()
        self.temperature = float(temperature)
        self.cap = float(cap)
        # Shared representation lets y/z targets influence the updated policy.
        self.shared = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.SiLU())
        self.delta = nn.Linear(128, 1, bias=False)
        nn.init.zeros_(self.delta.weight)
        self.y = nn.Linear(128, 600)
        self.z = nn.Linear(128, 600)
        self.aux = nn.Linear(128, modes)
        self.q = nn.Linear(128, 601)
        nn.init.zeros_(self.q.weight)
        nn.init.zeros_(self.q.bias)

    def forward(self, plans: Plans, acting=False):
        scene = self.shared(plans.scene.detach())
        features = self.shared(plans.candidates.detach()) + scene[:, None]
        raw = self.delta(features).squeeze(-1)
        residual = self.cap * torch.tanh((raw - raw.mean(-1, keepdim=True)) / self.cap)
        output = dict(logits=(plans.prior + residual) / self.temperature)
        if not acting:
            output.update(y=self.y(scene), z=self.z(features), q=self.q(features),
                          aux_pi=self.aux(features))
        return output


class Policy(nn.Module):
    """Draw a mode, then draw XY increments around that mode's trajectory.

    The controller uses XY only. Heading remains the planner's prediction.
    Store the actual sampled plan, never a realized ego path as a training action.
    """
    def __init__(self, planner, cfg):
        super().__init__()
        self.planner = planner
        self.heads = Heads(planner.width, planner.modes, cfg.temperature, cfg.residual_cap)
        self.register_buffer("std", torch.tensor(list(cfg.xy_std)) * math.sqrt(planner.interval / .5))
        self.eval()

    def parameters_for_update(self):
        return {name: p for name, p in self.named_parameters() if p.requires_grad}

    def forward(self, cache, acting=False):
        plans = self.planner(cache)
        plans.check(self.planner)
        return plans, self.heads(plans, acting)

    def run(self, params, cache, acting=False):
        return functional_call(self, params, (cache, acting))

    @torch.no_grad()
    def act(self, params, cache, greedy=False, generator=None):
        plans, out = self.run(params, cache, acting=True)
        logits = out["logits"]
        if len(logits) != 1:
            raise ValueError("Expected one decision per actor")
        if not (torch.isfinite(logits).all() and torch.isfinite(plans.means).all()):
            raise FloatingPointError("Non-finite proposal or policy logits")
        action = logits.argmax(-1) if greedy else torch.multinomial(logits.softmax(-1), 1, generator=generator)[:, 0]
        mean = utils.batch_lookup(plans.means, action)
        executed = mean.clone()
        if not greedy:
            noise = torch.randn(mean[..., :2].shape, device=mean.device, dtype=mean.dtype,
                                generator=generator) * self.std
            executed[..., :2] += noise.cumsum(-2)
        return action, executed, logits, plans

    def xy_log_prob(self, means, actions, executed, used_knots=None):
        # Conditional Gaussian in displacement increments. The triangular
        # map to absolute XY has a unit Jacobian. The observation is constant.
        error = executed.detach()[..., :2] - utils.batch_lookup(means, actions)[..., :2]
        inc = torch.diff(error, dim=-2, prepend=torch.zeros_like(error[..., :1, :]))
        terms = -.5 * (inc / self.std).square() - self.std.log() - .5 * math.log(2 * math.pi)
        if used_knots is not None:
            use = torch.arange(terms.shape[-2], device=terms.device) < used_knots[:, None]
            terms = torch.where(use[..., None], terms, 0.)
        return terms.sum((-2, -1))
