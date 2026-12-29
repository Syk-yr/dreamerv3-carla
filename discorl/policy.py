"""Planner-independent action distribution and the five Disco103 outputs."""
import math

import torch
from torch import nn
from torch.func import functional_call

from . import credit, maneuvers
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
    def __init__(self, width, modes, temperature, cap, *, interval=.5, signed=False, patch_width=0,
                 joint=False, guided=False, v3=False, v5_general=False, world_width=0, detach_candidates=True):
        super().__init__()
        self.guided = guided
        self.v5_general = bool(v5_general)
        self.world_width = int(world_width) if self.v5_general else 0
        self.detach_candidates = bool(detach_candidates)
        self.temperature = float(temperature)
        self.cap = float(cap)
        self.interval, self.signed = float(interval), signed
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
        self.expansion = (maneuvers.Maneuvers(patch_width, joint, v3=v3, v5_general=self.v5_general)
                          if patch_width else None)
        if self.v5_general:
            # Scene + candidate + physical + world-model residual scorer, strictly zero at init.
            ctx_dim = 128 + credit.NUM_FEATURES + self.world_width
            self.context_mlp = nn.Sequential(nn.LayerNorm(ctx_dim), nn.Linear(ctx_dim, 64), nn.SiLU())
            self.context_out = nn.Linear(64, 1, bias=False)
            nn.init.zeros_(self.context_out.weight)
        else:
            self.context_mlp = self.context_out = None
        if signed:
            two_regime = bool(patch_width) or self.v5_general
            shape = (credit.NUM_FEATURES, 2) if two_regime else (credit.NUM_FEATURES,)
            self.calibration = nn.Parameter(torch.zeros(shape))
            # HR returns after signed_hyperbolic cluster near zero. Retain all
            # Disco103 bins but avoid a uniform distribution over [-300,300].
            with torch.no_grad():
                x = torch.arange(-300, 301, dtype=self.q.bias.dtype)
                self.q.bias.copy_((-.5 * (x / 1.5).square()).clamp_min(-16.))

    def forward(self, plans: Plans, acting=False):
        scene = self.shared(plans.scene.detach())
        cand_in = plans.candidates.detach() if self.detach_candidates else plans.candidates
        features = self.shared(cand_in) + scene[:, None]
        raw = self.delta(features).squeeze(-1)
        raw = raw - raw.mean(-1, keepdim=True)
        if self.signed:
            feat = credit.features(plans, self.interval, self.temperature, v5_general=self.v5_general)
            if self.v5_general:
                parts = [features, feat]
                if self.world_width > 0:
                    if plans.world_features is not None:
                        w = plans.world_features.detach()
                        weights = (plans.prior.detach() / self.temperature).softmax(-1)
                        w = w - (weights[..., None] * w).sum(-2, keepdim=True)
                    else:
                        w = features.new_zeros(*features.shape[:-1], self.world_width)
                    parts.append(w)
                ctx_raw = self.context_out(self.context_mlp(torch.cat(parts, dim=-1))).squeeze(-1)
                raw = raw + (ctx_raw - ctx_raw.mean(-1, keepdim=True))
            adapt = feat @ self.calibration
            if self.expansion is not None:
                delta, occupancy, caution = self.expansion(plans, self.interval, self.temperature)
                adapt = torch.lerp(adapt[...,0], adapt[...,1], caution) + delta
            elif self.v5_general:
                caution = credit.caution_gate(plans)
                adapt = torch.lerp(adapt[...,0], adapt[...,1], caution)
            raw = raw + adapt
        residual = self.cap * torch.tanh(raw / self.cap)
        logits = (plans.prior + residual) / self.temperature
        if self.guided:
            from .execution import entry_log_prior
            logits = logits + entry_log_prior(plans, occupancy, self.interval, self.temperature)
        output = dict(logits=logits)
        if not acting:
            if self.expansion is not None:
                output["occupancy"] = occupancy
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
        self.v3 = getattr(cfg, "credit_profile", None) == "v3"
        self.v5_general = bool(getattr(cfg, "v5_general", False))
        self.planner.v5_general = self.v5_general
        self.native_anchor_only = bool(getattr(cfg, "native_anchor_only", False))
        self.signed = getattr(cfg, "credit_profile", None) in ("credit", "maneuver", "v3")
        self.expanded = (bool(getattr(cfg, "use_maneuvers", True)) and
                         getattr(cfg, "credit_profile", None) in ("maneuver", "v3"))
        if self.expanded and planner.patch_width < 1:
            raise ValueError("Maneuver exploration needs a planner with camera patches")
        self.calibrated = self.expanded and cfg.get("calibrated", False)
        if self.calibrated and not hasattr(planner, "lateral_quality"):
            raise ValueError("Calibrated maneuvers require planner.lateral_quality(cache, plans)")
        self.joint = self.expanded and cfg.get("joint_execution", False)
        self.planner.need_patches = self.expanded
        self.planner.xy_only = self.signed
        self.xy_cost = float(getattr(cfg, "xy_cost", 0.))
        self.modes = planner.modes + (maneuvers.EXTRA if self.expanded else 0)
        world_width = getattr(planner, "world_width", 0) if self.v5_general else 0
        detach_candidates = not (self.v5_general and getattr(planner, "tune_last", False))
        self.heads = Heads(planner.width, self.modes, cfg.temperature, cfg.residual_cap,
                           interval=planner.interval, signed=self.signed,
                           patch_width=planner.patch_width if self.expanded else 0, joint=self.joint,
                           guided=self.joint and cfg.get("guided_exploration", False), v3=self.v3,
                           v5_general=self.v5_general, world_width=world_width,
                           detach_candidates=detach_candidates)
        self.register_buffer("std", torch.tensor(list(cfg.xy_std)) * math.sqrt(planner.interval / .5))
        self.eval()

    def parameters_for_update(self):
        return {name: p for name, p in self.named_parameters() if p.requires_grad}

    def forward(self, cache, acting=False):
        plans = self.planner(cache)
        plans.check(self.planner)
        if self.expanded:
            if self.joint and "continuity" not in cache:
                cache = dict(cache, continuity=plans.prior.new_zeros(len(plans.prior), 2))
            plans = maneuvers.extend(plans, cache, self.planner.interval, joint=self.joint)
            if self.calibrated and "continuity" in cache:
                if self.joint and hasattr(self.planner, "refine_lateral"):
                    quality = self.planner.refine_lateral(cache, plans)
                else:
                    quality = self.planner.lateral_quality(cache, plans)
                plans.execution = (cache["continuity"], quality)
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
