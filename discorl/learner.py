"""Online meta-gradient training on fresh, route-disjoint HR episodes."""
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from . import credit, maneuvers
from .core import optimizers, utils
from .core.value_fns.value_utils import get_values_from_net_outs
from .rule import head_parameters, load_rule, support_targets


def kl_damping(kl, target):
    return max(.1, target / kl) if target > 0. and kl > target else 1.


def actor_step(names, learner, gradients, state):
    """Use short momentum on executed plans and selector parameters only.

    Preserve the original Adam numerator history of critic, representation and
    perception. The saved AdamState is still one flat mapping over parameters.
    """
    def subset(mapping):
        return {k: mapping[k] for k in names}
    actor_state = optimizers.AdamState(state.count, subset(state.mu), subset(state.nu))
    updates, new = learner.inner.update(gradients, state)
    actor_delta, actor = learner.actor_opt.update(subset(gradients), actor_state)
    updates.update(actor_delta)
    new.mu.update(actor.mu)
    return updates, new


def trust_loss(means, reference, interval, *, v5_general=False):
    """Keep each slot near its own frozen base, with a wider tube farther ahead."""
    delta = means - reference
    xy = delta[..., :2]
    yaw = delta[..., 2]
    disp = (xy.square().sum(-1) + 1e-10).sqrt()
    radius = .4 * interval * torch.arange(1, means.shape[-2] + 1, device=means.device)
    if v5_general:
        loss = (0.04 * F.smooth_l1_loss(xy, torch.zeros_like(xy), beta=.2)
                + 0.05 * (1. - yaw.cos()).mean() + 2. * (disp - radius).relu().square().mean())
    else:
        loss = (F.smooth_l1_loss(xy, torch.zeros_like(xy), beta=.2)
                + .2 * (1. - yaw.cos()).mean() + 2. * (disp - radius).relu().square().mean())
    return loss, (disp > radius).float().mean()


def finite_norm(tensors):
    norm = torch.stack([x.detach().norm() for x in tensors]).norm()
    if not torch.isfinite(norm):
        raise FloatingPointError("Non-finite gradients or weights. No update committed.")
    return norm


def generator_gradients(params, discrete, continuous):
    """Compare weighted gradients on the *same* generator before clipping/Adam."""
    weights = [p for name, p in params.items() if name.startswith("planner.")]

    def component(loss):
        if not loss.requires_grad:
            raise ValueError("Detached loss. Recompute trajectory means and scores with gradients.")
        grads = torch.autograd.grad(loss, weights, retain_graph=True, allow_unused=True)
        if all(g is None for g in grads):
            raise ValueError("Disconnected planner. Check the generator, scores and detach boundaries.")
        return torch.cat([(g if g is not None else torch.zeros_like(p)).flatten()
                          for p, g in zip(weights, grads)])

    mode, xy = component(discrete), component(continuous)
    return dict(mode_generator_grad=finite_norm([mode]).item(),
                xy_generator_grad=finite_norm([xy]).item(),
                generator_grad_cosine=F.cosine_similarity(mode, xy, dim=0).item())


def query_objective(policy, episode, plans, output, *, outer_cf_weight=1.0, offline=False):
    """Score-function return gradient on fresh actions after the support updates.

    The value baseline does not depend on the sampled action. It is trained on
    support data only. A time limit bootstraps from the actual last observation.
    """
    with torch.no_grad():
        q = get_values_from_net_outs(output["q"], True, 300., True, stable=policy.joint or getattr(policy, "v3", False))
        values = (q * output["logits"].softmax(-1)).sum(-1)
        carry = values[-1]
        returns = []
        for t in reversed(range(len(episode.rewards))):
            if policy.signed:
                # GAE(lambda=.9) at the actual decision interval. Bootstrap
                # truncations and do not propagate a value beyond a terminal.
                carry = .9 * carry + .1 * values[t + 1]
            carry = episode.rewards[t] + episode.discounts[t] * (~episode.terminal[t]) * carry
            returns.append(carry)
        adv = torch.stack(returns[::-1]) - values[:-1]
    mode_logp = utils.batch_lookup(output["logits"][:-1].log_softmax(-1), episode.actions)
    xy_logp = policy.xy_log_prob(plans.means[:-1], episode.actions, episode.sampled, episode.used_knots)
    if policy.signed:
        xy_logp = policy.xy_cost * credit.normalized_xy(xy_logp, episode.used_knots, plans.means.shape[-2])
        if offline:
            beh_lp = utils.batch_lookup(episode.behavior.detach().log_softmax(-1), episode.actions)
            rho = (mode_logp.detach() - beh_lp).exp().clamp(0.1, 2.0)
            loss = -(rho * adv.clamp(-5., 5.) * (mode_logp + xy_logp)).sum() / max(24, len(adv))
        else:
            loss = -(adv.clamp(-5., 5.) * (mode_logp + xy_logp)).sum() / max(24, len(adv))
        if getattr(policy, "v3", False) and episode.cf_scores is not None and outer_cf_weight > 0:
            from . import v3 as v3mod
            probs = output["logits"][:-1].softmax(-1)
            cf_adv, _, _ = v3mod.cf_relative_advantage(episode.cf_scores, output["logits"][:-1])
            cf_obj = -(probs * cf_adv.detach()).sum(-1).mean()
            loss = loss + float(outer_cf_weight) * cf_obj
        return loss, adv
    return -(adv * (mode_logp + xy_logp)).mean(), adv


class Learner:
    def __init__(self, policy, cfg):
        self.cfg, self.policy = cfg, policy
        self.meta = cfg.mode == "meta"
        v5_bal = bool(cfg.get("v5_balanced_reward", False))
        if v5_bal:
            policy.v5_balanced = True
        if cfg.get("actor_weight", None) is not None:
            policy.actor_weight = float(cfg.actor_weight)
        self.rule = load_rule(cfg.device, self.meta, cfg.rule_from,
                              v3=getattr(policy, "v3", False),
                              v5_general=getattr(policy, "v5_general", False),
                              balanced_anchor=v5_bal)
        if getattr(policy, "v3", False):
            policy.cf_weight = float(cfg.get("cf_weight", 0.6))
        params = policy.parameters_for_update()
        self.rule_state = self.rule.init_meta_state(0, head_parameters(params))
        # Target must never alias a live parameter across an in-place commit.
        self.rule_state["target_params"] = {k: x.clone() for k, x in head_parameters(params).items()}
        self.inner = optimizers.Adam(learning_rate=1., eps=1e-5)
        beta = float(cfg.get("actor_beta1", .9))
        self.actor_opt = optimizers.Adam(learning_rate=1., eps=1e-5, b1=beta) if beta != self.inner.b1 else None
        self.actor_names = tuple(k for k in params if k.startswith(("planner.", "heads.context_")) or k in (
            "heads.calibration", "heads.expansion.preference", "heads.delta.weight"))
        self.inner_state = self.inner.init(params)
        if self.meta:
            groups = [{"params": list(self.rule.meta_net.parameters()), "lr": cfg.meta_lr}]
            if getattr(self.rule, "adapter", None) is not None:
                groups.append({"params": list(self.rule.adapter.parameters()),
                               "lr": float(cfg.get("adapter_meta_lr", 0.0015)),
                               "weight_decay": 1e-3})
            self.outer = torch.optim.Adam(groups)
        else:
            self.outer = None
        self.step = 0
        self.decisions = 0
        self.ticks = 0

    def inner_update(self, params, rule_state, adam, episode, *, offline=False):
        episode.validate()
        # Flash attention in torch 2.5 does not provide double backward.
        with sdpa_kernel(SDPBackend.MATH):
            plans, output = self.policy.run(params, episode.cache)
            if not offline:
                episode.check_policy(plans, output)
            progress_frac = min(1.0, self.step / max(1, int(self.cfg.steps)))
            mode_loss, targets, next_state, logs = support_targets(
                self.rule, rule_state, self.policy, params, episode, plans, output,
                "ac" if self.cfg.mode == "aux" else self.cfg.mode,
                step_progress=progress_frac, offline=offline)
            # Only the selected continuous sample has a realized reward.
            # Q(s,k) centers the conditional trajectory gradient independently
            # of whether the discrete selector prefers that slot.
            td = targets["q_td"][:, 0].detach()
            xy_logp = self.policy.xy_log_prob(plans.means[:-1], episode.actions, episode.sampled, episode.used_knots)
            if self.policy.signed:
                scaled = credit.normalized_xy(xy_logp, episode.used_knots, plans.means.shape[-2])
                conditional = -(td.clamp(-5., 5.) * targets["gain"][:, 0] * scaled).mean()
            else:
                conditional = -(td.clamp(-5., 5.) * xy_logp).mean() / (2 * plans.means.shape[-2])
            if self.cfg.mode == "aux":
                # Label-only control. Retain AC telemetry on the sampled data,
                # remove all return, critic and next-policy terms from the update.
                mode_loss = mode_loss * 0.
                conditional = conditional * 0.
            trust, violations = trust_loss(plans.means[:-1], plans.reference[:-1],
                                           self.policy.planner.interval,
                                           v5_general=getattr(self.policy, "v5_general", False))
            weighted_xy = self.cfg.xy_cost * conditional
            # With black-box scores, use the learned relative target probability of
            # the sampled mode to reinforce or suppress only its sampled XY noise.
            # The target stays differentiable w.r.t. the rule, unlike a raw PG term.
            if self.policy.planner.sampled_credit and not self.policy.signed:
                if self.cfg.mode == "ac":
                    tilt_weight = targets["adv"][:, 0].detach().clamp(-1., 1.)
                else:
                    log_target = targets["pi"][:, 0].log_softmax(-1)
                    log_behavior = episode.behavior.log_softmax(-1)
                    tilt = utils.batch_lookup(log_target - log_behavior, episode.actions)
                    tilt_weight = torch.tanh(tilt)
                mode_loss = mode_loss - (tilt_weight * xy_logp).mean() / (2 * plans.means.shape[-2])
            if self.policy.signed:
                if self.cfg.xy_cost == 0. and self.policy.planner.sampled_credit:
                    raise ValueError("A black-box planner requires positive xy_cost in the credit profile")
                speed = credit.speed_loss(episode, plans.means[:-1], output["logits"][:-1],
                                          self.policy.planner.interval)
                # An immediate spawn collision should not count as strongly as
                # dozens of on-policy decisions with controllable outcomes.
                fraction = min(1., len(episode.actions) / 24.)
                loss = fraction * (mode_loss + weighted_xy + self.cfg.speed_cost * speed) + trust
                if self.policy.expanded:
                    auxiliary, perception = maneuvers.supervision(
                        episode, output["logits"][:-1], output, plans, self.policy.planner.interval,
                        v3=getattr(self.policy, "v3", False))
                    loss = loss + fraction * auxiliary
            else:
                loss = mode_loss + weighted_xy + trust
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite inner loss")
            generator_mode = (mode_loss + self.cfg.speed_cost * speed
                              if self.policy.signed and self.policy.planner.sampled_credit else mode_loss)
            if self.policy.signed and self.policy.planner.sampled_credit:
                # Black-box planners may have no differentiable categorical path at all.
                generator_mode = generator_mode + plans.means.sum() * 0.
            metrics = generator_gradients(params, generator_mode, weighted_xy)
            grads = dict(zip(params, torch.autograd.grad(
                loss, tuple(params.values()), create_graph=self.meta)))
        if self.policy.expanded:
            metrics.update(perception)
            metrics["expanded_actions"] = (episode.actions >= self.policy.planner.modes).float().mean().item()
        if self.policy.signed:
            if self.cfg.mode == "aux":
                metrics["label_only"] = True
            with torch.no_grad():
                q = get_values_from_net_outs(output["q"][:-1], True, 300., True, stable=self.policy.joint or self.policy.v3)
                v = (q * output["logits"][:-1].softmax(-1)).sum(-1)
                metrics.update(ac_policy=logs["ac_policy"].item(), speed_loss=speed.item(),
                               gain=logs["gain"].item(), gain_std=logs["gain_std"].item(),
                               v_rms=v.square().mean().sqrt().item(), episode_weight=fraction,
                               adv_abs=targets["adv"].abs().mean().item(),
                               calibration_grad=grads["heads.calibration"].norm().item())
                for k_v3 in ("anchor_kl", "cf_kl", "cf_mean", "cf_scale", "disco_scale", "w_anchor"):
                    if k_v3 in logs:
                        metrics[k_v3] = logs[k_v3].item()
        elif self.cfg.mode == "ac":
            metrics.update(ac_policy=logs["ac_policy"].item(), ac_loss=mode_loss.item())
        else:
            metrics.update(pi_kl=logs["pi_loss"].item(), disco_loss=mode_loss.item())
        metrics.update(inner_loss=loss.item(), q_loss=logs["q_loss"].item(),
                       aux_kl=logs["aux_kl_loss"].item(), td_abs=td.abs().mean().item(),
                       xy_loss=conditional.item(), xy_cost=float(self.cfg.xy_cost),
                       trust=trust.item(), tube_rate=violations.item(),
                       rho_error=(targets["rho"] - 1.).abs().max().item())
        for prefix, clip in (("planner.", 2.), ("heads.", 5.)):
            names = [k for k in params if k.startswith(prefix)]
            norm = finite_norm([grads[k] for k in names])
            metrics[prefix[:-1] + "_grad"] = norm.item()
            scale = (clip / norm.clamp_min(1e-8)).clamp_max(1.)
            for k in names:
                grads[k] = grads[k] * scale
        if self.actor_opt is None:
            updates, adam = self.inner.update(grads, adam)
        else:
            updates, adam = actor_step(self.actor_names, self, grads, adam)
        # Scale the actual step after Adam. Scaling just the gradient is cancelled
        # by Adam's second moment on early steps and gives almost no KL protection.
        target_kl = float(self.cfg.get("target_kl_stop", 0.))
        damping = 1.
        if target_kl > 0:
            damping = kl_damping(metrics["anchor_kl"], target_kl)
            metrics["kl_step_scale"] = damping
        fast = {}
        for k, old in params.items():
            lr = self.cfg.generator_lr if k.startswith("planner.") else self.cfg.head_lr
            if self.policy.signed and k in ("heads.calibration", "heads.expansion.preference"):
                lr = self.cfg.calibration_lr
            elif self.policy.expanded and k.startswith("heads.expansion.sensor."):
                lr = 4. * self.cfg.head_lr
            elif self.policy.signed and k.startswith("heads.q."):
                lr = 3. * self.cfg.head_lr
            if k.startswith("planner.cliv_fusion."):
                lr = float(self.cfg.get("cliv_lr", lr))
            if k in self.actor_names:
                lr *= damping
            fast[k] = old + lr * updates[k]
            if k.startswith("planner.cliv_fusion.") and not k.endswith(".w_q"):
                # Project back to the boundary so a later reward can reopen a risk gate.
                fast[k] = fast[k].clamp_min(0.)
            if not self.meta:
                fast[k] = fast[k].detach().requires_grad_(True)
        finite_norm(fast.values())
        return fast, next_state, adam, metrics

    def cycle(self, collect):
        """collect(ordinal, fast_params) runs CARLA using precisely those weights."""
        base = self.policy.parameters_for_update()
        fast, state, adam = base, self.rule_state, self.inner_state
        n = self.cfg.support_episodes
        stats, support, routes = [], [], set()
        first = self.step * (n + 1)
        for i in range(n):
            episode = collect(first + i, utils.detach(fast))
            routes.add((episode.stats["town"], episode.stats["route"]))
            fast, state, adam, metrics = self.inner_update(fast, state, adam, episode)
            stats.append(dict(episode.stats, role="support"))
            support.append(metrics)
        query = collect(first + n, utils.detach(fast))
        query.validate()
        if (query.stats["town"], query.stats["route"]) in routes:
            raise ValueError("Support/query route overlap")
        stats.append(dict(query.stats, role="query"))
        if not self.meta and bool(self.cfg.get("train_on_query", False)):
            fast, state, adam, q_metrics = self.inner_update(fast, state, adam, query)
            support.append(q_metrics)
            n = len(support)
        metrics = {k: sum(s[k] for s in support) / n for k in support[0]}
        metrics["rho_error"] = max(s["rho_error"] for s in support)
        if self.meta:
            self.outer.zero_grad(set_to_none=True)
            with sdpa_kernel(SDPBackend.MATH):
                plans, out = self.policy.run(fast, query.cache)
                query.check_policy(plans, out)
                objective, adv = query_objective(
                    self.policy, query, plans, out,
                    outer_cf_weight=float(self.cfg.get("outer_cf_weight", 1.0)),
                )
                if not torch.isfinite(objective):
                    raise FloatingPointError("Non-finite query objective")
                meta_params = tuple(self.rule.meta_net.parameters())
                if getattr(self.rule, "adapter", None) is not None:
                    meta_params = meta_params + tuple(self.rule.adapter.parameters())
                # With a single support update the slow RNN can only affect
                # the following cycle. Report connectivity instead of faking it.
                grads = torch.autograd.grad(objective, meta_params, allow_unused=True)
            for p, g in zip(meta_params, grads):
                p.grad = g
            norm = torch.nn.utils.clip_grad_norm_(meta_params, 1., error_if_nonfinite=True)
            metrics.update(meta_loss=objective.item(), query_adv_abs=adv.abs().mean().item(),
                           meta_grad=norm.item(), meta_connected=sum(g is not None for g in grads),
                           meta_tensors=len(meta_params))
            before = [p.detach().clone() for p in meta_params]
            self.outer.step()
            metrics["meta_update"] = finite_norm([p - b for p, b in zip(meta_params, before)]).item()
        # Truncate the graph only at a completed cycle boundary. Preserve
        # optimizer moments, target heads, normalization and the slow recurrent state.
        with torch.no_grad():
            metrics["planner_update"] = finite_norm(
                [fast[k] - p for k, p in base.items() if k.startswith("planner.")]).item()
            if self.policy.signed:
                metrics.update(calibration_norm=fast["heads.calibration"].norm().item(),
                               matched_supports=sum(e["family"] == stats[-1]["family"]
                                                    for e in stats[:-1] if "family" in e))
            if hasattr(self.policy.planner, "cliv_fusion"):
                metrics["generator_update"] = finite_norm([
                    fast[k] - p for k, p in base.items() if k.startswith("planner.model.planner.generator.")
                ]).item()
                for k in fast:
                    if k.startswith("planner.cliv_fusion."):
                        metrics[k.removeprefix("planner.")] = fast[k].item()
            for k, p in base.items():
                p.copy_(fast[k])
        self.rule_state = utils.detach(state)
        self.inner_state = utils.detach(adam)
        self.step += 1
        self.decisions += sum(e["decisions"] for e in stats)
        self.ticks += sum(e["ticks"] for e in stats)
        return dict(step=self.step, decisions=self.decisions, ticks=self.ticks,
                    episodes=stats, support_metrics=support, **metrics)
