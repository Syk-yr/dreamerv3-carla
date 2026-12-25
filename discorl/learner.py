"""Online meta-gradient training on fresh, route-disjoint HR episodes."""
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from .core import optimizers, utils
from .core.value_fns.value_utils import get_values_from_net_outs
from .rule import head_parameters, load_rule, support_targets


def trust_loss(means, reference, interval):
    """Keep each slot near its own frozen base, with a wider tube farther ahead."""
    delta = means - reference
    xy = delta[..., :2]
    yaw = delta[..., 2]
    disp = (xy.square().sum(-1) + 1e-10).sqrt()
    radius = .4 * interval * torch.arange(1, means.shape[-2] + 1, device=means.device)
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


def query_objective(policy, episode, plans, output):
    """Score-function return gradient on fresh actions after the support updates.

    The value baseline does not depend on the sampled action. It is trained on
    support data only. A time limit bootstraps from the actual last observation.
    """
    with torch.no_grad():
        q = get_values_from_net_outs(output["q"], True, 300., True)
        values = (q * output["logits"].softmax(-1)).sum(-1)
        carry = values[-1]
        returns = []
        for t in reversed(range(len(episode.rewards))):
            carry = episode.rewards[t] + episode.discounts[t] * (~episode.terminal[t]) * carry
            returns.append(carry)
        adv = torch.stack(returns[::-1]) - values[:-1]
    mode_logp = utils.batch_lookup(output["logits"][:-1].log_softmax(-1), episode.actions)
    xy_logp = policy.xy_log_prob(plans.means[:-1], episode.actions, episode.sampled, episode.used_knots)
    return -(adv * (mode_logp + xy_logp)).mean(), adv


class Learner:
    def __init__(self, policy, cfg):
        self.cfg, self.policy = cfg, policy
        self.meta = cfg.mode == "meta"
        self.rule = load_rule(cfg.device, self.meta, cfg.rule_from)
        params = policy.parameters_for_update()
        self.rule_state = self.rule.init_meta_state(0, head_parameters(params))
        # Target must never alias a live parameter across an in-place commit.
        self.rule_state["target_params"] = {k: x.clone() for k, x in head_parameters(params).items()}
        self.inner = optimizers.Adam(learning_rate=1., eps=1e-5)
        self.inner_state = self.inner.init(params)
        self.outer = torch.optim.Adam(self.rule.meta_net.parameters(), lr=cfg.meta_lr) if self.meta else None
        self.step = 0
        self.decisions = 0
        self.ticks = 0

    def inner_update(self, params, rule_state, adam, episode):
        episode.validate()
        # Flash attention in torch 2.5 does not provide double backward.
        with sdpa_kernel(SDPBackend.MATH):
            plans, output = self.policy.run(params, episode.cache)
            episode.check_policy(plans, output)
            mode_loss, targets, next_state, logs = support_targets(
                self.rule, rule_state, self.policy, params, episode, plans, output, self.cfg.mode)
            # Only the selected continuous sample has a realized reward.
            # Q(s,k) centers the conditional trajectory gradient independently
            # of whether the discrete selector prefers that slot.
            td = targets["q_td"][:, 0].detach()
            xy_logp = self.policy.xy_log_prob(plans.means[:-1], episode.actions, episode.sampled, episode.used_knots)
            conditional = -(td.clamp(-5., 5.) * xy_logp).mean() / (2 * plans.means.shape[-2])
            trust, violations = trust_loss(plans.means[:-1], plans.reference[:-1],
                                           self.policy.planner.interval)
            weighted_xy = self.cfg.xy_cost * conditional
            # With black-box scores, use the learned relative target probability of
            # the sampled mode to reinforce or suppress only its sampled XY noise.
            # The target stays differentiable w.r.t. the rule, unlike a raw PG term.
            if self.policy.planner.sampled_credit:
                if self.cfg.mode == "ac":
                    credit = targets["adv"][:, 0].detach().clamp(-1., 1.)
                else:
                    log_target = targets["pi"][:, 0].log_softmax(-1)
                    log_behavior = episode.behavior.log_softmax(-1)
                    tilt = utils.batch_lookup(log_target - log_behavior, episode.actions)
                    credit = torch.tanh(tilt)
                mode_loss = mode_loss - (credit * xy_logp).mean() / (2 * plans.means.shape[-2])
            loss = mode_loss + weighted_xy + trust
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite inner loss")
            metrics = generator_gradients(params, mode_loss, weighted_xy)
            grads = dict(zip(params, torch.autograd.grad(
                loss, tuple(params.values()), create_graph=self.meta)))
        if self.cfg.mode == "ac":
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
        updates, adam = self.inner.update(grads, adam)
        fast = {}
        for k, old in params.items():
            lr = self.cfg.generator_lr if k.startswith("planner.") else self.cfg.head_lr
            fast[k] = old + lr * updates[k]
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
        metrics = {k: sum(s[k] for s in support) / n for k in support[0]}
        metrics["rho_error"] = max(s["rho_error"] for s in support)
        if self.meta:
            self.outer.zero_grad(set_to_none=True)
            with sdpa_kernel(SDPBackend.MATH):
                plans, out = self.policy.run(fast, query.cache)
                query.check_policy(plans, out)
                objective, adv = query_objective(self.policy, query, plans, out)
                if not torch.isfinite(objective):
                    raise FloatingPointError("Non-finite query objective")
                meta_params = tuple(self.rule.meta_net.parameters())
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
            for k, p in base.items():
                p.copy_(fast[k])
        self.rule_state = utils.detach(state)
        self.inner_state = utils.detach(adam)
        self.step += 1
        self.decisions += sum(e["decisions"] for e in stats)
        self.ticks += sum(e["ticks"] for e in stats)
        return dict(step=self.step, decisions=self.decisions, ticks=self.ticks,
                    episodes=stats, support_metrics=support, **metrics)
