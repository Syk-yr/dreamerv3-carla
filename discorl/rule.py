"""Bridge the HR episode format to the upstream PyTorch Disco103 update rule."""
from dataclasses import replace

from ml_collections import ConfigDict
import torch
from torch.func import functional_call

from .credit import reward_gain, signed_actor, signed_gain
from .core import types, utils
from .core.update_rules.disco import DiscoUpdateRule, get_input_option
from .policy import bounded_target

# Source: disco_rl/agent.py:get_settings_disco at 04c25d8.
HYPER = dict(pi_cost=1., y_cost=1., z_cost=1., value_cost=.2, aux_policy_cost=1.,
             target_params_coeff=.9, value_fn_td_lambda=.95)


def load_rule(device, meta, source=None, v3=False, v5_general=False, balanced_anchor=False):
    net = ConfigDict(dict(
        name="lstm", prediction_size=600, hidden_size=256, embedding_size=(16, 1),
        policy_target_channels=(16,), policy_channels=(16, 2), output_stddev=.3,
        aux_stddev=.3, policy_target_stddev=.3, state_stddev=1.,
        meta_rnn_kwargs=dict(policy_channels=(16, 2), embedding_size=(16,),
                             pred_embedding_size=(16, 1), hidden_size=128),
        input_option=get_input_option()))
    # The actual per-transition gamma**ticks is carried by UpdateRuleInputs.
    rule = DiscoUpdateRule(net, value_discount=1., max_abs_value=300., num_bins=601)
    rule.load_checkpoint(path=source, device=device)
    if source and not all(torch.isfinite(x).all() for x in rule.meta_net.parameters()):
        raise ValueError("Non-finite update-rule weights")
    rule.meta_net.requires_grad_(meta)
    if v3:
        from .v3 import MetaAdapter
        rule.adapter = MetaAdapter(v5_general=v5_general, balanced_anchor=balanced_anchor).to(device)
        if source and str(source).endswith(".pt"):
            payload = torch.load(source, map_location="cpu", weights_only=True)
            if isinstance(payload, dict) and payload.get("meta_adapter") is not None:
                rule.adapter.load_state_dict(payload["meta_adapter"], strict=True)
                if not all(torch.isfinite(x).all() for x in rule.adapter.parameters()):
                    raise ValueError("Non-finite MetaAdapter weights")
        rule.adapter.requires_grad_(meta)
    else:
        rule.adapter = None
    return rule


def head_parameters(params):
    return {k.removeprefix("heads."): v.detach() for k, v in params.items()
            if k.startswith("heads.")}


def time_major(outputs):
    return {k: v[:, None] for k, v in outputs.items()}


def support_targets(rule, state, policy, params, episode, plans, output, mode, *, step_progress=0.0, offline=False):
    # EMA heads and online heads see the exact same current physical candidates.
    def target_fn(weights, unused_state, unused_obs, unused_reset):
        with torch.no_grad():
            target = functional_call(policy.heads, weights, (plans,), strict=True)
        return time_major(target), None

    # Last action/logit row is a bootstrap slot. It has no executed action.
    actions = torch.cat([episode.actions, episode.actions.new_zeros(1)])[:, None]
    behavior = torch.cat([episode.behavior, output["logits"][-1:].detach()])
    roll = types.UpdateRuleInputs(
        observations={}, actions=actions, rewards=episode.rewards[:, None],
        discounts=episode.discounts[:, None], is_terminal=episode.terminal[:, None],
        agent_out=time_major(utils.detach(output)),
        behaviour_agent_out=dict(logits=behavior[:, None]))
    hyper = dict(HYPER, value_fn_td_lambda=.9, stable_values=policy.joint or getattr(policy, "v3", False)) if policy.signed else HYPER
    if (policy.expanded or getattr(policy, "v3", False)) and mode != "ac":
        # The reference pass shares all observations, actions, initial recurrent
        # state and bootstrap predictions. Discard its next state and retain
        # its derivatives so a reward-independent rule has zero influence.
        neutral = replace(roll, rewards=torch.zeros_like(roll.rewards))
        reference, _ = rule.unroll_meta_net(
            dict(rule.meta_net.named_parameters()), head_parameters(params), None, state, neutral,
            hyper, target_fn, rng=0)
    targets, next_state = rule.unroll_meta_net(
        dict(rule.meta_net.named_parameters()), head_parameters(params), None, state, roll,
        hyper, target_fn, rng=0)
    # The rule receives stopped predictions. The targets retain their dependency
    # on the meta-parameters, including the recurrent state between support updates.
    roll.agent_out = time_major(output)
    if getattr(policy, "v3", False):
        from . import v3 as v3mod
        logits = roll.agent_out["logits"][:-1]  # [T, 1, K]
        cf_scores = (episode.cf_scores[:, None] if episode.cf_scores is not None
                     else torch.zeros_like(logits))
        cf_adv, cf_spread, cf_mean = v3mod.cf_relative_advantage(cf_scores, logits)
        v5g = bool(getattr(policy, "v5_general", False))
        bal = bool(getattr(policy, "v5_balanced", False))
        if mode == "ac":
            hyper = dict(hyper, pi_cost=0., y_cost=0., z_cost=0., aux_policy_cost=0.5)
            probs = logits.detach().softmax(-1)
            ac_cf = (0.45 if bal else 0.40) if v5g else 0.60
            delta_logits = ac_cf * cf_adv.detach().clamp(-4.0, 4.0)
            delta_logits = delta_logits - (probs * delta_logits).sum(-1, keepdim=True)
            delta_logits = 2.5 * torch.tanh(delta_logits / 2.5)
            w_rl = torch.ones_like(targets["adv"])
            w_anchor = torch.full_like(targets["adv"], (0.14 if bal else 0.10) if v5g else 0.08)
            cf_scale = torch.full_like(targets["adv"], ac_cf)
            disco_scale = torch.zeros_like(targets["adv"])
            eff_gain = w_rl
        else:
            # Keep y/z alive for Disco103 semantics without drowning out the actor.
            hyper = dict(hyper, pi_cost=0., y_cost=0.5, z_cost=0.5, aux_policy_cost=0.5)
            delta_disco = targets["pi"] - reference["pi"]
            mod = rule.adapter(
                delta_disco=delta_disco,
                cf_adv=cf_adv,
                log_pi=logits.log_softmax(-1),
                q_adv=targets["qv_adv"][:-1],
                actions=actions[:-1],
                rewards=roll.rewards,
                adv=targets["adv"],
                cf_spread=cf_spread,
                cf_mean=cf_mean,
                progress_frac=step_progress,
            )
            if mode != "meta":
                mod = {k: v.detach() for k, v in mod.items()}
            delta_logits = mod["delta_logits"]
            w_rl, w_anchor = mod["w_rl"], mod["w_anchor"]
            cf_scale, disco_scale = mod["cf_scale"], mod["disco_scale"]
            if v5g:
                # Restore true reward-conditioned Disco103 modulation on discrete & XY updates.
                d_gain = reward_gain(delta_disco, logits, actions[:-1], targets["adv"])
                if mode != "meta":
                    d_gain = d_gain.detach()
                eff_gain = w_rl * d_gain
            else:
                eff_gain = w_rl
        targets["gain"] = eff_gain
        per_step, log = rule.agent_loss(roll, targets, hyper, backprop=mode == "meta")
        q_loss, q_log = rule.agent_loss_no_meta(roll, targets, HYPER)
        log.update(q_log)
        target_logits = logits.detach() + delta_logits
        meta_kl = utils.categorical_kl(target_logits, logits)
        if offline:
            # Clipped off-policy IS weighting for cached buffer replay.
            cur_lp = utils.batch_lookup(logits.detach().log_softmax(-1), actions[:-1])
            beh_lp = utils.batch_lookup(roll.behaviour_agent_out["logits"][:-1].detach().log_softmax(-1), actions[:-1])
            is_rho = (cur_lp - beh_lp).exp().clamp(0.1, 2.0)
            actor = signed_actor(logits, actions[:-1], targets["adv"], eff_gain * is_rho)
        else:
            actor = signed_actor(logits, actions[:-1], targets["adv"], eff_gain)
        anc = v3mod.anchor_kl(
            plans.prior[:-1, None], logits, policy.heads.temperature,
            native_modes=(policy.planner.modes if getattr(policy, "native_anchor_only", False) else None),
        )
        cf_w = float(getattr(policy, "cf_weight", 0.6))
        actor_w = float(getattr(policy, "actor_weight", 0.85 if v5g else 0.60))
        per_step = per_step + actor_w * actor + cf_w * meta_kl + w_anchor * anc
        log["ac_policy"] = actor.mean()
        log["gain"] = eff_gain.mean()
        log["gain_std"] = eff_gain.std(unbiased=False)
        log["cf_kl"] = meta_kl.mean()
        log["anchor_kl"] = anc.mean()
        log["cf_mean"] = cf_mean.mean()
        log["cf_scale"] = cf_scale.mean()
        log["disco_scale"] = disco_scale.mean()
        log["w_anchor"] = w_anchor.mean()
        return (per_step + q_loss).mean(), targets, next_state, log
    if policy.signed:
        # Disco emits a full categorical target. Re-adding the current prior to
        # those logits would mostly duplicate the existing ranking.
        hyper = dict(hyper, pi_cost=0.)
        logits = roll.agent_out["logits"][:-1]
        if policy.expanded and mode != "ac":
            targets["gain"] = reward_gain(targets["pi"] - reference["pi"], logits,
                                          actions[:-1], targets["adv"])
        else:
            targets["gain"] = signed_gain(targets["pi"], logits, actions[:-1], unit=mode == "ac")
    else:
        targets["pi"] = bounded_target(targets["pi"], plans.prior[:-1, None],
                                       policy.heads.temperature, policy.heads.cap)
    # AC shares the critic and auxiliary next-policy prediction. Disable y/z
    # and all learned gain contributions to keep this arm rule-independent.
    if mode == "ac":
        hyper = dict(hyper, pi_cost=0., y_cost=0., z_cost=0.)
    per_step, log = rule.agent_loss(roll, targets, hyper, backprop=mode == "meta")
    q_loss, q_log = rule.agent_loss_no_meta(roll, targets, HYPER)
    log.update(q_log)
    if policy.signed:
        actor = signed_actor(roll.agent_out["logits"][:-1], actions[:-1], targets["adv"], targets["gain"])
        per_step = per_step + .2 * actor
        log["ac_policy"] = actor.mean()
        log["gain"] = targets["gain"].mean()
        log["gain_std"] = targets["gain"].std(unbiased=False)
    elif mode == "ac":
        logp = utils.batch_lookup(roll.agent_out["logits"][:-1].log_softmax(-1), actions[:-1])
        actor = -(targets["adv"].detach().clamp(-5., 5.) * logp)
        per_step = per_step + actor
        log["ac_policy"] = actor.mean()
    return (per_step + q_loss).mean(), targets, next_state, log
