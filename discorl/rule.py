"""Bridge the HR episode format to the upstream PyTorch Disco103 update rule."""
from ml_collections import ConfigDict
import torch
from torch.func import functional_call

from .core import types, utils
from .core.update_rules.disco import DiscoUpdateRule, get_input_option
from .policy import bounded_target

# Source: disco_rl/agent.py:get_settings_disco at 04c25d8.
HYPER = dict(pi_cost=1., y_cost=1., z_cost=1., value_cost=.2, aux_policy_cost=1.,
             target_params_coeff=.9, value_fn_td_lambda=.95)


def load_rule(device, meta, source=None):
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
    return rule


def head_parameters(params):
    return {k.removeprefix("heads."): v.detach() for k, v in params.items()
            if k.startswith("heads.")}


def time_major(outputs):
    return {k: v[:, None] for k, v in outputs.items()}


def support_targets(rule, state, policy, params, episode, plans, output, mode):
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
    targets, next_state = rule.unroll_meta_net(
        dict(rule.meta_net.named_parameters()), head_parameters(params), None, state, roll,
        HYPER, target_fn, rng=0)
    # The rule receives stopped predictions. The targets retain their dependency
    # on the meta-parameters, including the recurrent state between support updates.
    roll.agent_out = time_major(output)
    targets["pi"] = bounded_target(targets["pi"], plans.prior[:-1, None],
                                   policy.heads.temperature, policy.heads.cap)
    # The AC control uses the same critic, traces, auxiliary prediction and
    # normalization. The learned pi/y/z targets carry no weight in its update.
    hyper = dict(HYPER, pi_cost=0., y_cost=0., z_cost=0.) if mode == "ac" else HYPER
    per_step, log = rule.agent_loss(roll, targets, hyper, backprop=mode == "meta")
    q_loss, q_log = rule.agent_loss_no_meta(roll, targets, HYPER)
    log.update(q_log)
    if mode == "ac":
        logp = utils.batch_lookup(roll.agent_out["logits"][:-1].log_softmax(-1), actions[:-1])
        actor = -(targets["adv"].detach().clamp(-5., 5.) * logp)
        per_step = per_step + actor
        log["ac_policy"] = actor.mean()
    return (per_step + q_loss).mean(), targets, next_state, log
