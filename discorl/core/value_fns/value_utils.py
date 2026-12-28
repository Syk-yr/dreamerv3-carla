# Copyright 2025 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Value transforms, V-trace and Retrace implemented with PyTorch tensors."""
import torch
from discorl.core import types, utils
from discorl.core.update_rules.input_transforms import signed_hyperbolic

DEFAULT_DISCOUNT = 0.995
DEFAULT_TD_LAMBDA = 0.95


def signed_parabolic(x, eps=1e-3):
    z = ((1 + 4*eps*(x.abs()+1+eps)).sqrt()-1) / (2*eps)
    return x.sign() * (z.square()-1)


def _check_support(max_abs_value, num_bins):
    if max_abs_value is None or max_abs_value <= 0 or num_bins < 2:
        raise ValueError('Categorical values need a positive support and at least two bins.')


def value_logits_to_scalar(value_logits, max_abs_value):
    _check_support(max_abs_value, value_logits.shape[-1])
    support = torch.linspace(-max_abs_value, max_abs_value, value_logits.shape[-1],
                             device=value_logits.device, dtype=value_logits.dtype)
    return (value_logits.softmax(-1) * support).sum(-1)


def scalar_to_categorical_value(num_bins, value, max_abs_value):
    _check_support(max_abs_value, num_bins)
    position = (value.clamp(-max_abs_value, max_abs_value)+max_abs_value) * ((num_bins-1)/(2*max_abs_value))
    lower = position.floor().long().clamp(0, num_bins-1)
    upper = (lower+1).clamp_max(num_bins-1)
    upper_weight = position-lower.to(position.dtype)
    return (torch.nn.functional.one_hot(lower, num_bins)*(1-upper_weight).unsqueeze(-1) +
            torch.nn.functional.one_hot(upper, num_bins)*upper_weight.unsqueeze(-1))


def paired_expectation(logits, max_abs_value):
    """A symmetric support must give *exactly* zero for symmetric logits.

    A plain parallel sum can leave a small residual. With zero rewards the
    normalizer can amplify it to an order-one change in the learned rule.
    """
    n = logits.shape[-1]
    _check_support(max_abs_value, n)
    probs = logits.softmax(-1)
    k = n // 2
    weights = torch.linspace(-max_abs_value, max_abs_value, n,
                             device=logits.device, dtype=logits.dtype)[n-k:]
    return ((probs[..., n-k:] - probs[..., :k].flip(-1)) * weights).sum(-1)


def stable_parabolic(x, eps=1e-3):
    """Invert h(s) = sign(s) * (sqrt(1 + abs(s)) - 1) + eps*s near zero."""
    a = 1. + 2. * eps
    scale = 2. / (a + (a*a + 4.*eps*x.abs()).sqrt())
    return x * scale * (2. + x.abs() * scale)


def get_values_from_net_outs(x, categorical_value, max_abs_value, nonlinear_transform, *, stable=False):
    decode = paired_expectation if stable else value_logits_to_scalar
    inverse = stable_parabolic if stable else signed_parabolic
    value = decode(x, max_abs_value) if categorical_value else x.squeeze(-1)
    return inverse(value) if nonlinear_transform else value


def extract_scalar_values_from_net_out(value_net_out, q_net_out, pi_logits,
                                       categorical_value, max_abs_value, nonlinear_transform, *, stable=False):
    def extract(x):
        return get_values_from_net_outs(x, categorical_value, max_abs_value, nonlinear_transform, stable=stable)
    values = extract(value_net_out) if value_net_out is not None else None
    q_values = utils.tree_map(extract, q_net_out)
    if values is None:
        if q_values is None:
            raise ValueError('Both state values and action values are missing.')
        values = utils.tree_map(lambda p, q: (p.softmax(-1)*q).sum(-1), pi_logits, q_values)
    return values, q_values


def importance_weight(pi_logits, mu_logits, actions):
    def logp(logits, action):
        return utils.batch_lookup(logits.log_softmax(-1), action)
    log_pi = sum(utils.tree_leaves(utils.tree_map(logp, pi_logits, actions)))
    log_mu = sum(utils.tree_leaves(utils.tree_map(logp, mu_logits, actions)))
    return (log_pi-log_mu).exp().detach()


def estimate_values(rewards, actions, env_discounts, rho, values, target_values,
                    discount=DEFAULT_DISCOUNT, lambda_=DEFAULT_TD_LAMBDA):
    discounts = env_discounts * discount
    clipped_rho = rho.clamp_max(1)
    c = clipped_rho * lambda_
    errors = clipped_rho * (rewards + discounts * target_values[1:] - target_values[:-1])
    carry = torch.zeros_like(errors[-1])
    targets = []
    for t in range(len(rewards)-1, -1, -1):
        carry = errors[t] + discounts[t]*c[t]*carry
        targets.append(carry+target_values[t])
    value_target = torch.stack(targets[::-1]).detach()
    lambdas = torch.ones_like(discounts) * lambda_
    bootstrap = torch.cat((lambdas[:-1]*value_target[1:] + (1-lambdas[:-1])*target_values[1:-1],
                           target_values[-1:]), dim=0)
    adv = clipped_rho*(rewards+discounts*bootstrap-target_values[:-1])
    zeros = torch.zeros_like(rewards)
    return types.ValueOuts(value=values, target_value=target_values, rho=rho, adv=adv,
        value_target=value_target, td=value_target-values[:-1],
        qv_adv=zeros, q_target=zeros, q_value=zeros, target_q_value=zeros, q_td=zeros)


def estimate_q_values(rewards, actions, env_discounts, rho, values, target_values,
                      q_values, target_q_values, discount=DEFAULT_DISCOUNT, lambda_=DEFAULT_TD_LAMBDA,
                      *, sampled_q=None, target_sampled_q=None):
    """Retrace with optional scalar Q(s, recorded_action) for dynamic action sets.

    Values and per-action advantages stay on the current policy's candidate set.
    Only the sampled-action TD error and trace correction use the recorded action.
    Both optional tensors have the same [T, B] shape as rewards.
    """
    discounts = env_discounts * discount
    clipped_rho = rho.clamp_max(1)
    c = clipped_rho * lambda_
    if (sampled_q is None) != (target_sampled_q is None):
        raise ValueError("Supply both online and target sampled Q values")
    if sampled_q is None:
        q_a = utils.tree_map(lambda q: utils.batch_lookup(q[:-1], actions), q_values)
        target_q_a = utils.tree_map(lambda q: utils.batch_lookup(q[:-1], actions), target_q_values)
    else:
        if any(q.shape != rewards.shape for q in utils.tree_leaves((sampled_q, target_sampled_q))):
            raise ValueError("Sampled Q values must match rewards [T, B]")
        q_a, target_q_a = sampled_q, target_sampled_q
    def retrace(q):
        carry = rewards[-1] + discounts[-1]*target_values[-1]
        returns = [carry]
        # The correction uses the NEXT sampled action and importance ratio.
        for t in range(len(rewards)-2, -1, -1):
            carry = rewards[t] + discounts[t]*(target_values[t+1] + c[t+1]*(carry-q[t+1]))
            returns.append(carry)
        return torch.stack(returns[::-1]).detach()
    q_target = utils.tree_map(retrace, target_q_a)
    qv_adv = utils.tree_map(lambda q: q-target_values.unsqueeze(-1), target_q_values)
    adv = utils.tree_leaves(q_target)[0]-target_values[:-1]
    value_target = target_values[:-1] + clipped_rho*adv
    return types.ValueOuts(value=values, target_value=target_values, rho=rho, adv=adv,
        value_target=value_target, td=value_target-values[:-1], qv_adv=qv_adv,
        q_target=q_target, q_value=q_values, target_q_value=target_q_values,
        q_td=utils.tree_map(torch.sub, q_target, q_a))


def get_value_outs(value_net_out, q_net_out, target_value_net_out, target_q_net_out,
                   rollout, pi_logits, discount, lambda_=DEFAULT_TD_LAMBDA,
                   nonlinear_transform=False, categorical_value=False, max_abs_value=None,
                   drop_last=True, adv_ema_state=None, adv_ema_fn=None,
                   td_ema_state=None, td_ema_fn=None, axis_name=None,
                   *, sampled_q=None, target_sampled_q=None, stable=False):
    if (adv_ema_state is None) != (adv_ema_fn is None) or (td_ema_state is None) != (td_ema_fn is None):
        raise ValueError('Each EMA state must be supplied together with its MovingAverage.')
    rewards, actions = rollout.rewards, rollout.actions
    if isinstance(rollout, types.ActorRollout):
        env_discounts, mu_logits = rollout.discounts, rollout.logits
    else:
        env_discounts = 1.0-rollout.is_terminal.float()
        if getattr(rollout, 'discounts', None) is not None:
            # HR supplies gamma**actual_ticks. Terminal transitions always stop.
            env_discounts = env_discounts * rollout.discounts
        if rollout.behaviour_agent_out is None:
            raise ValueError('Behaviour policy outputs are required for importance sampling.')
        mu_logits = rollout.behaviour_agent_out['logits']
    values, q_values = extract_scalar_values_from_net_out(value_net_out, q_net_out, pi_logits,
        categorical_value, max_abs_value, nonlinear_transform, stable=stable)
    if target_value_net_out is None and target_q_net_out is None:
        target_values, target_q_values = values, q_values
    else:
        target_values, target_q_values = extract_scalar_values_from_net_out(target_value_net_out,
            target_q_net_out, pi_logits, categorical_value, max_abs_value, nonlinear_transform, stable=stable)
    if drop_last:
        rewards, env_discounts = rewards[:-1], env_discounts[:-1]
    if rewards.shape != values[:-1].shape or env_discounts.shape != rewards.shape:
        raise ValueError('Expected values [T+1,B], rewards and discounts [T,B].')
    actions = utils.tree_map(lambda x: x[:-1], actions)
    rho = importance_weight(utils.tree_map(lambda x: x[:-1], pi_logits),
                            utils.tree_map(lambda x: x[:-1], mu_logits), actions)
    if q_values is not None:
        out = estimate_q_values(rewards, actions, env_discounts, rho, values, target_values,
                                q_values, target_q_values, discount, lambda_,
                                sampled_q=sampled_q, target_sampled_q=target_sampled_q)
    else:
        out = estimate_values(rewards, actions, env_discounts, rho, values, target_values, discount, lambda_)
    if adv_ema_fn is not None:
        adv_ema_state = adv_ema_fn.update_state(out.adv, adv_ema_state, axis_name)
        out.normalized_adv = adv_ema_fn.normalize(out.adv, adv_ema_state)
        out.normalized_qv_adv = utils.tree_map(
            lambda q: adv_ema_fn.normalize(q, adv_ema_state), out.qv_adv)
    else:
        out.normalized_adv = torch.zeros_like(out.adv)
        out.normalized_qv_adv = utils.tree_map(torch.zeros_like, out.qv_adv)
    out.normalized_td = torch.zeros_like(out.td)
    out.normalized_q_td = utils.tree_map(torch.zeros_like, out.q_td)
    if td_ema_fn is not None:
        td = out.q_td if q_values is not None else out.td
        td_ema_state = td_ema_fn.update_state(td, td_ema_state, axis_name)
        normalized = td_ema_fn.normalize(td, td_ema_state, subtract_mean=False)
        if q_values is not None:
            out.normalized_q_td = normalized
        else:
            out.normalized_td = normalized
    return out, adv_ema_state, td_ema_state


def value_loss_from_target(value_net_out, value_target, nonlinear_transform=False,
                           categorical_value=False, max_abs_value=None):
    if nonlinear_transform:
        value_target = signed_hyperbolic(value_target)
    if categorical_value:
        probs = scalar_to_categorical_value(value_net_out.shape[-1], value_target, max_abs_value)
        return -(probs*value_net_out.log_softmax(-1)).sum(-1)
    return 0.5*(value_net_out.squeeze(-1)-value_target).square()


def value_loss_from_td(value_net_out, td, nonlinear_transform=False,
                       categorical_value=False, max_abs_value=None):
    values = get_values_from_net_outs(value_net_out, categorical_value, max_abs_value, nonlinear_transform)
    return value_loss_from_target(value_net_out, (values+td).detach(),
                                  nonlinear_transform, categorical_value, max_abs_value)
