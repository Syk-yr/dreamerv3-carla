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

"""DiscoRL update rule."""

from ml_collections import config_dict
from torch.func import functional_call
from pathlib import Path

import numpy as np
import torch
from discorl.core import types
from discorl.core import utils
from discorl.core.networks import meta_nets
from discorl.core.update_rules import base
from discorl.core.value_fns import value_utils


class DiscoUpdateRule(base.UpdateRule):
  """Discoved update rule, as described in the paper."""

  def __init__(
      self,
      net: config_dict.ConfigDict,
      value_discount: float,
      max_abs_value: float,
      num_bins: int,
      moving_average_decay: float = 0.99,
      moving_average_eps: float = 1e-6,
  ) -> None:
    """The meta-network constructor."""
    super().__init__()
    self._prediction_size = net.prediction_size
    self._value_discount = value_discount
    self._max_abs_value = max_abs_value
    self._num_bins = num_bins

    # Exponential moving averages.
    self._adv_ema = utils.MovingAverage(
        torch.zeros(()), decay=moving_average_decay, eps=moving_average_eps
    )
    self._td_ema = utils.MovingAverage(
        torch.zeros(()), decay=moving_average_decay, eps=moving_average_eps
    )

    self._net_config = dict(net)
    if self._net_config.get('name') != 'lstm':
      raise ValueError(f"Invalid network: {self._net_config.get('name')}")
    self.init_params(0)

  def init_params(self, rng=0):
    dummy = self._get_dummy_input(include_behaviour_out=True, include_agent_adv=True)
    with torch.random.fork_rng(devices=[]):
      if rng is not None:
        # Only CPU tensors are initialized here. Do not reset rollout RNGs on CUDA.
        seed = rng.initial_seed() if isinstance(rng, torch.Generator) else int(rng)
        torch.random.default_generator.manual_seed(seed)
      self.meta_net = meta_nets.LSTM(**self._net_config, input_example=dummy)
    return dict(self.meta_net.named_parameters()), self.meta_net.initial_state()

  def load_checkpoint(self, path=None, device='cpu'):
    if path is None:
      path = Path(__file__).resolve().parents[1] / 'checkpoint' / 'disco_103.npz'
    self.meta_net.to(device).load_checkpoint(path)
    return dict(self.meta_net.named_parameters()), self.meta_net.initial_state()

  def save_checkpoint(self, path):
    self.meta_net.save_checkpoint(path)

  def init_meta_state(
      self,
      rng: int | torch.Generator,
      params: types.AgentParams,
  ) -> types.MetaState:
    """Create meta_state."""
    del rng
    device = next(iter(params.values())).device
    self.meta_net.to(device)
    meta_rnn_state = self.meta_net.initial_state()
    meta_state = dict(
        rnn_state=meta_rnn_state,
        adv_ema_state=self._adv_ema.init_state(),
        td_ema_state=self._td_ema.init_state(),
        target_params=params,
    )
    return meta_state

  def flat_output_spec(
      self, single_action_spec: types.ActionSpec
  ) -> types.Specs:
    return dict(
        logits=utils.get_logits_specs(single_action_spec),
        y=types.ArraySpec((self._prediction_size,), np.float32),
    )

  def model_output_spec(
      self, single_action_spec: types.ActionSpec
  ) -> types.Specs:
    return dict(
        z=types.ArraySpec((self._prediction_size,), np.float32),
        aux_pi=utils.get_logits_specs(single_action_spec),
        q=types.ArraySpec((self._num_bins,), np.float32),
    )

  def unroll_meta_net(
      self,
      meta_params: types.MetaParams,
      params: types.AgentParams,
      state: types.NetworkState,
      meta_state: types.MetaState,
      rollout: types.UpdateRuleInputs,
      hyper_params: types.HyperParams,
      unroll_policy_fn: types.AgentUnrollFn,
      rng: int | torch.Generator,
      axis_name: str | None = None,
  ) -> tuple[types.UpdateRuleOuts, types.MetaState]:
    del rng
    t, b = rollout.rewards.shape
    if rollout.actions.shape != (t + 1, b) or rollout.is_terminal.shape != (t, b):
      raise ValueError('Expected rewards/terminals [T,B] and actions [T+1,B].')


    # Unroll the target policy.
    target_out, _ = unroll_policy_fn(
        meta_state['target_params'],
        state,
        rollout.observations,
        rollout.should_reset_mask_fwd,
    )

    # TD-value targets.
    value_outs, adv_ema_state, td_ema_state = value_utils.get_value_outs(
        value_net_out=None,
        target_value_net_out=None,
        q_net_out=rollout.agent_out['q'],
        target_q_net_out=target_out['q'],
        rollout=rollout,
        pi_logits=rollout.agent_out['logits'],
        discount=self._value_discount,
        lambda_=hyper_params['value_fn_td_lambda'],
        nonlinear_transform=True,
        categorical_value=True,
        max_abs_value=self._max_abs_value,
        drop_last=False,
        adv_ema_state=meta_state['adv_ema_state'],
        adv_ema_fn=self._adv_ema,
        td_ema_state=meta_state['td_ema_state'],
        td_ema_fn=self._td_ema,
        stable=hyper_params.get('stable_values', False),
        axis_name=axis_name,
    )

    # Apply the meta-network.
    rollout.extra_from_rule = dict(
        v_scalar=value_outs.value,
        adv=value_outs.adv,
        normalized_adv=value_outs.normalized_adv,
        q=value_outs.target_q_value,
        qv_adv=value_outs.qv_adv,
        normalized_qv_adv=value_outs.normalized_qv_adv,
        target_out=target_out,
    )
    meta_out, new_rnn_state = functional_call(
        self.meta_net, (meta_params, dict(self.meta_net.named_buffers())),
        (rollout, meta_state['rnn_state'], axis_name), strict=True,
    )

    # Enrich the meta-net's outputs with the value function's outputs.
    meta_out['rho'] = value_outs.rho
    meta_out['q_target'] = value_outs.q_target
    meta_out['adv'] = value_outs.adv
    meta_out['normalized_adv'] = value_outs.normalized_adv
    meta_out['qv_adv'] = value_outs.qv_adv
    meta_out['normalized_qv_adv'] = value_outs.normalized_qv_adv
    meta_out['q_value'] = value_outs.q_value
    meta_out['q_td'] = value_outs.q_td
    meta_out['normalized_q_td'] = value_outs.normalized_q_td
    meta_out['target_out'] = target_out

    # Update the meta state.
    new_meta_state = meta_state | dict(
        rnn_state=new_rnn_state,
        adv_ema_state=adv_ema_state,
        td_ema_state=td_ema_state,
    )

    # Update target params.
    coeff = hyper_params['target_params_coeff']
    new_meta_state['target_params'] = utils.tree_map(
        lambda old, new: old * coeff + (1.0 - coeff) * new,
        meta_state['target_params'],
        params,
    )

    return meta_out, new_meta_state

  def agent_loss(
      self,
      rollout: types.UpdateRuleInputs,
      meta_out: types.UpdateRuleOuts,
      hyper_params: types.HyperParams,
      backprop: bool,
  ) -> tuple[torch.Tensor, types.UpdateRuleLog]:
    """Defines an agent loss."""
    t, b = rollout.rewards.shape
    if rollout.actions.shape != (t + 1, b) or rollout.is_terminal.shape != (t, b):
      raise ValueError('Expected rewards/terminals [T,B] and actions [T+1,B].')


    # Parse the agent's output.
    agent_out, actions = utils.tree_map(
        lambda x: x[:-1], (rollout.agent_out, rollout.actions)
    )
    logits = agent_out['logits']
    y = agent_out['y']
    z = agent_out['z']
    z_a = utils.batch_lookup(agent_out['z'], actions)

    # Parse the meta-net's output.
    pi_hat = meta_out['pi']
    y_hat = meta_out['y']
    z_hat = meta_out['z']
    if not backprop:
      pi_hat, y_hat, z_hat = utils.detach((pi_hat, y_hat, z_hat))

    # Compute losses.
    pi_loss_per_step = utils.categorical_kl(pi_hat, logits)
    y_loss_per_step = utils.categorical_kl(y_hat, y)
    z_loss_per_step = utils.categorical_kl(z_hat, z_a)

    # Compute auxiliary 1-step policy prediction loss.
    aux_pi = rollout.agent_out['aux_pi'][:-1]  # [T, B, A, A]
    aux_pi_a = utils.batch_lookup(aux_pi, actions)  # [T, B, A]
    aux_policy_target = rollout.agent_out['logits'][1:]  # [T, B, A]
    aux_policy_loss_per_step = utils.categorical_kl(
        utils.detach(aux_policy_target), aux_pi_a
    )
    # Mask out terminal states.
    aux_policy_loss_per_step = aux_policy_loss_per_step * (1.0 - rollout.is_terminal.float())

    # Compute total loss.
    total_loss_per_step = (
        hyper_params['pi_cost'] * pi_loss_per_step
        + hyper_params['y_cost'] * y_loss_per_step
        + hyper_params['z_cost'] * z_loss_per_step
        + hyper_params['aux_policy_cost'] * aux_policy_loss_per_step
    )

    log = dict(
        logits=torch.mean(logits),
        y=torch.mean(y),
        z=torch.mean(z),
        entropy=torch.mean(utils.entropy(logits)),
        y_entropy=torch.mean(utils.entropy(y)),
        z_entropy=torch.mean(utils.entropy(z_a)),
        pi_loss=torch.mean(pi_loss_per_step),
        aux_kl_loss=torch.mean(aux_policy_loss_per_step),
        pi_hat=torch.mean(pi_hat),
        y_hat=torch.mean(y_hat),
        z_hat=torch.mean(z_hat),
        pi_hat_entropy=torch.mean(utils.entropy(pi_hat)),
        aux_policy_entropy=torch.mean(utils.entropy(aux_pi_a)),
        aux_target_entropy=torch.mean(
            utils.entropy(aux_policy_target)
        ),
    )
    return total_loss_per_step, log

  def agent_loss_no_meta(
      self,
      rollout: types.UpdateRuleInputs,
      meta_out: types.UpdateRuleOuts | None,
      hyper_params: types.HyperParams,
  ) -> tuple[torch.Tensor, types.UpdateRuleLog]:
    """Value losses that do not interfere with meta-gradient."""
    assert meta_out is not None
    td = meta_out['q_td']

    q_a = utils.batch_lookup(rollout.agent_out['q'], rollout.actions)[:-1]
    value_loss_per_step = value_utils.value_loss_from_td(
        value_net_out=q_a,
        td=utils.detach(td),
        nonlinear_transform=True,
        categorical_value=True,
        max_abs_value=self._max_abs_value,
    )
    loss_per_step = value_loss_per_step * hyper_params['value_cost']

    log = dict(
        q_target=torch.mean(meta_out['q_target']),
        agent_q_mean=torch.mean(meta_out['q_value']),
        q_loss=torch.mean(value_loss_per_step),
        td=torch.mean(meta_out['q_td']),
        normalized_td=torch.mean(meta_out['normalized_q_td']),
    )
    return loss_per_step, log


def get_input_option() -> types.MetaNetInputOption:
  """Returns the input option for the meta-network.

  Detailed description can be found in the paper.

  Returns:
    The input option for the meta-network.
  """
  return types.MetaNetInputOption(
      base=(
          types.TransformConfig(
              source='agent_out/logits',
              transforms=('drop_last', 'softmax', 'stop_grad', 'select_a'),
          ),
          types.TransformConfig(
              source='behaviour_agent_out/logits',
              transforms=('drop_last', 'softmax', 'stop_grad', 'select_a'),
          ),
          types.TransformConfig(source='rewards', transforms=('sign_log',)),
          types.TransformConfig(
              source='is_terminal',
              transforms=('masks_to_discounts',),
          ),
          types.TransformConfig(
              source='extra_from_rule/v_scalar',
              transforms=('sign_log', 'td_pair', 'stop_grad'),
          ),
          types.TransformConfig(
              source='extra_from_rule/adv', transforms=('sign_log', 'stop_grad')
          ),
          types.TransformConfig(
              source='extra_from_rule/normalized_adv', transforms=('stop_grad',)
          ),
          types.TransformConfig(
              source='extra_from_rule/target_out/logits',
              transforms=('drop_last', 'softmax', 'stop_grad', 'select_a'),
          ),
          types.TransformConfig(
              source='agent_out/y', transforms=('softmax', 'y_net', 'td_pair')
          ),
          types.TransformConfig(
              source='extra_from_rule/target_out/y',
              transforms=('softmax', 'y_net', 'td_pair'),
          ),
          types.TransformConfig(
              source='agent_out/z',
              transforms=('drop_last', 'softmax', 'z_net', 'select_a'),
          ),
          types.TransformConfig(
              source='agent_out/z',
              transforms=('softmax', 'z_net', 'pi_weighted_avg', 'td_pair'),
          ),
          types.TransformConfig(
              source='agent_out/z',
              transforms=('softmax', 'z_net', 'max_a', 'td_pair'),
          ),
          types.TransformConfig(
              source='extra_from_rule/target_out/z',
              transforms=('drop_last', 'softmax', 'z_net', 'select_a'),
          ),
          types.TransformConfig(
              source='extra_from_rule/target_out/z',
              transforms=('softmax', 'z_net', 'pi_weighted_avg', 'td_pair'),
          ),
          types.TransformConfig(
              source='extra_from_rule/target_out/z',
              transforms=('softmax', 'z_net', 'max_a', 'td_pair'),
          ),
      ),
      action_conditional=(
          types.TransformConfig(
              source='agent_out/logits',
              transforms=('drop_last', 'softmax', 'stop_grad'),
          ),
          types.TransformConfig(
              source='behaviour_agent_out/logits',
              transforms=('drop_last', 'softmax', 'stop_grad'),
          ),
          types.TransformConfig(
              source='extra_from_rule/target_out/logits',
              transforms=('drop_last', 'softmax', 'stop_grad'),
          ),
          types.TransformConfig(
              source='agent_out/z', transforms=('drop_last', 'softmax', 'z_net')
          ),
          types.TransformConfig(
              source='extra_from_rule/target_out/z',
              transforms=('drop_last', 'softmax', 'z_net'),
          ),
          types.TransformConfig(
              source='extra_from_rule/q',
              transforms=('sign_log', 'drop_last', 'stop_grad'),
          ),
          types.TransformConfig(
              source='extra_from_rule/qv_adv',
              transforms=('sign_log', 'drop_last', 'stop_grad'),
          ),
          types.TransformConfig(
              source='extra_from_rule/normalized_qv_adv',
              transforms=('drop_last', 'stop_grad'),
          ),
      ),
  )
