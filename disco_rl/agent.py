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

"""PyTorch agents with differentiable Disco inner-loop updates."""
from dataclasses import dataclass
import numpy as np
import torch
from ml_collections import config_dict
from disco_rl import types, utils, optimizers
from disco_rl.networks import nets
from disco_rl.update_rules import actor_critic, disco, policy_gradient

@dataclass(frozen=True)
class LearnerState:
    params: dict
    opt_state: optimizers.AdamState
    meta_state: types.MetaState


class Agent:
    def __init__(self, *, single_observation_spec, single_action_spec, agent_settings,
                 batch_axis_name=None, device='cpu'):
        self.settings = agent_settings
        self.single_observation_spec = single_observation_spec
        self.single_action_spec = single_action_spec
        self._batch_axis_name = batch_axis_name
        self.device = torch.device(device)
        if single_action_spec.shape or not np.issubdtype(single_action_spec.dtype, np.integer):
            raise ValueError('Agent requires a scalar discrete action spec.')
        utils.get_num_actions_from_spec(single_action_spec)
        rules = {'disco': disco.DiscoUpdateRule, 'actor_critic': actor_critic.ActorCritic,
                 'policy_gradient': policy_gradient.PolicyGradientUpdate}
        self.update_rule = rules[agent_settings.update_rule_name](**agent_settings.update_rule)
        self._network = nets.get_network(agent_settings.net_settings.name,
            action_spec=single_action_spec, out_spec=self.update_rule.flat_output_spec(single_action_spec),
            model_out_spec=self.update_rule.model_output_spec(single_action_spec),
            **agent_settings.net_settings.net_args)
        self._optimizer = optimizers.Adam(self.settings.learning_rate, self.settings.max_abs_update)

    def _dummy_obs(self, batch_size):
        return utils.zeros_like_spec(self.single_observation_spec, (batch_size,), self.device)

    def _dummy_act(self, batch_size):
        return torch.zeros(batch_size, dtype=torch.long, device=self.device)

    def _dummy_should_reset(self, batch_size):
        return torch.zeros(batch_size, dtype=torch.bool, device=self.device)

    def initial_actor_state(self, rng=None):
        # The supplied policy torso is feedforward; its dynamics LSTM is action-conditional.
        return {}

    def initial_learner_state(self, rng_key=0):
        params, _ = self._network.init(rng_key, self._dummy_obs(1), self._dummy_should_reset(1))
        meta_state = self.update_rule.init_meta_state(rng_key, params)
        return LearnerState(params, self._optimizer.init(params), utils.to_tensor(meta_state, self.device))

    @torch.no_grad()
    def actor_step(self, actor_params, rng, timestep, actor_state):
        timestep = utils.to_tensor(timestep, self.device)
        should_reset = timestep.step_type == 2
        outs, next_state = self._network.one_step(actor_params, actor_state, timestep.observation, should_reset)
        actions = torch.multinomial(outs['logits'].softmax(-1), 1,
            generator=utils.make_generator(rng, self.device)).squeeze(-1)
        return types.ActorTimestep(timestep.observation, actions, timestep.reward,
            ~should_reset, outs, actor_state, outs['logits']), next_state

    def unroll_net(self, agent_net_params, agent_net_state, rollout):
        reset = rollout.discounts == 0
        return self._network.unroll(agent_net_params, agent_net_state, rollout.observations, reset)

    def _inputs(self, rollout, agent_out):
        return types.UpdateRuleInputs(observations=rollout.observations, actions=rollout.actions,
            rewards=rollout.rewards[1:], is_terminal=rollout.discounts[1:] == 0,
            behaviour_agent_out=rollout.agent_outs, agent_out=agent_out)

    def _loss(self, agent_net_params, agent_net_state, meta_state, rollout, meta_out, is_meta_training):
        agent_out, new_state = self.unroll_net(agent_net_params, agent_net_state, rollout)
        inputs = self._inputs(rollout, agent_out)
        hp = self.settings.hyper_params.to_dict()
        loss, log = self.update_rule.agent_loss(inputs, meta_out, hp, backprop=is_meta_training)
        loss_no_meta, log_no_meta = self.update_rule.agent_loss_no_meta(inputs, meta_out, hp)
        masks = rollout.discounts[:-1] > 0
        total = ((loss+loss_no_meta)*masks).sum() / (masks.sum()+1e-8)
        logs = {k: v.mean() for k, v in (log_no_meta | log).items()}
        return total, (meta_state, new_state, dict(total_loss=total, **logs))

    def learner_step(self, rng, rollout, learner_state, agent_net_state, update_rule_params,
                     is_meta_training=False, value_out=None):
        rollout = utils.to_tensor(rollout, self.device)
        agent_out, _ = self.unroll_net(learner_state.params, agent_net_state, rollout)
        inputs = self._inputs(rollout, agent_out)
        inputs.value_out = value_out
        # Frozen update rules need no graph through the meta-network.
        with torch.set_grad_enabled(is_meta_training):
            meta_out, new_meta_state = self.update_rule.unroll_meta_net(
                meta_params=update_rule_params, params=learner_state.params, state=agent_net_state,
                meta_state=learner_state.meta_state, rollout=inputs,
                hyper_params=self.settings.hyper_params.to_dict(), unroll_policy_fn=self._network.unroll,
                rng=rng, axis_name=self._batch_axis_name)
        # Separate differentiation variables keep meta targets fixed for the inner
        # partial derivative, while preserving their dependence in outer gradients.
        loss_params = {k: p.clone() for k, p in learner_state.params.items()}
        loss, (_, last_state, logs) = self._loss(loss_params, agent_net_state,
            learner_state.meta_state, rollout, meta_out, is_meta_training)
        gradients = torch.autograd.grad(loss, tuple(loss_params.values()), create_graph=is_meta_training)
        grads = {k: utils.mean_across_workers(g, self._batch_axis_name)
                 for k, g in zip(loss_params, gradients)}
        updates, opt_state = self._optimizer.update(grads, learner_state.opt_state, learner_state.params)
        params = optimizers.apply_updates(learner_state.params, updates)
        logs.update(global_gradient_norm=utils.global_norm(grads), global_update_norm=utils.global_norm(updates),
                    meta_out=meta_out)
        if not is_meta_training:
            params = {k: p.detach().requires_grad_() for k, p in params.items()}
            opt_state, new_meta_state, last_state = utils.detach((opt_state, new_meta_state, last_state))
        return LearnerState(params, opt_state, new_meta_state), last_state, utils.detach(logs)


def get_settings_disco():
  """Disco-103 setting."""
  return config_dict.ConfigDict(
      dict(
          # discovered objective
          hyper_params=dict(
              pi_cost=1.0,
              y_cost=1.0,
              z_cost=1.0,
              value_cost=0.2,
              aux_policy_cost=1.0,
              target_params_coeff=0.9,
              value_fn_td_lambda=0.95,
              discount_factor=0.997,
          ),
          update_rule_name='disco',
          update_rule=dict(
              net=config_dict.ConfigDict(
                  dict(
                      name='lstm',
                      prediction_size=600,
                      hidden_size=256,
                      embedding_size=(16, 1),
                      policy_target_channels=(16,),
                      policy_channels=(16, 2),
                      output_stddev=0.3,
                      aux_stddev=0.3,
                      policy_target_stddev=0.3,
                      state_stddev=1.0,
                      meta_rnn_kwargs=dict(
                          policy_channels=(16, 2),
                          embedding_size=(16,),
                          pred_embedding_size=(16, 1),
                          hidden_size=128,
                      ),
                      input_option=disco.get_input_option(),
                  )
              ),
              value_discount=0.997,
              num_bins=601,
              max_abs_value=300.0,
          ),
          # optimizer.
          learning_rate=0.0003,
          max_abs_update=1.0,
          # agent network.
          net_settings=dict(
              name='mlp',
              net_args=dict(
                  dense=(512, 512),
                  model_arch_name='lstm',
                  head_w_init_std=1e-2,
                  model_kwargs=dict(
                      head_mlp_hiddens=(128,),
                      lstm_size=128,
                  ),
              ),
          ),
      )
  )


def get_settings_actor_critic():
  """Actor-Critic setting."""
  return config_dict.ConfigDict(
      dict(
          hyper_params=dict(
              discount_factor=0.997,
              vtrace_lambda=0.95,
              entropy_cost=0.2,
              pg_cost=1.0,
              value_cost=0.5,
          ),
          update_rule_name='actor_critic',
          update_rule=config_dict.ConfigDict(
              dict(
                  categorical_value=True,
                  num_bins=601,
                  max_abs_value=300.0,
                  nonlinear_value_transform=True,
                  normalize_adv=False,
                  normalize_td=False,
              )
          ),
          # optimizer.
          learning_rate=5e-4,
          max_abs_update=1.0,
          # agent network.
          net_settings=dict(
              name='mlp',
              net_args=dict(
                  dense=(64, 32, 32),
                  model_arch_name='lstm',
                  head_w_init_std=1e-2,
                  model_kwargs=dict(
                      head_mlp_hiddens=(64,),
                      lstm_size=64,
                  ),
              ),
          ),
      ),
  )
