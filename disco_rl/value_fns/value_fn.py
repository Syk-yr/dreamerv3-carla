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

"""Independent value function used by meta-training."""
from dataclasses import replace
import numpy as np
import torch
from disco_rl import optimizers, types, utils
from disco_rl.networks import nets
from disco_rl.value_fns import value_utils

class ValueFunction:
    def __init__(self, config, axis_name=None):
        self.config, self.axis_name = config, axis_name
        self._value_fn = nets.get_network(config.net, out_spec={'value': types.ArraySpec((1,), np.float32)},
                                          module_name='value_fn', **config.net_args)
        self._value_opt = optimizers.Adam(config.learning_rate, config.max_abs_update)
        self._adv_ema = utils.MovingAverage(torch.zeros(()), config.ema_decay, config.ema_eps)
        self._td_ema = utils.MovingAverage(torch.zeros(()), config.ema_decay, config.ema_eps)

    def initial_state(self, rng, dummy_observation):
        params, state = self._value_fn.init(rng, dummy_observation, None)
        return types.ValueState(params, state, self._value_opt.init(params),
                                self._adv_ema.init_state(), self._td_ema.init_state())

    def get_value_outs(self, value_state, rollout, target_logits):
        net_out, _ = self._value_fn.unroll(value_state.params, value_state.state, rollout.observations)
        # Actor rewards arrive with the next observation. Align before computing targets.
        inputs = types.UpdateRuleInputs(observations=rollout.observations, actions=rollout.actions,
            rewards=rollout.rewards[1:], is_terminal=rollout.discounts[1:] == 0,
            agent_out=rollout.agent_outs, behaviour_agent_out=rollout.agent_outs)
        out, adv_state, td_state = value_utils.get_value_outs(net_out['value'], None, None, None,
            inputs, target_logits, self.config.discount_factor, self.config.td_lambda,
            nonlinear_transform=True, drop_last=False, adv_ema_state=value_state.adv_ema_state,
            adv_ema_fn=self._adv_ema, td_ema_state=value_state.td_ema_state,
            td_ema_fn=self._td_ema, axis_name=self.axis_name)
        return out, net_out['value'], adv_state, td_state

    def update(self, value_state, rollout, target_logits):
        out, net_out, adv_state, td_state = self.get_value_outs(value_state, rollout, target_logits)
        losses = value_utils.value_loss_from_td(net_out[:-1], out.normalized_td.detach())
        loss = self.config.outer_value_cost * losses.mean()
        grads = torch.autograd.grad(loss, tuple(value_state.params.values()))
        grads = {k: utils.mean_across_workers(g, self.axis_name) for k, g in zip(value_state.params, grads)}
        updates, opt_state = self._value_opt.update(grads, value_state.opt_state)
        params = {k: (v+updates[k]).detach().requires_grad_() for k, v in value_state.params.items()}
        state = replace(value_state, params=params, opt_state=utils.detach(opt_state),
                        adv_ema_state=utils.detach(adv_state), td_ema_state=utils.detach(td_state))
        return state, utils.detach(out), utils.detach(dict(value_loss=loss, value_td=out.td,
                                                          value_normalized_td=out.normalized_td))
