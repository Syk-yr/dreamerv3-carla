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

"""Batch tensor-native environments on CPU or CUDA."""
from dataclasses import dataclass
import numpy as np
import torch
from dm_env import specs
from disco_rl import types, utils
from disco_rl.environments import base

@dataclass
class EnvState:
    state: torch.Tensor
    rng: torch.Generator


def _to_env_timestep(obs, reward, is_terminal):
    return types.EnvironmentTimestep(observation={'observation': obs.float()},
        reward=reward.float(), step_type=torch.where(is_terminal, 2, 1))


class BatchedJittableEnvironment(base.Environment):
    def __init__(self, env_class, batch_size, env_settings, device='cpu'):
        if batch_size < 1:
            raise ValueError('batch_size must be positive.')
        self.batch_size, self.device = batch_size, torch.device(device)
        self._env = env_class(**dict(env_settings))
        self._single_action_spec = specs.BoundedArray((), np.int32, 0, self._env.num_actions-1)
        obs = self._env.render(self._env.initial_state(0))
        self._single_observation_spec = {'observation': specs.Array(tuple(obs.shape), np.float32)}

    def reset(self, rng_key=0):
        rng = utils.make_generator(rng_key, self.device)
        if rng is None:
            rng = torch.Generator(device=self.device).seed()
            rng = utils.make_generator(rng, self.device)
        state = self._env.initial_state(rng, self.batch_size, self.device)
        timestep = _to_env_timestep(self._env.render(state), self._env.reward(state), self._env.is_terminal(state))
        timestep.step_type = torch.zeros(self.batch_size, dtype=torch.long, device=self.device)
        return EnvState(state, rng), timestep

    def step(self, state, actions):
        actions = torch.as_tensor(actions, device=self.device)
        if actions.shape != (self.batch_size,) or torch.any((actions < 0) | (actions >= self._env.num_actions)):
            raise ValueError('Invalid batched actions.')
        new_state = self._env.step(state.rng, state.state, actions)
        terminal, reward = self._env.is_terminal(new_state), self._env.reward(new_state)
        initial = self._env.episode_reset(state.rng, new_state)
        next_state = torch.where(terminal.unsqueeze(-1), initial, new_state)
        return EnvState(next_state, state.rng), _to_env_timestep(self._env.render(next_state), reward, terminal)

    def single_action_spec(self):
        return self._single_action_spec

    def single_observation_spec(self):
        return self._single_observation_spec
