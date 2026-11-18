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

"""Batch a sequence of CPU environments and return PyTorch tensors."""
import copy
import numpy as np
import torch
from disco_rl import utils
from disco_rl.environments import base
from disco_rl.environments.wrappers.single_stream_env import UnusedEnvState, _to_env_timestep

class BatchedSingleStreamEnvironment(base.Environment):
    def __init__(self, env_class, batch_size, env_settings):
        if batch_size < 1:
            raise ValueError('batch_size must be positive.')
        self.batch_size = batch_size
        rng = np.random.default_rng(env_settings.get('random_seed', 0))
        self._envs = []
        for _ in range(batch_size):
            settings = copy.deepcopy(env_settings)
            if 'random_seed' in settings:
                settings.random_seed = int(rng.integers(0, np.iinfo(np.int32).max))
            self._envs.append(env_class(env_settings=settings))
        self._states = []

    def _stack_states(self):
        return utils.cast_to_single_precision(utils.tree_stack(self._states))

    def reset(self, rng_key=None):
        self._states = [env.reset(rng_key)[1] for env in self._envs]
        return UnusedEnvState(), self._stack_states()

    def step(self, state, actions):
        actions = torch.as_tensor(actions).detach().cpu()
        if actions.shape != (self.batch_size,):
            raise ValueError(f'Expected actions [{self.batch_size}], got {actions.shape}.')
        self._states = [env.step(None, int(a))[1] for env, a in zip(self._envs, actions)]
        return UnusedEnvState(), self._stack_states()

    def single_action_spec(self):
        return self._envs[0].single_action_spec()

    def single_observation_spec(self):
        return self._envs[0].single_observation_spec()
