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

"""Vectorized PyTorch Catch; historical module/class names remain importable."""
import torch
from ml_collections import config_dict
from disco_rl import utils
from disco_rl.environments.wrappers import batched_jittable_env

class _SingleStreamCatch:
    def __init__(self, rows=10, columns=5):
        if rows < 2 or columns < 1:
            raise ValueError('Catch needs at least two rows and one column.')
        self._rows, self._columns = rows, columns

    @property
    def num_actions(self):
        return 3

    def initial_state(self, rng=None, batch_size=None, device='cpu'):
        shape = () if batch_size is None else (batch_size,)
        x = torch.randint(self._columns, shape, generator=utils.make_generator(rng, device), device=device)
        return torch.stack((torch.zeros_like(x), x, torch.full_like(x, self._rows-1),
                            torch.full_like(x, self._columns//2)), dim=-1)

    def episode_reset(self, rng, state):
        batch = state.shape[0] if state.ndim == 2 else None
        return self.initial_state(rng, batch, state.device)

    def step(self, rng, state, action):
        x = (state[...,3]+action-1).clamp(0, self._columns-1)
        return torch.stack((state[...,0]+1, state[...,1], state[...,2], x), dim=-1)

    def is_terminal(self, state):
        return state[...,0] == self._rows-1

    def render(self, state):
        y = torch.arange(self._rows, device=state.device).reshape(self._rows, 1)
        x = torch.arange(self._columns, device=state.device)
        ball = (y == state[...,0,None,None]) & (x == state[...,1,None,None])
        paddle = (y == state[...,2,None,None]) & (x == state[...,3,None,None])
        return (ball | paddle).float().unsqueeze(-1)

    def reward(self, state):
        caught = torch.where(state[...,1] == state[...,3], 1.0, -1.0)
        return torch.where(self.is_terminal(state), caught, 0.0)

class CatchJittableEnvironment(batched_jittable_env.BatchedJittableEnvironment):
    def __init__(self, batch_size, env_settings, device='cpu'):
        super().__init__(_SingleStreamCatch, batch_size, env_settings, device=device)

# Preferred name; the older class name is retained for callers.
CatchTorchEnvironment = CatchJittableEnvironment

def get_config_catch():
    return config_dict.ConfigDict(dict(rows=8, columns=8))
