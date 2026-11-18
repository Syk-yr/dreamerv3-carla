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

"""Action-conditional dynamics and checkpoint-compatible LSTM cells."""
from typing import NamedTuple
import math
import torch
from torch import nn
from disco_rl import utils

class LSTMState(NamedTuple):
    hidden: torch.Tensor
    cell: torch.Tensor


def init_linear(layer, stddev=None):
    stddev = stddev if stddev is not None else 1 / math.sqrt(layer.in_features)
    nn.init.trunc_normal_(layer.weight, std=stddev, a=-2*stddev, b=2*stddev)
    nn.init.zeros_(layer.bias)


def mlp(input_size, output_sizes, stddev=None):
    layers = []
    for i, size in enumerate(output_sizes):
        layer = nn.Linear(input_size, int(size))
        init_linear(layer, stddev)
        layers.append(layer)
        if i < len(output_sizes)-1:
            layers.append(nn.ReLU())
        input_size = int(size)
    return nn.Sequential(*layers)


class LSTMCell(nn.Module):
    """IGFO gates and +1 forget bias, preserving the checkpoint equations.

    Implemented with primitive tensor operations to support double backward.
    """
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.linear = nn.Linear(input_size + hidden_size, 4 * hidden_size)
        init_linear(self.linear)

    def initial_state(self, batch_size=None):
        shape = (self.hidden_size,) if batch_size is None else (batch_size, self.hidden_size)
        zeros = self.linear.weight.new_zeros(shape)
        return LSTMState(zeros, zeros.clone())

    def forward(self, inputs, state):
        i, g, f, o = self.linear(torch.cat((inputs, state.hidden), dim=-1)).chunk(4, dim=-1)
        cell = (f + 1).sigmoid() * state.cell + i.sigmoid() * g.tanh()
        hidden = o.sigmoid() * cell.tanh()
        return hidden, LSTMState(hidden, cell)


class LSTMModel(nn.Module):
    def __init__(self, action_spec, out_spec, head_mlp_hiddens, lstm_size, input_size):
        super().__init__()
        self.num_actions = utils.get_num_actions_from_spec(action_spec)
        self.out_spec = out_spec
        self.root = nn.Linear(input_size, lstm_size)
        init_linear(self.root)
        self.action_cond = LSTMCell(self.num_actions, lstm_size)
        self.heads = nn.ModuleDict({key: mlp(lstm_size, (*head_mlp_hiddens, math.prod(spec.shape)))
                                    for key, spec in out_spec.items()})

    def root_embedding(self, state):
        cell = self.root(state.flatten(1))
        return LSTMState(cell.tanh(), cell)

    def model_step(self, embedding):
        batch = embedding.cell.shape[0]
        actions = torch.eye(self.num_actions, device=embedding.cell.device,
                            dtype=embedding.cell.dtype).repeat(batch, 1)
        state = LSTMState(*(x.repeat_interleave(self.num_actions, dim=0) for x in embedding))
        out, _ = self.action_cond(actions, state)
        return {key: head(out).reshape(batch, self.num_actions, *self.out_spec[key].shape)
                for key, head in self.heads.items()}

    def forward(self, state):
        return self.model_step(self.root_embedding(state))


def get_action_model(name, *args, **kwargs):
    if name != 'lstm':
        raise ValueError(f'Invalid model network name {name}.')
    return LSTMModel(*args, **kwargs)
