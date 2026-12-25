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
