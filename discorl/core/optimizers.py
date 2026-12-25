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

"""Functional Adam with a detached denominator for higher-order training."""
from dataclasses import dataclass
import torch
from discorl.core import utils

@dataclass
class AdamState:
    count: int
    mu: dict
    nu: dict

class Adam:
    def __init__(self, learning_rate=1.0, max_abs_update=None, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.clip = learning_rate, max_abs_update
        self.b1, self.b2, self.eps = b1, b2, eps

    def init(self, params):
        return AdamState(0, utils.tree_map(torch.zeros_like, params), utils.tree_map(torch.zeros_like, params))

    def update(self, grads, state, params=None):
        count = state.count + 1
        mu = utils.tree_map(lambda g, m: self.b1*m + (1-self.b1)*g, grads, state.mu)
        nu = utils.tree_map(lambda g, v: self.b2*v + (1-self.b2)*g.square(), grads, state.nu)
        def scale(m, v):
            delta = (m / (1-self.b1**count)) / ((v.detach() / (1-self.b2**count)).sqrt() + self.eps)
            if self.clip is not None:
                delta = delta.clamp(-self.clip, self.clip)
            return -self.lr * delta
        return utils.tree_map(scale, mu, nu), AdamState(count, mu, nu)


def scale_by_adam_sg_denom(b1=0.9, b2=0.999, eps=1e-8):
    # Positive gradient rescaling, matching the original standalone transform.
    return Adam(learning_rate=-1.0, b1=b1, b2=b2, eps=eps)


def apply_updates(params, updates):
    return utils.tree_map(torch.add, params, updates)
