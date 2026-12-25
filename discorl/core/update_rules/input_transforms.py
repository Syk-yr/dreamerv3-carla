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

"""PyTorch preprocessing of update-rule features."""
import torch
from torch import nn
from discorl.core import utils

class InputTransform:
    def __call__(self, x, actions, policy, axis):
        raise NotImplementedError

class SelectByAction(InputTransform):
    def __call__(self, x, actions, policy, axis):
        return utils.batch_lookup(x, actions)

class PiWeightedAvg(InputTransform):
    def __call__(self, x, actions, policy, axis):
        return (x * policy.unsqueeze(-1)).sum(dim=2)

class EmaNorm(nn.Module):
    def __init__(self, decay_rate, eps=1e-6, eps_root=1e-12, axis=None,
                 cross_replica_axis=None, cross_replica_axis_index_groups=None,
                 data_format='channels_last', name=None):
        super().__init__()
        if cross_replica_axis_index_groups is not None:
            raise ValueError('Use a distributed process group instead of replica index groups.')
        self.decay, self.eps, self.eps_root = decay_rate, eps, eps_root
        self.axis, self.cross_replica_axis = axis, cross_replica_axis
        self.channel_index = -1 if data_format in ('channels_last', 'N...C') else 1
        self.register_buffer('m1', torch.tensor(0.0))
        self.register_buffer('m2', torch.tensor(0.0))
        self.register_buffer('decay_product', torch.tensor(1.0))

    def forward(self, inputs):
        channel = self.channel_index % inputs.ndim
        axis = tuple(self.axis) if self.axis is not None else tuple(i for i in range(inputs.ndim) if i != channel)
        m1 = utils.mean_across_workers(inputs.mean(axis, keepdim=True), self.cross_replica_axis)
        m2 = utils.mean_across_workers(inputs.square().mean(axis, keepdim=True), self.cross_replica_axis)
        m1 = self.decay * self.m1.to(inputs) + (1-self.decay) * m1
        m2 = self.decay * self.m2.to(inputs) + (1-self.decay) * m2
        decay_product = self.decay_product.to(inputs) * self.decay
        self.m1, self.m2, self.decay_product = m1.detach(), m2.detach(), decay_product.detach()
        mean, square_mean = m1 / (1-decay_product), m2 / (1-decay_product)
        variance = (square_mean - mean.square()).clamp_min(0)
        return (inputs - mean) / ((variance+self.eps_root).sqrt() + self.eps)

class Normalize(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = EmaNorm(0.99, axis=(0, 1))

    def forward(self, x, actions, policy, axis):
        self.norm.cross_replica_axis = axis
        return self.norm(x)


def td_pair(x):
    return torch.cat((x[:-1], x[1:]), dim=-1)


def signed_hyperbolic(x, eps=1e-3):
    return x.sign() * ((x.abs()+1).sqrt()-1) + eps*x


def tx_factory(fn):
    return lambda: lambda x, actions, policy, axis: fn(x)

_TRANSFORM_FNS = {
    'identity': lambda x: x,
    'softmax': lambda x: x.softmax(-1),
    'max_a': lambda x: x.amax(dim=2),
    'stop_grad': lambda x: x.detach(),
    'clip': lambda x: x.clamp(-2, 2),
    'sign': torch.sign,
    'drop_last': lambda x: x[:-1],
    'td_pair': td_pair,
    'sign_log': lambda x: x.sign() * x.abs().log1p(),
    'sign_hyp': signed_hyperbolic,
    'masks_to_discounts': lambda x: 1.0-x.float(),
}
TRANSFORMS = {'select_a': SelectByAction, 'pi_weighted_avg': PiWeightedAvg,
              'normalize': Normalize, **{k: tx_factory(v) for k, v in _TRANSFORM_FNS.items()}}
