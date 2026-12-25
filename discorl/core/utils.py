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

"""Tensor trees, probability losses, and running statistics for PyTorch."""
from collections.abc import Mapping
from dataclasses import fields, is_dataclass
import numpy as np
import torch
import torch.distributed as dist
from discorl.core import types


def tree_map(fn, tree, *others):
    if tree is None:
        return None
    if is_dataclass(tree) and not isinstance(tree, type):
        return type(tree)(**{f.name: tree_map(fn, getattr(tree, f.name),
            *(getattr(o, f.name) for o in others)) for f in fields(tree)})
    if isinstance(tree, Mapping):
        return {k: tree_map(fn, v, *(o[k] for o in others)) for k, v in tree.items()}
    if isinstance(tree, (tuple, list)):
        values = [tree_map(fn, v, *(o[i] for o in others)) for i, v in enumerate(tree)]
        return type(tree)(*values) if hasattr(tree, '_fields') else type(tree)(values)
    return fn(tree, *others)


def tree_leaves(tree):
    if tree is None:
        return []
    if isinstance(tree, Mapping):
        return [leaf for k in sorted(tree) for leaf in tree_leaves(tree[k])]
    if isinstance(tree, (tuple, list)):
        return [leaf for item in tree for leaf in tree_leaves(item)]
    if is_dataclass(tree):
        return [leaf for f in fields(tree) for leaf in tree_leaves(getattr(tree, f.name))]
    return [tree]


def tree_stack(elems, axis=0):
    if not elems:
        raise ValueError('Cannot stack an empty sequence.')
    return tree_map(lambda *xs: torch.stack([torch.as_tensor(x) for x in xs], dim=axis), *elems)


def detach(tree):
    return tree_map(lambda x: x.detach() if isinstance(x, torch.Tensor) else x, tree)


def to_tensor(tree, device=None):
    return tree_map(lambda x: torch.as_tensor(x, device=device), tree)


def tensor_dtype(dtype):
    if isinstance(dtype, torch.dtype):
        return dtype
    return torch.from_numpy(np.empty((), dtype=dtype)).dtype


def make_generator(seed=None, device='cpu'):
    if isinstance(seed, torch.Generator):
        return seed
    if seed is None:
        return None
    return torch.Generator(device=device).manual_seed(int(seed))


def mean_across_workers(x, axis_name=None):
    if axis_name is None:
        return x
    if not dist.is_initialized():
        raise RuntimeError('Initialize torch.distributed before requesting cross-worker means.')
    from torch.distributed.nn.functional import all_reduce
    return all_reduce(x) / dist.get_world_size()


def shard_across_devices(data, devices):
    if not devices:
        raise ValueError('At least one device is required.')
    n = len(devices)
    for x in tree_leaves(data):
        if x.shape[0] % n:
            raise ValueError('Leading dimension must be divisible by the device count.')
    return [tree_map(lambda x, i=i, device=device: torch.tensor_split(torch.as_tensor(x), n)[i].to(device), data)
            for i, device in enumerate(devices)]


def gather_from_devices(data):
    if isinstance(data, list):
        return tree_map(lambda *xs: torch.cat([x.cpu() for x in xs], dim=0), *data)
    return tree_map(lambda x: x.detach().cpu().reshape(-1, *x.shape[2:]), data)


def batch_lookup(table, index, num_dims=2):
    del num_dims
    index = torch.as_tensor(index, device=table.device).long()
    if table.shape[:index.ndim] != index.shape:
        raise ValueError(f'Incompatible lookup shapes: {table.shape}, {index.shape}')
    tail = table.shape[index.ndim + 1:]
    gather_index = index.reshape(*index.shape, 1, *([1] * len(tail)))
    gather_index = gather_index.expand(*index.shape, 1, *tail)
    return torch.gather(table, index.ndim, gather_index).squeeze(index.ndim)


def broadcast_specs(specs, n, replace=False):
    return tree_map(lambda s: s.replace(shape=(n,) + s.shape[int(replace):]), specs)


def cast_to_single_precision(tree_like, cast_ints=True, host_data=False):
    def cast(x):
        if not isinstance(x, (np.ndarray, torch.Tensor)):
            return x
        if host_data:
            x = x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
            return x.astype(np.float32) if np.issubdtype(x.dtype, np.floating) else (
                x.astype(np.int32) if cast_ints and x.dtype == np.int64 else x)
        x = torch.as_tensor(x)
        return x.float() if x.is_floating_point() else (
            x.int() if cast_ints and x.dtype == torch.int64 else x)
    return tree_map(cast, tree_like)


def get_num_actions_from_spec(spec):
    if np.any(spec.minimum != 0):
        raise ValueError('Discrete action indices must start at zero.')
    return int(spec.maximum - spec.minimum + 1)


def get_logits_specs(spec, with_batch_dim=False):
    return types.ArraySpec((get_num_actions_from_spec(spec),), np.float32)


def zeros_like_spec(spec, prepend_shape=(), device=None):
    return tree_map(lambda s: torch.zeros(*prepend_shape, *s.shape,
        dtype=tensor_dtype(s.dtype), device=device) if prepend_shape or s.shape else
        torch.zeros((), dtype=tensor_dtype(s.dtype), device=device), spec)


def categorical_kl(target_logits, logits):
    target_logp = target_logits.log_softmax(-1)
    return (target_logp.exp() * (target_logp - logits.log_softmax(-1))).sum(-1)


def entropy(logits):
    logp = logits.log_softmax(-1)
    return -(logp.exp() * logp).sum(-1)


def differentiable_policy_gradient_loss(logits_t, a_t, adv_t, backprop):
    adv_t = adv_t if backprop else adv_t.detach()
    return -batch_lookup(logits_t.log_softmax(-1), a_t) * adv_t


def global_norm(tree):
    return torch.stack([x.square().sum() for x in tree_leaves(tree)]).sum().sqrt()


class MovingAverage:
    def __init__(self, example_tree, decay=0.999, eps=1e-6):
        self._example_tree, self._decay, self._eps = example_tree, decay, eps

    def init_state(self):
        zeros = tree_map(lambda x: torch.zeros((), device=x.device if isinstance(x, torch.Tensor) else None), self._example_tree)
        return types.EmaState(zeros, tree_map(torch.zeros_like, zeros), 1.0)

    def update_state(self, tree_like, state, pmean_axis_name=None):
        def update(moment, x):
            mean = mean_across_workers(x.float().mean(), pmean_axis_name)
            return self._decay * torch.as_tensor(moment, device=x.device) + (1 - self._decay) * mean
        return types.EmaState(tree_map(update, state.moment1, tree_like),
            tree_map(update, state.moment2, tree_map(torch.square, tree_like)),
            state.decay_product * self._decay)

    def _compute_moments(self, state):
        debias = 1 / (1 - state.decay_product)
        mean = tree_map(lambda m: m * debias, state.moment1)
        variance = tree_map(lambda m, v: (m * debias - v.square()).clamp_min(0), state.moment2, mean)
        return mean, variance

    def normalize(self, value, state, subtract_mean=True, root_eps=1e-12):
        mean, variance = self._compute_moments(state)
        return tree_map(lambda m, v, x: (x - m if subtract_mean else x) /
            ((v + root_eps).sqrt() + self._eps), mean, variance, value)
