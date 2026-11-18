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

"""Policy networks with explicit parameters for differentiable inner updates."""
import math
import torch
from torch import nn
from torch.func import functional_call
from disco_rl import types, utils
from disco_rl.networks import action_models

class MLPHeadNet(nn.Module):
    def __init__(self, out_spec, action_spec=None, head_w_init_std=None,
                 model_out_spec=None, model_arch_name=None, model_kwargs=None,
                 module_name=None, *, input_size, dense):
        super().__init__()
        del module_name
        self.out_spec = out_spec
        self.torso = action_models.mlp(input_size, tuple(dense))
        embedding_size = tuple(dense)[-1] if dense else input_size
        self.heads = nn.ModuleDict({key: action_models.mlp(embedding_size, (math.prod(spec.shape),), head_w_init_std)
                                   for key, spec in out_spec.items()})
        self.model = action_models.get_action_model(model_arch_name, action_spec=action_spec,
            out_spec=model_out_spec, input_size=embedding_size, **(model_kwargs or {})) if model_out_spec else None

    def forward(self, inputs, should_reset=None):
        del should_reset
        # Sorted keys match the original pytree flatten order.
        leaves = utils.tree_leaves(inputs)
        dtype = next(self.parameters()).dtype
        x = torch.cat([x.flatten(1).to(dtype) for x in leaves], dim=-1)
        embedding = self.torso(x)
        out = {key: head(embedding).reshape(embedding.shape[0], *self.out_spec[key].shape)
               for key, head in self.heads.items()}
        if self.model is not None:
            out.update(self.model(embedding))
        return out

class MLP(MLPHeadNet):
    pass


class PolicyNetwork:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.module = None

    def init(self, rng, observations, should_reset=None):
        observations = utils.to_tensor(observations)
        leaves = utils.tree_leaves(observations)
        input_size = sum(math.prod(x.shape[1:]) for x in leaves)
        with torch.random.fork_rng(devices=[]):
            if rng is not None:
                torch.manual_seed(rng.initial_seed() if isinstance(rng, torch.Generator) else int(rng))
            module = MLP(input_size=input_size, **self.kwargs).to(leaves[0].device)
        self.module = module
        return dict(module.named_parameters()), {}

    def one_step(self, params, state, observations, should_reset=None):
        if self.module is None:
            raise RuntimeError('Call network.init before applying it.')
        device = next(iter(params.values())).device
        out = functional_call(self.module, params, (utils.to_tensor(observations, device), should_reset), strict=True)
        return out, state

    def unroll(self, params, state, observations, should_reset=None):
        leaves = utils.tree_leaves(observations)
        time, batch = leaves[0].shape[:2]
        flat = utils.tree_map(lambda x: x.reshape(time * batch, *x.shape[2:]), observations)
        out, state = self.one_step(params, state, flat, should_reset)
        return utils.tree_map(lambda x: x.reshape(time, batch, *x.shape[1:]), out), state


def get_network(name, *args, **kwargs):
    if name != 'mlp':
        raise ValueError(f'Unknown network: {name}')
    return PolicyNetwork(*args, **kwargs)
