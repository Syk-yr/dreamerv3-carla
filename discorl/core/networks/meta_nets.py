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

"""Disco103 meta-networks and strict NumPy checkpoint conversion."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from discorl.core import utils
from discorl.core.networks.action_models import LSTMCell, LSTMState, mlp, init_linear
from discorl.core.update_rules import input_transforms


def _multi_level_extract_by_attr_or_key(x, keys):
    for key in keys.split('/'):
        if x is None:
            raise ValueError(f'Missing input while reading {keys}.')
        x = getattr(x, key) if hasattr(x, key) else x[key]
    return x


def _construct_input(inputs, input_option, y_net, z_net, policy_net, axis_name=None, transforms=None):
    time, batch = inputs.is_terminal.shape
    actions = inputs.actions[:-1]
    policy = inputs.agent_out['logits'].softmax(-1).detach()
    num_actions = policy.shape[2]
    def preprocess(configs, prefix, kind):
        result = []
        for i, config in enumerate(configs):
            x = _multi_level_extract_by_attr_or_key(inputs, config.source)
            if (config.source.startswith('extra_from_rule') and 'target_out' not in config.source) or config.source == 'extra_from_rule/target_out/q':
                x = x.unsqueeze(-1)
            for j, tx in enumerate(config.transforms):
                if tx == 'y_net':
                    x = y_net(x)
                elif tx == 'z_net':
                    x = z_net(x)
                elif callable(tx):
                    x = tx(x)
                else:
                    fn = transforms[f'{kind}_{i}_{j}'] if transforms is not None else input_transforms.TRANSFORMS[tx]()
                    x = fn(x, actions, policy, axis_name)
            result.append(x.reshape(*prefix, -1))
        return result
    base = preprocess(input_option.base, (time, batch), 'base')
    action_emb = None
    if input_option.action_conditional:
        conditional = preprocess(input_option.action_conditional, (time, batch, num_actions), 'action')
        conditional.append(torch.nn.functional.one_hot(actions.long(), num_actions).to(policy.dtype).unsqueeze(-1))
        action_emb = policy_net(torch.cat(conditional, dim=-1))
        base.extend((action_emb.mean(dim=2), utils.batch_lookup(action_emb, actions)))
    return torch.cat(base, dim=-1), action_emb


class ActionPoolNet(nn.Module):
    """Kernel-one convolutions with a pooled action context."""
    def __init__(self, input_size, channels):
        super().__init__()
        layers = []
        for size in channels:
            layer = nn.Linear(2 * input_size, size)
            init_linear(layer)
            layers.append(layer)
            input_size = size
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        for layer in self.layers:
            average = x.mean(dim=2, keepdim=True).expand_as(x)
            x = layer(torch.cat((x, average), dim=-1)).relu()
        return x


class InputEncoder(nn.Module):
    def __init__(self, input_option, prediction_size, embedding_size, policy_channels, example):
        super().__init__()
        self.input_option = input_option
        self.y_net = mlp(prediction_size, embedding_size)
        self.z_net = mlp(prediction_size, embedding_size)
        self.transforms = {}
        self.norms = nn.ModuleDict()
        for kind, configs in (('base', input_option.base), ('action', input_option.action_conditional)):
            for i, config in enumerate(configs):
                for j, tx in enumerate(config.transforms):
                    if tx in ('y_net', 'z_net') or callable(tx):
                        continue
                    fn = input_transforms.TRANSFORMS[tx]()
                    key = f'{kind}_{i}_{j}'
                    if isinstance(fn, nn.Module):
                        self.norms[key] = fn
                    self.transforms[key] = fn
        with torch.no_grad():
            x, action = _construct_input(example, input_option, self.y_net, self.z_net, lambda x: x)
        if action is not None:
            self.policy_net = ActionPoolNet(action.shape[-1], policy_channels)
            self.output_size = x.shape[-1] - 2*action.shape[-1] + 2*policy_channels[-1]
            self.action_size = policy_channels[-1]
        else:
            self.policy_net = nn.Identity()
            self.output_size, self.action_size = x.shape[-1], 0

    def forward(self, inputs, axis_name=None):
        return _construct_input(inputs, self.input_option, self.y_net, self.z_net,
                                self.policy_net, axis_name, self.transforms)


class MetaNet(nn.Module):
    pass


class MetaLSTM(nn.Module):
    def __init__(self, input_option, policy_channels, embedding_size, pred_embedding_size,
                 hidden_size, prediction_size, example):
        super().__init__()
        self.encoder = InputEncoder(input_option, prediction_size, pred_embedding_size, policy_channels, example)
        self.embedding = mlp(self.encoder.output_size + 1 + pred_embedding_size[-1], embedding_size)
        self.core = LSTMCell(embedding_size[-1], hidden_size)

    def initial_state(self):
        return self.core.initial_state()

    def output(self, state):
        return state.hidden

    def unroll(self, inputs, meta_out, state, axis_name=None):
        x, _ = self.encoder(inputs, axis_name)
        x = torch.cat((x, meta_out['meta_input_emb'], self.encoder.y_net(meta_out['y'].softmax(-1))), dim=-1)
        pooled = utils.mean_across_workers(self.embedding(x).mean(dim=(0, 1)), axis_name)
        return self.core(pooled, state)[1]


class LSTM(MetaNet):
    def __init__(self, hidden_size, embedding_size, prediction_size, meta_rnn_kwargs,
                 input_option, input_example, policy_channels=(16, 2),
                 policy_target_channels=(128,), policy_target_stddev=None,
                 output_stddev=None, aux_stddev=None, state_stddev=None, name=None):
        super().__init__()
        del name
        self.encoder = InputEncoder(input_option, prediction_size, embedding_size, policy_channels, input_example)
        self.trajectory = LSTMCell(self.encoder.output_size, hidden_size)
        self.meta_rnn = MetaLSTM(input_option=input_option, prediction_size=prediction_size,
                                example=input_example, **meta_rnn_kwargs)
        self.state_projection = nn.Linear(self.meta_rnn.core.hidden_size, hidden_size)
        self.meta_input = nn.Linear(hidden_size, 1)
        self.y_head = nn.Linear(hidden_size, prediction_size)
        self.z_head = nn.Linear(hidden_size, prediction_size)
        self.policy_target = ActionPoolNet(hidden_size+self.encoder.action_size, policy_target_channels)
        self.pi_head = nn.Linear(policy_target_channels[-1], 1)
        for layer, std in ((self.state_projection, state_stddev), (self.meta_input, output_stddev),
                           (self.y_head, aux_stddev), (self.z_head, aux_stddev), (self.pi_head, policy_target_stddev)):
            init_linear(layer, std)

    def initial_state(self):
        return self.meta_rnn.initial_state()

    def forward(self, inputs, state=None, axis_name=None):
        if state is None:
            state = self.initial_state()
        x, policy_emb = self.encoder(inputs, axis_name)
        time, batch = x.shape[:2]
        carry = self.trajectory.initial_state(batch)
        reverse_outputs = []
        for t in range(time-1, -1, -1):
            reset = inputs.is_terminal[t].bool().unsqueeze(-1)
            carry = LSTMState(*(torch.where(reset, torch.zeros_like(s), s) for s in carry))
            output, carry = self.trajectory(x[t], carry)
            reverse_outputs.append(output)
        x = torch.stack(reverse_outputs[::-1]) * self.state_projection(state.hidden)
        num_actions = inputs.agent_out['logits'].shape[-1]
        action_x = x.unsqueeze(2).expand(-1, -1, num_actions, -1)
        if policy_emb is not None:
            action_x = torch.cat((action_x, policy_emb), dim=-1)
        meta_out = dict(pi=self.pi_head(self.policy_target(action_x)).squeeze(-1),
                        y=self.y_head(x), z=self.z_head(x), meta_input_emb=self.meta_input(x))
        return meta_out, self.meta_rnn.unroll(inputs, meta_out, state, axis_name)

    def checkpoint_mapping(self):
        mapping = {}
        def linear(source, destination, conv=False):
            mapping[source+'/w'] = (destination+'.weight', conv)
            mapping[source+'/b'] = (destination+'.bias', False)
        def mlp_map(source, destination, module):
            linears = [(str(i), m) for i, m in enumerate(module) if isinstance(m, nn.Linear)]
            for i, (index, _) in enumerate(linears):
                linear(f'{source}/~/linear_{i}', f'{destination}.{index}')
        def pool_map(source, destination, module):
            for i in range(len(module.layers)):
                suffix = f'_{i}' if i else ''
                linear(f'{source}/conv1_d{suffix}', f'{destination}.layers.{i}', True)
        for i, dest in enumerate(('state_projection', 'meta_input', 'y_head', 'z_head', 'pi_head')):
            linear('lstm/linear'+(f'_{i}' if i else ''), dest)
        linear('lstm/lstm/linear', 'trajectory.linear')
        mlp_map('lstm/mlp', 'encoder.y_net', self.encoder.y_net)
        mlp_map('lstm/mlp_1', 'encoder.z_net', self.encoder.z_net)
        pool_map('lstm/sequential', 'encoder.policy_net', self.encoder.policy_net)
        pool_map('lstm/sequential_1', 'policy_target', self.policy_target)
        prefix = 'lstm/~/meta_lstm/~unroll/'
        linear(prefix+'lstm/linear', 'meta_rnn.core.linear')
        mlp_map(prefix+'mlp', 'meta_rnn.encoder.y_net', self.meta_rnn.encoder.y_net)
        mlp_map(prefix+'mlp_1', 'meta_rnn.encoder.z_net', self.meta_rnn.encoder.z_net)
        mlp_map(prefix+'mlp_2', 'meta_rnn.embedding', self.meta_rnn.embedding)
        pool_map(prefix+'sequential', 'meta_rnn.encoder.policy_net', self.meta_rnn.encoder.policy_net)
        return mapping

    def load_checkpoint(self, path):
        path = Path(path)
        if path.suffix == '.npz':
            mapping = self.checkpoint_mapping()
            expected = self.state_dict()
            converted = {}
            with np.load(path, allow_pickle=False) as archive:
                missing, extra = set(mapping)-set(archive.files), set(archive.files)-set(mapping)
                if missing or extra:
                    raise ValueError(f'Checkpoint keys mismatch: missing={sorted(missing)}, unexpected={sorted(extra)}')
                for source, (destination, conv) in mapping.items():
                    array = archive[source]
                    if conv:
                        if array.ndim != 3 or array.shape[0] != 1:
                            raise ValueError(f'Expected a kernel-one convolution: {source} {array.shape}')
                        array = array[0]
                    if source.endswith('/w'):
                        array = array.T
                    if array.shape != tuple(expected[destination].shape):
                        raise ValueError(f'Shape mismatch for {source}: {array.shape} != {tuple(expected[destination].shape)}')
                    if not np.issubdtype(array.dtype, np.floating) or not np.isfinite(array).all():
                        raise ValueError(f'Invalid floating-point weights: {source}')
                    converted[destination] = torch.as_tensor(array.copy()).to(expected[destination])
            self.load_state_dict(converted, strict=True)
        else:
            state = torch.load(path, map_location='cpu', weights_only=True)
            self.load_state_dict(state.get('meta_model', state), strict=True)
        return self

    def save_checkpoint(self, path):
        torch.save({k: v.detach().cpu() for k, v in self.state_dict().items()}, path)
