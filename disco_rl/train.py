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

"""Train a policy with Disco103, or meta-train the update rule on Catch."""
import argparse
from dataclasses import fields, is_dataclass
import json
from pathlib import Path
import torch
from disco_rl import agent, optimizers, types, utils
from disco_rl.environments.jittable_envs import CatchTorchEnvironment, get_config_catch
from disco_rl.networks.action_models import LSTMState
from disco_rl.value_fns.value_fn import ValueFunction


def collect_rollout(learner, params, env, env_state, timestep, actor_state, length, generator):
    """Collect T transitions plus a bootstrap observation without skipping actions."""
    steps = []
    for _ in range(length):
        step, actor_state = learner.actor_step(params, generator, timestep, actor_state)
        steps.append(step)
        env_state, timestep = env.step(env_state, step.actions)
    bootstrap, _ = learner.actor_step(params, generator, timestep, actor_state)
    steps.append(bootstrap)
    rollout = types.ActorRollout.from_timestep(utils.tree_stack(steps))
    return rollout, env_state, timestep, actor_state


def detach_learner(state):
    return agent.LearnerState({k: p.detach().requires_grad_() for k, p in state.params.items()},
                              utils.detach(state.opt_state), utils.detach(state.meta_state))


def _pack(value):
    if is_dataclass(value):
        return {'record_type': type(value).__name__, 'fields': {f.name: _pack(getattr(value, f.name)) for f in fields(value)}}
    if isinstance(value, LSTMState):
        return {'record_type': 'LSTMState', 'fields': {'hidden': _pack(value.hidden), 'cell': _pack(value.cell)}}
    if isinstance(value, dict):
        return {k: _pack(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_pack(v) for v in value)
    return value.detach().cpu() if isinstance(value, torch.Tensor) else value


def _unpack(value):
    if isinstance(value, dict):
        if 'record_type' in value:
            records = {c.__name__: c for c in (agent.LearnerState, optimizers.AdamState,
                types.EmaState, types.ValueState, types.EnvironmentTimestep, LSTMState)}
            return records[value['record_type']](**{k: _unpack(v) for k, v in value['fields'].items()})
        return {k: _unpack(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_unpack(v) for v in value)
    return value


def save_training_checkpoint(path, learner, state, *, step=0, meta_optimizer=None, value_state=None, extra=None):
    """Save tensors and builtin containers only; loading uses weights_only=True."""
    payload = dict(format_version=1, step=step, meta_model=learner.update_rule.meta_net.state_dict(),
                   learner=_pack(state), value_state=_pack(value_state), extra=_pack(extra))
    if meta_optimizer is not None:
        payload['meta_optimizer'] = meta_optimizer.state_dict()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    torch.save(_pack(payload), temporary)
    temporary.replace(path)


def load_training_checkpoint(path, learner, *, meta_optimizer=None):
    payload = torch.load(path, map_location=learner.device, weights_only=True)
    if payload.get('format_version') != 1:
        raise ValueError('Unsupported training checkpoint version.')
    learner.update_rule.meta_net.load_state_dict(payload['meta_model'], strict=True)
    state = detach_learner(_unpack(payload['learner']))
    # Validate policy architecture before running any environment steps.
    learner._network.module.load_state_dict(state.params, strict=True)
    if meta_optimizer is not None and 'meta_optimizer' in payload:
        meta_optimizer.load_state_dict(payload['meta_optimizer'])
    value_state = _unpack(payload.get('value_state'))
    if value_state is not None:
        value_state.params = {k: p.detach().requires_grad_() for k, p in value_state.params.items()}
    return state, payload['step'], value_state, _unpack(payload.get('extra'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('agent', 'meta'), default='agent')
    parser.add_argument('--checkpoint', type=Path, help='Original .npz or converted .pt update-rule weights.')
    parser.add_argument('--from-scratch', action='store_true', help='Initialize the update rule randomly.')
    parser.add_argument('--resume', type=Path, help='Resume a training checkpoint produced by this command.')
    parser.add_argument('--output', type=Path, default=Path('disco_training.pt'))
    parser.add_argument('--steps', type=int, default=100, help='Number of additional policy/meta updates.')
    parser.add_argument('--unroll-length', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--meta-unroll', type=int, default=2, help='Differentiable inner updates per meta update.')
    parser.add_argument('--meta-learning-rate', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--log-every', type=int, default=10)
    args = parser.parse_args(argv)
    if min(args.steps, args.unroll_length, args.batch_size, args.meta_unroll, args.threads, args.log_every) < 1:
        parser.error('Step counts, lengths, threads and batch size must be positive.')
    if args.from_scratch and (args.checkpoint or args.resume):
        parser.error('--from-scratch cannot be combined with --checkpoint or --resume.')
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    env = CatchTorchEnvironment(args.batch_size, get_config_catch(), args.device)
    learner = agent.Agent(single_observation_spec=env.single_observation_spec(),
        single_action_spec=env.single_action_spec(), agent_settings=agent.get_settings_disco(), device=args.device)
    if args.from_scratch:
        learner.update_rule.init_params(args.seed)
    state = learner.initial_learner_state(args.seed)
    if not args.from_scratch and not args.resume:
        learner.update_rule.load_checkpoint(args.checkpoint, args.device)
    meta_params = dict(learner.update_rule.meta_net.named_parameters())
    meta_optimizer = torch.optim.Adam(meta_params.values(), lr=args.meta_learning_rate) if args.mode == 'meta' else None
    value_fn, value_state = None, None
    if args.mode == 'meta':
        config = types.ValueFnConfig(net='mlp', net_args=dict(dense=(64,64)), learning_rate=3e-4,
            max_abs_update=1.0, discount_factor=0.997, td_lambda=0.95, outer_value_cost=0.5)
        value_fn = ValueFunction(config)
        value_state = value_fn.initial_state(args.seed+1, learner._dummy_obs(1))
    env_state, timestep = env.reset(args.seed)
    actor_state, first_step = {}, 0
    generator = utils.make_generator(args.seed+2, args.device)
    if args.resume:
        state, first_step, restored_value, extra = load_training_checkpoint(args.resume, learner, meta_optimizer=meta_optimizer)
        if extra is not None:
            if extra['mode'] != args.mode or extra['batch_size'] != args.batch_size:
                parser.error('Resume requires the saved mode and batch size.')
            env_state.state = extra['env_state'].to(args.device)
            env_state.rng.set_state(extra['env_rng'].cpu())
            timestep = utils.to_tensor(extra['timestep'], args.device)
            generator.set_state(extra['actor_rng'].cpu())
        if restored_value is not None:
            value_state = restored_value
    for step in range(first_step+1, first_step+args.steps+1):
        rewards = []
        terminals = []
        for _ in range(args.meta_unroll if args.mode == 'meta' else 1):
            rollout, env_state, timestep, actor_state = collect_rollout(learner, state.params,
                env, env_state, timestep, actor_state, args.unroll_length, generator)
            state, _, logs = learner.learner_step(None, rollout, state, {}, meta_params, args.mode == 'meta')
            rewards.append(rollout.rewards[1:])
            terminals.append(rollout.discounts[1:] == 0)
        if args.mode == 'meta':
            # Evaluate the updated policy on fresh transitions for the outer objective.
            rollout, env_state, timestep, actor_state = collect_rollout(learner, state.params,
                env, env_state, timestep, actor_state, args.unroll_length, generator)
            outs, _ = learner.unroll_net(state.params, {}, rollout)
            value_state, value_out, _ = value_fn.update(value_state, rollout, outs['logits'].detach())
            pg = utils.differentiable_policy_gradient_loss(outs['logits'][:-1], rollout.actions[:-1],
                                                          value_out.normalized_adv, False)
            masks = (rollout.discounts[:-1] > 0).float()
            outer_loss = ((pg - 0.01*utils.entropy(outs['logits'][:-1]))*masks).sum() / masks.sum().clamp_min(1)
            meta_optimizer.zero_grad(set_to_none=True)
            grads = torch.autograd.grad(outer_loss, tuple(meta_params.values()), allow_unused=True)
            for parameter, grad in zip(meta_params.values(), grads):
                parameter.grad = grad
            norm = torch.nn.utils.clip_grad_norm_(meta_params.values(), 1.0, error_if_nonfinite=True)
            meta_optimizer.step()
            logs.update(outer_loss=outer_loss.detach(), meta_gradient_norm=norm.detach())
            state = detach_learner(state)
        if step == first_step+1 or step % args.log_every == 0 or step == first_step+args.steps:
            completed = sum(int(x.sum()) for x in terminals)
            report = {'step': step, 'mode': args.mode, 'loss': float(logs['total_loss']),
                      'gradient_norm': float(logs['global_gradient_norm']), 'episodes': completed,
                      'mean_return': sum(float(x.sum()) for x in rewards)/max(completed,1)}
            if args.mode == 'meta':
                report.update(outer_loss=float(logs['outer_loss']), meta_gradient_norm=float(logs['meta_gradient_norm']))
            print(json.dumps(report), flush=True)
    extra = dict(mode=args.mode, batch_size=args.batch_size, env_state=env_state.state,
                 env_rng=env_state.rng.get_state(), actor_rng=generator.get_state(), timestep=timestep)
    save_training_checkpoint(args.output, learner, state, step=step,
                             meta_optimizer=meta_optimizer, value_state=value_state, extra=extra)
    print(f'Saved {args.output.resolve()}', flush=True)

if __name__ == '__main__':
    main()
