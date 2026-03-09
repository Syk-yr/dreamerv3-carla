from time import time

import numpy as np
import torch
from tensordict.tensordict import TensorDict
from trainer.base import Trainer
from agent.rule_agent import RuleAgentv2
import math
import os
from utils.buffer import *
from Algorithm.STORM.utils import save_step
from Algorithm.STORM.utils import save_episodes
def to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.cpu().detach().numpy()
    elif isinstance(x, dict):
        return {k: to_numpy(v) for k, v in x.items()}
    elif isinstance(x, list):
        return [to_numpy(v) for v in x] # 保持列表结构
    else:
        return x

class OnlineTrainer(Trainer):
	"""Trainer class for single-task online TD-MPC2 training."""

	def __init__(self, *args, **kwargs):
		super().__init__(*args, **kwargs)
		self._step = 0
		self._ep_idx = 0
		self._start_time = time()

	def common_metrics(self):
		"""Return a dictionary of current metrics."""
		elapsed_time = time() - self._start_time
		return dict(
			step=self._step,
			episode=self._ep_idx,
			elapsed_time=elapsed_time,
			steps_per_second=self._step / elapsed_time
		)

	@torch.no_grad()
	def eval(self):
		if not self.cfg.mpc:
			save_dir = os.path.join(self.cfg.work_dir, f"eval_pi")
		else:
			save_dir = os.path.join(self.cfg.work_dir, f"eval_mpc")
		os.makedirs(save_dir, exist_ok=True)
		print(f"Eval data will be saved to: {save_dir}")
		cache = load_episodes(save_dir, limit=1)

		ep_rewards, ep_successes = np.zeros(self.env.num_envs),np.zeros(self.env.num_envs)
		obs, done, ep_reward, t = self.env.reset(), False, 0, 0
		steps = np.zeros(self.env.num_envs)
		episode = 0
		while True:
			action, _, _ = self.agent.act(obs, t0=(steps == 0), eval_mode=True)
			action_np = to_numpy(action)
			action_np,_ = self.env.envs[0].ttc(action_np)
			# 2. 环境步进
			next_obs, reward, done, info = self.env.step([action_np])
			save_step((obs,reward, done, info, [action_np]),cache)
			steps += 1
			ep_reward += reward
			# ep_successes += info["success"]
			obs = next_obs
			if done.any():
				for env_id in range(self.env.num_envs):
					if done[env_id]:
						episode += 1
						save_episodes(save_dir, {episode: cache[env_id]})
						if episode == self.cfg.eval_episodes:
							return
						print(f'eps: {episode}; ep step: {steps[env_id]};  ep reward: {ep_rewards[env_id]}')
						ep_rewards[env_id] = 0
						steps[env_id] = 0
						cache[env_id] = {}

	def to_td(self, obs, action=None, reward=None, terminated=None):
		"""Creates a TensorDict for a new episode."""
		if isinstance(obs, dict):
			obs = {k: torch.tensor(v).unsqueeze(0).cpu() for k, v in obs.items()}
			obs = TensorDict(obs, batch_size=(), device='cpu')
		else:
			obs = torch.tensor(obs).unsqueeze(0).cpu()
		if action is None:
			action = torch.full_like(self.env.rand_act(), float('nan'))
		if reward is None:
			reward = torch.tensor(float('nan'))
		if terminated is None:
			terminated = torch.tensor(float('nan'))
		td = TensorDict(
			obs=obs,
			action=action.unsqueeze(0),
			reward=torch.tensor(reward,dtype=torch.float32).unsqueeze(0),
			terminated=torch.tensor(terminated,dtype=torch.float32).unsqueeze(0),
		batch_size=(1,))
		return td

	def run_episode(self, train_metrics):
		done = False
		obs = self.env.reset()
		self._tds = [self.to_td(obs)]
		while not done:
			if self._step < 3000:
				action, logp= self.pid_controller.agent()
				action = torch.tensor(action[0])
			else:
				action = self.env.rand_act()
			obs, reward, done, info = self.env.step(action.cpu().numpy())
			self._tds.append(self.to_td(obs, action, reward, done))
			self._step += 1
		rewards = torch.tensor([td["reward"] for td in self._tds[1:]])
		train_metrics.update(
			episode_reward=rewards.sum(),
			episode_success=info["success"],
		)
		train_metrics.update(self.common_metrics())
		self.logger.log(train_metrics, "train")
		self.logger.log({
			'return': train_metrics['episode_reward'],
			'episode_length': len(self._tds[1:]),
			'success': train_metrics['episode_success'],
			'success_subtasks': info.get('success_subtasks', None),
			'step': self._step,
		}, "pretrain")
		self._ep_idx = self.buffer.add(torch.cat(self._tds))
		return train_metrics

	def train(self):
		"""Train a TD-MPC2 agent."""
		train_metrics, done, eval_next = {}, True, False
		self.pid_controller =  RuleAgentv2(self.env)
		while self._step <= 3000:
			train_metrics = self.run_episode(train_metrics)

		num_updates = 100
		print("Pretraining agent on seed data...")
		for _ in range(num_updates):
			_train_metrics = self.agent.update(self.buffer)
			train_metrics.update(_train_metrics)
		done = False
		obs = self.env.reset()
		self._tds = [self.to_td(obs)]
		while self._step <= self.cfg.steps:
			# Reset environment
			if done:
				if self._step > 0:
					# if info['terminated'] and not self.cfg.episodic:
					# 	raise ValueError('Termination detected but you are not in episodic mode. ' \
					# 	'Set `episodic=true` to enable support for terminations.')
					train_metrics.update(
						episode_reward=torch.tensor([td['reward'] for td in self._tds[1:]]).sum(),
						episode_success=info['success'],
						episode_length=len(self._tds),
						episode_terminated=done)
					train_metrics.update(self.common_metrics())
					self.logger.log(train_metrics, 'train')
					self._ep_idx = self.buffer.add(torch.cat(self._tds))

				obs = self.env.reset()
				self._tds = [self.to_td(obs)]

			# Collect experience
			action = self.agent.act(obs, t0=len(self._tds)==1)
			obs, reward, done, info = self.env.step(action.cpu().numpy())
			self._tds.append(self.to_td(obs, action, reward, done))

			# Update agent
			if self._step % 2 == 0:
				_train_metrics = self.agent.update(self.buffer)
				train_metrics.update(_train_metrics)
			self._step += 1

			if self._step % 5000 == 0:
				self.logger.save_agent(self.agent, self._step)

		self.logger.finish(self.agent)
