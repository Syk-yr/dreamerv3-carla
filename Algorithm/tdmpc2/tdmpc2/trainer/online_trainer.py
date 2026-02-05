from time import time

import numpy as np
import torch
from tensordict.tensordict import TensorDict
from trainer.base import Trainer
from agent.rule_agent import RuleAgentv2
import math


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

	def eval(self):
		"""Evaluate a TD-MPC2 agent."""
		ep_rewards, ep_successes, ep_lengths = [], [], []
		for i in range(self.cfg.eval_episodes):
			obs, done, ep_reward, t = self.env.reset(), False, 0, 0
			if self.cfg.save_video:
				self.logger.video.init(self.env, enabled=(i==0))
			while not done:
				torch.compiler.cudagraph_mark_step_begin()
				action = self.agent.act(obs, t0=t==0, eval_mode=True)
				obs, reward, done, info = self.env.step(action.cpu().numpy())
				ep_reward += reward
				t += 1
				if self.cfg.save_video:
					self.logger.video.record(self.env)
			ep_rewards.append(ep_reward)
			ep_successes.append(info['success'])
			ep_lengths.append(t)
			if self.cfg.save_video:
				self.logger.video.save(self._step)
		return dict(
			episode_reward=np.nanmean(ep_rewards),
			episode_success=np.nanmean(ep_successes),
			episode_length= np.nanmean(ep_lengths),
		)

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
