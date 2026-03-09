from time import time
import math
import numpy as np
import torch
from tensordict.tensordict import TensorDict
from boom.trainer.base import Trainer
from agent.rule_agent import RuleAgentv2
import os
from Algorithm.STORM.utils import *

class OnlineTrainer(Trainer):
    """Trainer class for single-task online training."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._step = 0
        self._ep_idx = 0
        self._start_time = time()
        self._nan_tensor = None
        self.replay_sample_list = []
        self.train_info = []
        

    def common_metrics(self):
        return dict(
            step=self._step,
            episode=self._ep_idx,
            total_time=time() - self._start_time,
        )

    @torch.no_grad()
    def eval(self):
        if self.cfg.eval_pi:
            save_dir = os.path.join(self.cfg.work_dir, f"eval_pi")
        else:
            save_dir = os.path.join(self.cfg.work_dir, f"eval_mpc_180000")
        os.makedirs(save_dir, exist_ok=True)
        print(f"Eval data will be saved to: {save_dir}")
        cache = load_episodes(save_dir, limit=1)

        ep_rewards, ep_successes = np.zeros(self.env.num_envs),np.zeros(self.env.num_envs)
        obs, done, ep_reward, t = self.env.reset(), False, 0, 0
        steps = np.zeros(self.env.num_envs)
        episode = 0
        while True:
            action, _, _ = self.agent.act(obs, t0=(steps == 0), eval_mode=True,use_pi=self.cfg.eval_pi)
            action_np = action.numpy()
            action_np,_ = self.env.envs[0].ttc(action_np)
            # 2. 环境步进
            next_obs, reward, done, info = self.env.step([action_np])
            save_step((obs,reward, done, info, [action_np]),cache)
            steps += 1
            ep_rewards += reward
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

    @torch.no_grad()
    def eval_value(self, n_samples=100):
        mc_ep_rewards, q_values = [], []
        device = self.agent.device

        for _ in range(n_samples):
            obs, done, ep_reward, t = self.env.reset()[0], False, 0, 0
            while not done:
                action, _, _ = self.agent.act(obs, t0=(t == 0), eval_mode=True, use_pi=True)
                obs, reward, done, truncated, _ = self.env.step(action)
                done = done or truncated
                ep_reward += reward * (self.agent.discount ** t)
                t += 1
            mc_ep_rewards.append(ep_reward)

        for _ in range(n_samples):
            obs = self.env.reset()[0]
            action, _, _ = self.agent.act(obs, t0=True, eval_mode=True, use_pi=True)
            task = None
            obs_encoded = self.agent.model.encode(obs.to(device), task)
            q_val = self.agent.model.Q(obs_encoded, action.to(device), task, return_type="avg")
            q_values.append(q_val.item())

        return dict(
            mc_value=np.nanmean(mc_ep_rewards),
            q_value=np.nanmean(q_values),
        )

    def to_td(self, obs, action=None, mu=None, std=None, reward=None):
        """Creates a TensorDict for a new episode."""
        obs = TensorDict(obs, batch_size=(), device="cpu") if isinstance(obs, dict) else obs.unsqueeze(0).cpu()

        if action is None:
            action = self.env.envs[0].rand_act()
        if mu is None:
            mu = action.clone()
        if std is None:
            std = torch.full_like(action, math.exp(self.cfg.log_std_max))
        if reward is None:
            reward = torch.tensor(float("nan"))

        return TensorDict({
            "obs": obs,
            "action": action.unsqueeze(0),
            "mu": mu.unsqueeze(0),
            "std": std.unsqueeze(0),
            "reward": torch.tensor(reward).unsqueeze(0),
        }, batch_size=(1,))
    
    def run_episode(self,train_metrics):
        done = False
        obs = self.env.reset()
        self._tds = [self.to_td(obs)]
        rewards = np.zeros(self.env.num_envs)
        steps = np.zeros(self.env.num_envs)        
        while True:
            # if self._step < 3000:
            action, logp= self.pid_controller.agent()
            action = torch.tensor(action)
            obs, reward, done, info = self.env.step(action.cpu().numpy())
            self._tds.append(self.to_td(obs, action[0], None, None, reward[0]))
            self._step += self.env.num_envs
            steps += self.env.num_envs
            if done.any():
                for i in range(self.env.num_envs):
                    if done[i]:
                        self._ep_idx = self.buffer.add(torch.cat(self._tds))
                        rewards[i] = (torch.concat([td["reward"] for td in self._tds][1:])).sum().numpy()
                        train_metrics.update(
                            episode_reward=rewards[i],
                            episode_success=info[i]["success"],
                        )
                        self._tds = []
                        print(f'eps: {self._ep_idx};  all_steps: {self._step};  ep step: {steps[i]};  ep reward: {rewards[i]}; time: {(time()-self._start_time) / 3600}')
                        self.train_info.append([self._ep_idx, self._step ,steps[i], rewards[i]])
                        np.savetxt(self.cfg.work_dir._str + '/train_info.csv',self.train_info,fmt='%.2f', delimiter=',')
                        steps[i] = 0
                        rewards[i] = 0

                if self._step > 3000:
                    break
                obs = self.env.reset()
                self._tds = [self.to_td(obs)]
    
        train_metrics.update(self.common_metrics())
        self.logger.log(train_metrics, "train")
        self.logger.log({
            'return': train_metrics['episode_reward'],
            'episode_length': len(self._tds),
            'success': train_metrics['episode_success'],
            # 'success_subtasks': info.get('success_subtasks', None),
            'step': self._step,
        }, "results")
        
        return train_metrics

    def train(self):
        train_metrics, done, eval_next = {}, True, False
        episode = 0
        self.pid_controller =  RuleAgentv2(self.env)
        train_metrics = self.run_episode(train_metrics)

        num_updates = 100
        print("Pretraining agent on seed data...")
        for _ in range(num_updates):
            replay_obs, replay_action, replay_mu, replay_std, replay_reward, replay_task = self.buffer.sample()
            replay_sample = (replay_obs, replay_action, replay_mu, replay_std, replay_reward, replay_task)
            _train_metrics = self.agent.update(replay_sample, self._step)
            train_metrics.update(_train_metrics)
        

        done = False
        obs = self.env.reset()
        self._tds = [self.to_td(obs)]
        rewards = np.zeros(self.env.num_envs)
        steps = np.zeros(self.env.num_envs)   

        while self._step <= self.cfg.steps:
            action, mu, std = self.agent.act(obs, t0=(len(self._tds) == 1))
            obs, reward, done, info = self.env.step([action.numpy()])
            self._tds.append(self.to_td(obs, action, mu, std, reward[0]))
            steps += self.env.num_envs
            if done.any():
                for i in range(self.env.num_envs):  
                    rewards[i] = (torch.concat([td["reward"] for td in self._tds][1:])).sum().numpy()
                    train_metrics.update(
                        episode_reward=rewards[i],
                        episode_success=info[i]["success"],
                    )
                    train_metrics.update(self.common_metrics())
                    self.logger.log(train_metrics, "train")
                    self.logger.log({
                        'return': train_metrics['episode_reward'],
                        'episode_length': len(self._tds),
                        'success': train_metrics['episode_success'],
                        # 'success_subtasks': info.get('success_subtasks', None),
                        'step': self._step,
                    }, "results")
                    self._ep_idx = self.buffer.add(torch.cat(self._tds))

                    print(f'eps: {self._ep_idx};  all_steps: {self._step};  ep step: {steps[i]};  ep reward: {rewards[i]}; time: {(time()-self._start_time) / 3600}')
                    self.train_info.append([self._ep_idx, self._step ,steps[i], rewards[i]])
                    np.savetxt(self.cfg.work_dir._str + '/train_info.csv',self.train_info,fmt='%.2f', delimiter=',')
                    steps[i] = 0

                obs = self.env.reset()
                self._tds = [self.to_td(obs)]

            if self._step % 2 == 0:
                replay_obs, replay_action, replay_mu, replay_std, replay_reward, replay_task = self.buffer.sample()
                replay_sample = (replay_obs, replay_action, replay_mu, replay_std, replay_reward, replay_task)
                _train_metrics = self.agent.update(replay_sample, self._step)
                train_metrics.update(_train_metrics)
            
            self._step += 1
            if self._step % 5000 ==0:
                self.logger.save_agent(self.agent,identifier=self._step)
        self.logger.save_agent(self.agent,identifier=self._step)
        self.logger.finish(self.agent)
