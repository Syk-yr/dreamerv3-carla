from time import time
import math
import numpy as np
import torch
from tensordict.tensordict import TensorDict
from boom.trainer.base import Trainer
from agent.rule_agent import RuleAgentv2
import os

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
    """Trainer class for single-task online training."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._step = 0
        self._ep_idx = 0
        self._start_time = time()
        self._nan_tensor = None
        self.replay_sample_list = []
        

    def common_metrics(self):
        return dict(
            step=self._step,
            episode=self._ep_idx,
            total_time=time() - self._start_time,
        )

    @torch.no_grad()
    def eval(self):
        save_dir = os.path.join(self.work_dir, f"eval_data_step_{self._step}")
        os.makedirs(save_dir, exist_ok=True)
        print(f"Eval data will be saved to: {save_dir}")

        ep_rewards, ep_successes = [], []
        for i in range(self.cfg.eval_episodes):
            obs, done, ep_reward, t = self.env.reset(), False, 0, 0
            
            # 初始化列表
            ep_obs_list = []
            ep_action_list = []
            ep_reward_list = []
            ep_info_list = []

            if self.cfg.save_video:
                self.logger.video.init(self.env, enabled=(i == 0))
            
            while not done:
                # 1. 收集 Obs
                # to_numpy 只是为了把 Tensor 变成 numpy array，结构依然是 {'img': arr, 'state': arr}
                # 我们直接把这个字典 append 到列表中
                ep_obs_list.append(to_numpy(obs))

                action, _, _ = self.agent.act(obs, t0=(t == 0), eval_mode=True)
                
                # 收集 Action
                action_np = to_numpy(action)
                ep_action_list.append(action_np)

                # 2. 环境步进
                obs, reward, done, info = self.env.step(action_np)
                
                # 3. 收集 Reward 和 Info
                ep_reward_list.append(reward)
                # info 也是字典，同样转一下内部格式后直接 append
                ep_info_list.append(to_numpy(info))

                ep_reward += reward
                t += 1
                if self.cfg.save_video:
                    self.logger.video.record(self.env)
            
            # --- 保存 ---
            file_path = os.path.join(save_dir, f"episode_{i}.npz")
            
            # 关键点：
            # obs 和 info 是字典列表，必须指定 dtype=object 才能作为一个数组保存
            # action 和 reward 通常是纯数组，可以直接 np.array()
            np.savez_compressed(
                file_path,
                obs=np.array(ep_obs_list, dtype=object), 
                action=np.array(ep_action_list),
                reward=np.array(ep_reward_list),
                info=np.array(ep_info_list, dtype=object)
            )

            ep_rewards.append(ep_reward)
            ep_successes.append(info["success"])
            if self.cfg.save_video:
                self.logger.video.save(self._step, key='results/video')

        if self.cfg.eval_pi:
            ep_rewards_pi, ep_successes_pi = [], []
            for i in range(self.cfg.eval_episodes):
                obs, done, ep_reward, t = self.env.reset(), False, 0, 0
                while not done:
                    action, _, _ = self.agent.act(obs, t0=(t == 0), eval_mode=True, use_pi=True)
                    obs, reward, done, info = self.env.step(action.cpu().numpy())
                    ep_reward += reward
                    t += 1
                ep_rewards_pi.append(ep_reward)
                ep_successes_pi.append(info["success"])
        else:
            ep_rewards_pi, ep_successes_pi = [np.nan], [np.nan]

        return dict(
            episode_reward=np.nanmean(ep_rewards),
            episode_success=np.nanmean(ep_successes),
            episode_reward_pi=np.nanmean(ep_rewards_pi),
            episode_success_pi=np.nanmean(ep_successes_pi),
        )

    @torch.no_grad()
    def eval_value(self, n_samples=100):
        mc_ep_rewards, q_values = [], []
        device = self.agent.device

        for _ in range(n_samples):
            obs, done, ep_reward, t = self.env.reset(), False, 0, 0
            while not done:
                action, _, _ = self.agent.act(obs, t0=(t == 0), eval_mode=True, use_pi=True)
                obs, reward, done, _ = self.env.step(action.cpu().numpy())
                ep_reward += reward * (self.agent.discount ** t)
                t += 1
            mc_ep_rewards.append(ep_reward)

        for _ in range(n_samples):
            obs = self.env.reset()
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
        obs = {k:np.expand_dims(obs[k],axis=0) for k in obs} if isinstance(obs, dict) else obs.unsqueeze(0).cpu()
        obs = TensorDict(obs, batch_size=(), device="cpu") if isinstance(obs, dict) else obs.unsqueeze(0).cpu()

        if action is None:
            action = self.env.rand_act()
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
            "reward": torch.tensor(reward,dtype=torch.float32).unsqueeze(0),
        }, batch_size=(1,))
    
    def run_episode(self,train_metrics):
        done = False
        obs = self.env.reset()
        self._tds = [self.to_td(obs)]
        while not done:
            if self._step < 3000:
                action, logp= self.pid_controller.agent()
                action = torch.tensor(action[0])
            else:
                action = self.env.rand_act()
            mu, std = action.clone(), torch.full_like(action, math.exp(self.cfg.log_std_max))
            obs, reward, done, info = self.env.step(action.cpu().numpy())
            self._tds.append(self.to_td(obs, action, mu, std, reward))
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
        }, "results")
        self._ep_idx = self.buffer.add(torch.cat(self._tds))
            
        return train_metrics



    def train(self):
        train_metrics, done, eval_next = {}, True, False
        episode = 0
        self.pid_controller =  RuleAgentv2(self.env)
        while self._step <= 300:
            train_metrics = self.run_episode(train_metrics)
            
               
        num_updates = 10
        print("Pretraining agent on seed data...")
        for _ in range(num_updates):
            replay_obs, replay_action, replay_mu, replay_std, replay_reward, replay_task = self.buffer.sample()
            replay_sample = (replay_obs, replay_action, replay_mu, replay_std, replay_reward, replay_task)
            _train_metrics = self.agent.update(replay_sample, self._step)
            train_metrics.update(_train_metrics)
        
        done = False
        obs = self.env.reset()
        self._tds = [self.to_td(obs)]

        while self._step <= self.cfg.steps:
            if done:
                if self._step > 0:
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
                    }, "results")
                    self._ep_idx = self.buffer.add(torch.cat(self._tds))

                obs = self.env.reset()
                episode += 1
                self._tds = [self.to_td(obs)]

            action, mu, std = self.agent.act(obs, t0=(len(self._tds) == 1))

            obs, reward, done, info = self.env.step(action.cpu().numpy())
            self._tds.append(self.to_td(obs, action, mu, std, reward))

            if self._step % 2 == 0:
                replay_obs, replay_action, replay_mu, replay_std, replay_reward, replay_task = self.buffer.sample()
                replay_sample = (replay_obs, replay_action, replay_mu, replay_std, replay_reward, replay_task)
                _train_metrics = self.agent.update(replay_sample, self._step)
                train_metrics.update(_train_metrics)

            self._step += 1

            if self._step % 5000 ==0:
                self.logger.save_agent(self.agent,identifier=self._step)

        self.logger.finish(self.agent)
