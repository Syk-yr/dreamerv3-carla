import time
import importlib

import numpy as np
import torch
import cv2
from Algorithm.DSAC.utils.initialization import create_env
from Algorithm.DSAC.utils.common_utils import set_seed
from Algorithm.DSAC.utils.explore_noise import GaussNoise, EpsilonGreedy
from Algorithm.DSAC.utils.tensorboard_setup import tb_tags
from agent.rule_agent import PIDController
from torch import distributions as torchd
class RuleAgent:
    def __init__(self, env, discrete=False):
        self.rule = PIDController()
        self.env = env
        self.discrete = discrete
        self.random_actor = torchd.independent.Independent(
            torchd.uniform.Uniform(
                torch.Tensor([-1,-1]).repeat(1, 1),
                torch.Tensor([1,1]).repeat(1, 1),
            ),
            1,
        )

    def agent(self,):
        actions = []
        logprobs = []
        for i in range(self.env.num_envs):
            action = torch.tensor(self.rule.get_control(self.env.envs[i]), dtype=torch.float32).reshape(1, -1)
            logprob = self.random_actor.log_prob(action)
            if self.discrete:
                action = self.continuous_to_discrete(action)
                actions.append(action.cpu().detach().numpy())
            else:
                actions.append(action.cpu().detach().numpy())
            logprobs.append(logprob.cpu().detach().numpy())
        if self.discrete:
            return np.array(actions),np.array(logprobs)
        return np.array(actions).reshape(self.env.num_envs,-1),np.array(logprobs)
    
class OffSampler:
    def __init__(self, env, **kwargs):
        # initialize necessary hyperparameters
        self.env = env
        self.num_envs = env.num_envs if hasattr(env, 'num_envs') else 1
        _, self.env = set_seed(kwargs["trainer"], kwargs["seed"], 200, self.env)
        self.obs = self.env.reset()
        self.info = [{},{}]
        self.has_render = hasattr(self.env, "render")
        alg_name = kwargs["algorithm"]
        alg_file_name = alg_name.lower()
        try:
            # Try importing from Algorithm.DSAC package first
            file = importlib.import_module(f"Algorithm.DSAC.{alg_file_name}")
        except ModuleNotFoundError:
            # Fallback: try direct import
            file = importlib.import_module(alg_file_name)
        ApproxContainer = getattr(file, "ApproxContainer")
        self.networks = ApproxContainer(**kwargs)
        self.noise_params = kwargs["noise_params"]
        self.batch_size_per_sampler = kwargs["batch_size_per_sampler"]
        self.sample_batch_size = kwargs["sample_batch_size"]
        self.policy_func_name = kwargs["policy_func_name"]
        self.action_type = kwargs["action_type"]
        self.obsv_dim = kwargs["obsv_dim"]
        self.act_dim = kwargs["action_dim"]
        self.total_sample_number = 0
        self.reward_scale = kwargs["reward_scale"]
        if self.noise_params is not None:
            if self.action_type == "continu":
                self.noise_processor = GaussNoise(**self.noise_params)
            elif self.action_type == "discret":
                self.noise_processor = EpsilonGreedy(**self.noise_params)
        self.pid_controller =  RuleAgent(self.env)
        self.ep_rewards = np.zeros(self.num_envs)
        self.ep_actions = [[] for _ in range(self.num_envs)]
        self.episode_steps = np.zeros(self.num_envs)

    def load_state_dict(self, state_dict):
        self.networks.load_state_dict(state_dict)

    def sample(self):
        tb_info = dict()
        ep_info = {}
        start_time = time.perf_counter()
        batch_data = []
        for _ in range(self.sample_batch_size // self.num_envs):
            # take action using behavior policy
            if self.networks.feature_net is not None:
                feature = self.networks.feature_net(image=self.obs['image'], state=self.obs['state'])
                logits = self.networks.policy(feature=feature)
            else:
                logits = self.networks.policy(image=self.obs['image'], state=self.obs['state'])
            action_distribution = self.networks.create_action_distributions(logits)
            action, _ = action_distribution.sample()
            action = action.detach().numpy()
            # logp = logp.detach().numpy()
            if self.noise_params is not None:
                action = self.noise_processor.sample(action)
            # ensure action is array
            action = np.array(action)
            if self.action_type == "continu":
                action_clip = action.clip(
                    self.env.action_space.low, self.env.action_space.high
                )
            else:
                action_clip = action
            # interact with environment
            next_obs, reward, self.done, next_info = self.env.step(action_clip)
            self.ep_rewards += reward
            self.episode_steps += 1
            
            for i in range(len(reward)):
                self.ep_actions[i].append(action_clip[i])
                data = [
                    self.obs['image'][i].copy(),
                    self.obs['state'][i].copy(),
                    next_obs['image'][i].copy(),
                    next_obs['state'][i].copy(),
                    action[i],
                    self.reward_scale * reward[i],
                    self.done[i],
                ]
                batch_data.append(tuple(data))
            if self.done.any():
                for i in range(self.num_envs):
                    if self.done[i]:
                        self.total_sample_number += self.episode_steps[i]
                        mean = np.mean(self.ep_actions[i], axis=0)
                        std = np.std(self.ep_actions[i], axis=0)
                        ep_info['Train/action0_mean'] = mean[0]
                        ep_info['Train/action1_mean'] = mean[1]
                        ep_info['Train/action0_std'] = std[0]
                        ep_info['Train/action1_std'] = std[1]
                        ep_info['Train/reward'] = self.ep_rewards[i]
                        ep_info['Train/step_reward_mean'] = self.ep_rewards[i] / self.episode_steps[i]
                        ep_info['Train/ep_length'] = self.episode_steps[i]
                        print(f"total_sample_number: {self.total_sample_number}, Episode reward: {self.ep_rewards[i]:.2f},Episode length: {self.episode_steps[i]}")
                        self.ep_actions[i] = []
                        self.ep_rewards[i] = 0
                        self.episode_steps[i] = 0
            self.obs = next_obs        

        end_time = time.perf_counter()
        tb_info[tb_tags["sampler_time"]] = (end_time - start_time) * 1000

        return batch_data, tb_info, ep_info
    def end_warm_sample(self):
        self.obs = self.env.reset()

    def pid_sample(self):
        tb_info = dict()
        start_time = time.perf_counter()
        batch_data = []
        for i in range(self.batch_size_per_sampler // self.num_envs):
            self.total_sample_number += self.num_envs
            # ensure action is array
            action, _= self.pid_controller.agent()
            if self.action_type == "continu":
                action_clip = action.clip(
                    self.env.action_space.low, self.env.action_space.high
                )
            else:
                action_clip = action
            # interact with environment
            next_obs, reward, self.done, next_info = self.env.step(action_clip)
            # cv2.imwrite(f'/home/vci/dreamerv3-carla/DSAC/results/{i}.png',next_obs['image'][0][...,[2,1,0]])

            for i in range(len(reward)):
                data = [
                    self.obs['image'][i].copy(),
                    self.obs['state'][i].copy(),
                    next_obs['image'][i].copy(),
                    next_obs['state'][i].copy(),
                    action[i],
                    self.reward_scale * reward[i],
                    self.done[i],
                ]
                batch_data.append(tuple(data))
            self.obs = next_obs
            if self.done.any():
                for i in range(self.num_envs):
                    if self.done[i]:
                        print(f"total_sample_number: {self.total_sample_number}")
                
        end_time = time.perf_counter()
        tb_info[tb_tags["sampler_time"]] = (end_time - start_time) * 1000

        return batch_data, tb_info

    def get_total_sample_number(self):
        return self.total_sample_number


def create_sampler(env,**kwargs):
    sampler = OffSampler(env,**kwargs)
    return sampler
