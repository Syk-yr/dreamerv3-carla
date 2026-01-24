import time
import importlib

import numpy as np
import torch
import cv2
from DSAC.utils.initialization import create_env
from DSAC.utils.common_utils import set_seed
from DSAC.utils.explore_noise import GaussNoise, EpsilonGreedy
from DSAC.utils.tensorboard_setup import tb_tags
from agent.rule_agent import PIDController
from torch import distributions as torchd
class RuleAgent:
    def __init__(self, env):
        self.rule = PIDController()
        self.env = env
        self.random_actor = torchd.independent.Independent(
            torchd.uniform.Uniform(
                torch.Tensor([-1,-1]).repeat(1, 1),
                torch.Tensor([1,1]).repeat(1, 1),
            ),
            1,
        )

    def agent(self,):
        action = torch.tensor(self.rule.get_control(self.env), dtype=torch.float32).reshape(1, -1)
        logprob = self.random_actor.log_prob(action)
        return action.cpu().detach().numpy(),logprob.cpu().detach().numpy()
    
class OffSampler:
    def __init__(self, env, **kwargs):
        # initialize necessary hyperparameters
        self.env = env
        _, self.env = set_seed(kwargs["trainer"], kwargs["seed"], 200, self.env)
        self.obs = self.env.reset()
        self.info = [{},{}]
        self.has_render = hasattr(self.env, "render")
        alg_name = kwargs["algorithm"]
        alg_file_name = alg_name.lower()
        try:
            # Try importing from DSAC package first
            file = importlib.import_module(f"DSAC.{alg_file_name}")
        except ModuleNotFoundError:
            # Fallback: try direct import
            file = importlib.import_module(alg_file_name)
        ApproxContainer = getattr(file, "ApproxContainer")
        self.networks = ApproxContainer(**kwargs)
        self.noise_params = kwargs["noise_params"]
        self.sample_batch_size = kwargs["batch_size_per_sampler"]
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
        self.pid_controller =  RuleAgent(self.env.envs[0])
        self.ep_rewards = []
        self.ep_actions = []

    def load_state_dict(self, state_dict):
        self.networks.load_state_dict(state_dict)

    def sample(self):
        self.total_sample_number += self.sample_batch_size
        tb_info = dict()
        ep_info = {}
        start_time = time.perf_counter()
        batch_data = []
        for _ in range(self.sample_batch_size):
            # take action using behavior policy
            # if len(self.obs.shape) == 4:
            #     batch_obs = torch.from_numpy(self.obs.astype("float32"))
            # elif len(self.obs.shape) == 3:
            #     batch_obs = torch.from_numpy(
            #         np.expand_dims(self.obs, axis=0).astype("float32")
            #     )
            if self.networks.feature_net is not None:
                feature = self.networks.feature_net(image=self.obs['image'], state=self.obs['state'])
                logits = self.networks.policy(feature=feature)
            else:
                logits = self.networks.policy(image=self.obs['image'], state=self.obs['state'])
            action_distribution = self.networks.create_action_distributions(logits)
            action, logp = action_distribution.sample()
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
            self.ep_rewards.append(reward[0])
            self.ep_actions.append(action_clip)
            for i in range(len(reward)):
                data = [
                    self.obs['image'][i].copy(),
                    # self.obs['state'][i].copy(),
                    next_obs['image'][i].copy(),
                    # next_obs['state'][i].copy(),
                    # self.info[i],
                    action[i],
                    self.reward_scale * reward[i],
                    # next_obs[i].copy(),
                    self.done[i],
                    # logp[i],
                    # next_info[i],
                ]
                batch_data.append(tuple(data))
            if self.done[0] or next_info[0]["timeout"]:
                mean = np.mean(self.ep_actions, axis=0)
                std = np.std(self.ep_actions, axis=0)
                ep_info['Train/action0_mean'] = mean[0][0]
                ep_info['Train/action1_mean'] = mean[0][1]
                ep_info['Train/action0_std'] = std[0][0]
                ep_info['Train/action1_std'] = std[0][1]
                ep_info['Train/reward'] = np.sum(self.ep_rewards)
                ep_info['Train/step_reward_mean'] = np.mean(self.ep_rewards)
                ep_info['Train/step_reward_std'] = np.std(self.ep_rewards)
                ep_info['Train/ep_length'] = len(self.ep_rewards)
                print(f"Episode reward: {np.sum(self.ep_rewards):.2f},Episode length: {len(self.ep_rewards)+2}")
                self.ep_rewards = []
                self.ep_actions = []
                self.obs = self.env.reset()
            else:
                self.obs = next_obs

            # if self.done: # or next_info["TimeLimit.truncated"]:
            #     self.obs = self.env.reset()
            #     self.obs = self.obs['image']
        

        end_time = time.perf_counter()
        tb_info[tb_tags["sampler_time"]] = (end_time - start_time) * 1000

        return batch_data, tb_info, ep_info
    def end_warm_sample(self):
        self.obs = self.env.reset()

    def pid_sample(self):
        self.total_sample_number += self.sample_batch_size
        tb_info = dict()
        start_time = time.perf_counter()
        batch_data = []
        for i in range(self.sample_batch_size):
            # ensure action is array
            action, logp= self.pid_controller.agent()
            if self.action_type == "continu":
                action_clip = action.clip(
                    self.env.action_space.low, self.env.action_space.high
                )
            else:
                action_clip = action
            # interact with environment
            next_obs, reward, self.done, next_info = self.env.step(action_clip)
            cv2.imwrite(f'/home/vci/dreamerv3-carla/DSAC/results/{i}.png',next_obs['image'][0][...,[2,1,0]])
            # if "TimeLimit.truncated" not in next_info.keys():
            #     next_info["TimeLimit.truncated"] = False
            # if next_info["TimeLimit.truncated"]:
            #     self.done = False
            for i in range(len(reward)):
                data = [
                    self.obs['image'][i].copy(),
                    # self.obs['state'][i].copy(),
                    next_obs['image'][i].copy(),
                    # next_obs['state'][i].copy(),
                    # self.info[i],
                    action[i],
                    self.reward_scale * reward[i],
                    # next_obs[i].copy(),
                    self.done[i],
                    # logp[i],
                    # next_info[i],
                ]
                batch_data.append(tuple(data))
            if self.done[0] or next_info[0]["timeout"]:
                print(f"PID Episode reward: {reward[0]:.2f}")
                self.obs = self.env.reset()
            else:
                self.obs = next_obs
            # if self.done: # or next_info["TimeLimit.truncated"]:
            #     self.obs = self.env.reset()
            #     self.obs = self.obs['image']

        end_time = time.perf_counter()
        tb_info[tb_tags["sampler_time"]] = (end_time - start_time) * 1000

        return batch_data, tb_info

    def get_total_sample_number(self):
        return self.total_sample_number


def create_sampler(env,**kwargs):
    sampler = OffSampler(env,**kwargs)
    return sampler
