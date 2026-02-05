import numpy as np
import torch

from Algorithm.DSAC.utils.initialization import create_env
from Algorithm.DSAC.utils.common_utils import set_seed
from Algorithm.DSAC.utils.saving_utils import save_episodes, load_episodes,add_to_cache,save_step
import os
import datetime
import importlib

class Evaluator:
    def __init__(self, env, **kwargs):
        kwargs.update(
            {"reward_scale": None, "repeat_num": None}
        )  # evaluation don't need to scale reward
        self.env = env
        self.env_nums = env.num_envs if hasattr(env, 'num_envs') else 1
        _, self.env = set_seed(kwargs["trainer"], kwargs["seed"], 400, self.env)
        alg_name = kwargs["algorithm"]
        alg_file_name = alg_name.lower()
        # file = __import__(alg_file_name)
        try:
            # Try importing from Algorithm.DSAC package first
            file = importlib.import_module(f"Algorithm.DSAC.{alg_file_name}")
        except ModuleNotFoundError:
            # Fallback: try direct import
            file = importlib.import_module(alg_file_name)
        ApproxContainer = getattr(file, "ApproxContainer")
        self.networks = ApproxContainer(**kwargs)
        self.render = kwargs["is_render"]
        self.num_eval_episode = kwargs["num_eval_episode"]
        self.action_type = kwargs["action_type"]
        self.policy_func_name = kwargs["policy_func_name"]
        self.save_folder = kwargs["save_folder"]
        self.eval_save = kwargs.get("eval_save", False)

        self.print_time = 0
        self.print_iteration = -1
        self.eval_path = os.path.join(self.save_folder, "evaluator")
        os.makedirs(self.eval_path, exist_ok=True)
        if kwargs["ini_network_dir"] is not None:
            self.load_state_dict(torch.load(kwargs["ini_network_dir"]))

    def load_state_dict(self, state_dict):
        self.networks.load_state_dict(state_dict)

    def run_n_episodes(self,num_eval_episode=None):
        obs = self.env.reset()
        num_eval_episode = num_eval_episode if num_eval_episode is not None else self.num_eval_episode
        episode = 0
        cache = load_episodes(self.eval_path, limit=1) if self.eval_save else None
        while True:
            if self.networks.feature_net is not None:
                feature = self.networks.feature_net(image=obs['image'], state=obs['state'])
                logits = self.networks.policy(feature=feature)
            else:
                logits = self.networks.policy(image=obs['image'], state=obs['state'])
            action_distribution = self.networks.create_action_distributions(logits)
            action = action_distribution.mode()
            action = action.cpu().detach().numpy()
            next_obs, reward, done, next_info = self.env.step(action)
            save_step((obs, reward, done, next_info, action), cache)

            if done.any():
                for i in range(self.env_nums):
                    if done[i]:
                        episode += 1
                        save_episodes(self.eval_path, {episode:cache[i]})
                        if episode >= num_eval_episode:
                            return
                        cache[i] = {}
            obs = next_obs

def create_evaluator(env,**kwargs):
    evaluator = Evaluator(env,**kwargs)
    print("Create evaluator successfully!")
    return evaluator
