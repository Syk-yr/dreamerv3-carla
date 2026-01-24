import numpy as np
import torch

from DSAC.utils.initialization import create_env
from DSAC.utils.common_utils import set_seed

import os
import datetime
import importlib

class Evaluator:
    def __init__(self, env, **kwargs):
        kwargs.update(
            {"reward_scale": None, "repeat_num": None}
        )  # evaluation don't need to scale reward
        self.env = env
        _, self.env = set_seed(kwargs["trainer"], kwargs["seed"], 400, self.env)
        alg_name = kwargs["algorithm"]
        alg_file_name = alg_name.lower()
        # file = __import__(alg_file_name)
        try:
            # Try importing from DSAC package first
            file = importlib.import_module(f"DSAC.{alg_file_name}")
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

    def run_an_episode(self, iteration, render=True):
        if self.print_iteration != iteration:
            self.print_iteration = iteration
            self.print_time = 0
        else:
            self.print_time += 1
        obs_list = []
        action_list = []
        reward_list = []
        obs = self.env.reset()
        info = {}
        done = 0
        info["TimeLimit.truncated"] = False
        infos=[]
        while not done:
            # if len(obs.shape) == 4:
            #     batch_obs = torch.from_numpy(obs.astype("float32"))
            # else:
            #     batch_obs = torch.from_numpy(np.expand_dims(obs, axis=0).astype("float32"))
            if self.networks.feature_net is not None:
                feature = self.networks.feature_net(image=obs['image'], state=obs['state'])
                logits = self.networks.policy(feature=feature)
            else:
                logits = self.networks.policy(image=obs['image'], state=obs['state'])
            action_distribution = self.networks.create_action_distributions(logits)
            action = action_distribution.mode()
            action = action.cpu().detach().numpy()
            next_obs, reward, done, next_info = self.env.step(action)
            obs_list.append(obs)
            action_list.append(action)
            obs = next_obs
            info = next_info
            infos.append(info)
            # if "TimeLimit.truncated" not in info.keys():
            #     info["TimeLimit.truncated"] = False
            # Draw environment animation
            if render:
                self.env.render()
            reward_list.append(reward)
        eval_dict = {
            "reward_list": reward_list,
            "action_list": action_list,
            "obs_list": obs_list,
            "infos": infos,
        }
        if self.eval_save:
            np.save(
                self.eval_path
                + "/iter{}_ep{}".format(iteration, self.print_time),
                eval_dict,
            )
        episode_return = sum(reward_list)
        return episode_return

    def run_n_episodes(self, n, iteration=None):
        episode_return_list = []
        for i in range(n):
            episode_return_list.append(self.run_an_episode(i, self.render))
        return np.mean(episode_return_list)

    def run_evaluation(self, iteration):
        return self.run_n_episodes(self.num_eval_episode, iteration)


def create_evaluator(env,**kwargs):
    evaluator = Evaluator(env,**kwargs)
    print("Create evaluator successfully!")
    return evaluator
