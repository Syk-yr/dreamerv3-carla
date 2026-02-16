import argparse
import functools
import os
import pathlib
import sys
import json

os.environ["MUJOCO_GL"] = "osmesa"

import numpy as np
import ruamel.yaml as yaml
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(str(pathlib.Path(__file__).parent))
from agent.random_agent import RandomAgent
from agent.rule_agent import RuleAgent
from envs.gym_carla_rlbirdview import create_env
import hydra
import exploration as expl
import models
import tools
from parallel import Parallel, Damy

import torch
from torch import nn
from torch import distributions as torchd

import collections


to_np = lambda x: x.detach().cpu().numpy()


class Dreamer(nn.Module):
    def __init__(self, obs_space, act_space, config, logger, dataset):
        super(Dreamer, self).__init__()
        self._config = config
        self._logger = logger
        self._should_log = tools.Every(config.log_every)
        batch_steps = config.batch_size * config.batch_length
        self._should_train = tools.Every(batch_steps / config.train_ratio)
        self._should_pretrain = tools.Once()
        self._should_reset = tools.Every(config.reset_every)
        self._should_expl = tools.Until(int(config.expl_until / config.action_repeat))
        self._metrics = {}
        # this is update step
        self._step = logger.step // config.action_repeat
        self._update_count = 0
        self._dataset = dataset
        self._wm = models.WorldModel(obs_space, act_space, self._step, config)
        self._task_behavior = models.ImagBehavior(
            config, self._wm, config.behavior_stop_grad
        )
        if (
            config.compile and os.name != "nt"
        ):  # compilation is not supported on windows
            self._wm = torch.compile(self._wm)
            self._task_behavior = torch.compile(self._task_behavior)
        reward = lambda f, s, a: self._wm.heads["reward"](f).mean()
        self._expl_behavior = dict(
            greedy=lambda: self._task_behavior,
            random=lambda: expl.Random(config, act_space),
            plan2explore=lambda: expl.Plan2Explore(config, self._wm, reward),
        )[config.expl_behavior]().to(self._config.device)

    def __call__(self, obs, reset, state=None, training=True):
        step = self._step
        if self._should_reset(step):
            state = None
        if state is not None and reset.any():
            mask = 1 - reset
            for key in state[0].keys():
                for i in range(state[0][key].shape[0]):
                    state[0][key][i] *= mask[i]
            for i in range(len(state[1])):
                state[1][i] *= mask[i]
        if training:
            steps = (
                self._config.pretrain
                if self._should_pretrain()
                else self._should_train(step)
            )
            for _ in range(steps):
                self._train(next(self._dataset))
                self._update_count += 1
                self._metrics["update_count"] = self._update_count
            if self._should_log(step):
                for name, values in self._metrics.items():
                    self._logger.scalar(name, float(np.mean(values)))
                    self._metrics[name] = []
                if self._config.video_pred_log:
                    openl = self._wm.video_pred(next(self._dataset))
                    self._logger.video("train_openl", to_np(openl))
                self._logger.write(fps=True)

        policy_output, state = self._policy(obs, state, training)

        if training:
            self._step += len(reset)
            self._logger.step = self._config.action_repeat * self._step
        return policy_output, state

    def _policy(self, obs, state, training):
        if state is None:
            batch_size = len(obs["image" if "image" in obs else "obs"])
            latent = self._wm.dynamics.initial(len(obs["image" if "image" in obs else "obs"]))
            action = torch.zeros((batch_size, self._config.num_actions)).to(
                self._config.device
            )
        else:
            latent, action = state
        obs = self._wm.preprocess(obs)
        embed = self._wm.encoder(obs)
        latent, _ = self._wm.dynamics.obs_step(
            latent, action, embed, obs["is_first"], self._config.collect_dyn_sample
        )
        if self._config.eval_state_mean:
            latent["stoch"] = latent["mean"]
        feat = self._wm.dynamics.get_feat(latent)
        if not training:
            actor = self._task_behavior.actor(feat)
            action = actor.mode()
        elif self._should_expl(self._step):
            actor = self._expl_behavior.actor(feat)
            action = actor.sample()
        else:
            actor = self._task_behavior.actor(feat)
            action = actor.sample()
        logprob = actor.log_prob(action)
        latent = {k: v.detach() for k, v in latent.items()}
        action = action.detach()
        if self._config.actor_dist == "onehot_gumble":
            action = torch.one_hot(
                torch.argmax(action, dim=-1), self._config.num_actions
            )
        action = self._exploration(action, training)
        policy_output = {"action": action, "logprob": logprob}
        state = (latent, action)
        return policy_output, state

    def _exploration(self, action, training):
        amount = self._config.expl_amount if training else self._config.eval_noise
        if amount == 0:
            return action
        if "onehot" in self._config.actor_dist:
            probs = amount / self._config.num_actions + (1 - amount) * action
            return tools.OneHotDist(probs=probs).sample()
        else:
            return torch.clip(torchd.normal.Normal(action, amount).sample(), -1, 1)

    def _train(self, data):
        metrics = {}
        post, context, mets = self._wm._train(data)
        metrics.update(mets)
        start = post
        reward = lambda f, s, a: self._wm.heads["reward"](
            self._wm.dynamics.get_feat(s)
        ).mode()
        metrics.update(self._task_behavior._train(start, reward)[-1])
        if self._config.expl_behavior != "greedy":
            mets = self._expl_behavior.train(start, context, data)[-1]
            metrics.update({"expl_" + key: value for key, value in mets.items()})
        for name, value in metrics.items():
            if not name in self._metrics.keys():
                self._metrics[name] = [value]
            else:
                self._metrics[name].append(value)


def count_steps(folder):
    return sum(int(str(n).split("-")[-1][:-4]) - 1 for n in folder.glob("*.npz"))

def make_env(carla_cfg):
    """
    由hydra生成配置，不支持外部cfg传入。
    """
    from envs.gym_carla import Carla
    import envs.wrappers as wrappers
    env = Carla(carla_cfg)
    env = wrappers.SelectAction(env, key="action")
    env = wrappers.UUID(env)
    return env

def make_dataset(episodes, config):
    generator = tools.sample_episodes(episodes, config.batch_length)
    dataset = tools.from_generator(generator, config.batch_size)
    return dataset

def get_cfg():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+")
    args, remaining = parser.parse_known_args()
    configs = yaml.safe_load(
        (pathlib.Path(sys.argv[0]).parent / "configs.yaml").read_text()
    )

    def recursive_update(base, update):
        for key, value in update.items():
            if isinstance(value, dict) and key in base:
                recursive_update(base[key], value)
            else:
                base[key] = value

    name_list = ["defaults", *args.configs] if args.configs else ["defaults"]
    defaults = {}
    for name in name_list:
        recursive_update(defaults, configs[name])
    parser = argparse.ArgumentParser()
    for key, value in sorted(defaults.items(), key=lambda x: x[0]):
        arg_type = tools.args_type(value)
        parser.add_argument(f"--{key}", type=arg_type, default=arg_type(value))
    parser.add_argument('--simsr_discount', default=0.99, type=float)
    parser.add_argument('--dynamics_tau', default=0.05, type=float)
    parser.add_argument('--encoder_tau', default=0.05, type=float)
    parser.add_argument('--img_source', default='video', type=str, choices=['video'])
    parser.add_argument('--resource_files', default="../distractors/*.mp4", type=str)
    parser.add_argument('--ds_resource_path', default="..", type=str)
    parser.add_argument('--total_frames', default=1000, type=int)
    parser.add_argument('--simsr_scale', default=1, type=float)
    parser.add_argument('--mbr_scale', default=1, type=float)
    parser.add_argument('--simple_log', action='store_true')
    parser.add_argument('--nomlr', action='store_true')
    parser.add_argument('--nosimsr', action='store_true')
    parser.add_argument('--post_mlr', action='store_true')
    return parser.parse_args(remaining)


@hydra.main(config_path='/home/syk/workspace/dreamerv3-torch/configs', config_name='train_dreamer.yaml')
def main(cfg):
    config = get_cfg()
    tools.set_seed_everywhere(config.seed)
    if config.deterministic_run:
        tools.enable_deterministic_run()
    logdir = pathlib.Path(config.logdir).expanduser()
    print("Logdir", logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    with open(os.path.join(logdir, 'config.json'), 'w') as f:
        json.dump(vars(config), f, sort_keys=True, indent=4)
    config.traindir = config.traindir or logdir / "train_eps"
    config.evaldir = config.evaldir or logdir / "eval_eps"
    config.videodir = config.videodir or logdir / "video"
    config.steps //= config.action_repeat
    config.eval_every //= config.action_repeat
    config.log_every //= config.action_repeat
    config.time_limit //= config.action_repeat

    if not config.simple_log:
        config.videodir.mkdir(parents=True, exist_ok=True)
    step = count_steps(config.traindir)
    # step in logger is environmental step
    logger = tools.SimpleLogger(logdir, config.action_repeat * step) if config.simple_log else tools.FullLogger(logdir, config.videodir, config.action_repeat * step)

    print("Create envs.")
    train_eps = collections.OrderedDict()
    # train_envs = [create_env(cfg) for i in range(config.envs)]
    train_envs = [make_env(cfg) for i in range(config.envs)]
    
    if config.parallel:
        train_envs = [Parallel(env, "process") for env in train_envs]
    else:
        train_envs = [Damy(env) for env in train_envs]
    # acts = train_envs[0].action_space
    config.num_actions = 2

    state = None

    print("Simulate agent.")
    train_dataset = make_dataset(train_eps, config)
    agent = Dreamer(
        train_envs[0].observation_space(),
        train_envs[0].action_space(),
        config,
        logger,
        train_dataset,
    ).to(config.device)
    agent.requires_grad_(requires_grad=False)
    checkpoint = torch.load('/home/syk/workspace/dreamerv3-torch/Algorithm/HRSSM/logs/carla_3/latest.pt',weights_only=True,map_location=config.device)
    agent.load_state_dict(checkpoint,strict=False)

    # make sure eval will be executed once after config.steps
    # logger.write()
    print("Start eval.")
    for i in range(500):
        tools.simulate(
            agent,
            train_envs,
            train_eps,
            config.traindir,
            logger,
            is_eval=True,
            limit=config.dataset_size,
            episodes=1,
            state=state,
        )

    for env in train_envs:
        try:
            env.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
