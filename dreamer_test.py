import argparse
import functools
import os
import pathlib
import sys

os.environ["MUJOCO_GL"] = "osmesa"

sys.path.append(str(pathlib.Path(__file__).parent))

from agent.dreamer_agent import Dreamer
from agent.random_agent import RandomAgent
import envs.wrappers as wrappers
from utils.parallel import Parallel, Damy
from utils.buffer import make_eval_dataset, load_episodes
from utils.logger import Logger
from networks.init_weight import recursively_load_optim_state_dict, recursively_collect_optim_state_dict
from utils.tools import set_seed_everywhere,enable_deterministic_run, args_type
from utils.simulate import simulate

import torch
import hydra
from ruamel.yaml import YAML
from envs.gym_carla_rlbirdview import create_env
from agent.rule_agent import RuleAgent
to_np = lambda x: x.detach().cpu().numpy()


def count_steps(folder):
    return sum(int(str(n).split("-")[-1][:-4]) - 1 for n in folder.glob("*.npz"))


import hydra

def make_env(carla_cfg):
    """
    由hydra生成配置，不支持外部cfg传入。
    """
    from envs.gym_carla import Carla
    env = Carla(carla_cfg)
    env = wrappers.NormalizeActions(env)
    env = wrappers.TimeLimit(env, 500)
    env = wrappers.SelectAction(env, key="action")
    env = wrappers.UUID(env)
    return env
def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+")
    args, remaining = parser.parse_known_args()
    yaml = YAML(typ='safe', pure=True)
    configs = yaml.load(
        (pathlib.Path(sys.argv[0]).parent / "configs_test.yaml").read_text()
    )
    # configs = yaml.safe_load(
    #     (pathlib.Path(sys.argv[0]).parent / "configs.yaml").read_text()
    # )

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
        arg_type = args_type(value)
        parser.add_argument(f"--{key}", type=arg_type, default=arg_type(value))
    config = parser.parse_args(remaining)
    return config

@hydra.main(config_path='configs', config_name='start_carla')
def main(carla_cfg):
    config = get_config()
    set_seed_everywhere(config.seed)
    if config.deterministic_run:
        enable_deterministic_run()
    logdir = pathlib.Path(config.logdir).expanduser()
    config.evaldir = config.evaldir or logdir / "eval_eps"
    config.steps //= config.action_repeat
    config.eval_every //= config.action_repeat
    config.log_every //= config.action_repeat
    config.time_limit //= config.action_repeat

    print("Logdir", logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    config.evaldir.mkdir(parents=True, exist_ok=True)
    step = count_steps(config.evaldir)
    # step in logger is environmental step
    logger = Logger(logdir, config.action_repeat * step)

    print("Create envs.")
    if config.offline_evaldir:
        directory = config.offline_evaldir.format(**vars(config))
    else:
        directory = config.evaldir
    eval_eps = load_episodes(directory, limit=1)
    # make = lambda mode, id: make_env(config, mode, id)
    eval_envs = [make_env(carla_cfg) for i in range(config.envs)]
    # eval_envs = [make("eval", i) for i in range(config.envs)]
    if config.parallel:
        eval_envs = [Parallel(env, "process") for env in eval_envs]
        # eval_envs = [Parallel(env, "process") for env in eval_envs]
    else:
        eval_envs = [Damy(env) for env in eval_envs]
        # eval_envs = [Damy(env) for env in eval_envs]
    acts = eval_envs[0].action_space
    print("Action Space", acts)
    config.num_actions = acts.n if hasattr(acts, "n") else acts.shape[0]

    print("Simulate agent.")
    eval_dataset = make_eval_dataset(eval_eps)
    agent = Dreamer(
        eval_envs[0].observation_space(),
        eval_envs[0].action_space,
        config,
        logger,
        eval_dataset,
    ).to(config.device)
    agent.requires_grad_(requires_grad=False)
    if (logdir / config.pt_name).exists():
        checkpoint = torch.load(logdir / config.pt_name)
        agent.load_state_dict(checkpoint["agent_state_dict"],strict=False)
        # recursively_load_optim_state_dict(agent, checkpoint["optims_state_dict"])
        agent._wm.freeze_wm(config.video_pred_log)
        agent._should_pretrain._once = False
    config.eval_episode_num = 500
    rule_agent = RuleAgent(eval_envs[0], acts, config)
    # make sure eval will be executed once after config.steps
    logger.write()
    if config.eval_episode_num > 0:
        print("Start evaluation.")
        eval_policy = functools.partial(agent, training=False)
        for _ in range(config.eval_episode_num):
            simulate(
                eval_policy,
                # rule_agent.agent,
                eval_envs,
                eval_eps,
                config.evaldir,
                logger,
                is_eval=True,
                episodes=1,
                use_lips = config.use_lips
            )
            if config.video_pred_log:
                video_pred = agent._wm.video_pred(next(eval_dataset))
                logger.video("eval_openl", to_np(video_pred))
    for env in eval_envs:
        try:
            env.close()
        except Exception:
            pass


if __name__ == "__main__":
    
    main()
