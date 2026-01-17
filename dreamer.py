import argparse
import functools
import os
import pathlib
import sys

os.environ["MUJOCO_GL"] = "osmesa"

sys.path.append(str(pathlib.Path(__file__).parent))

from agent.dreamer_agent import Dreamer
from agent.random_agent import RandomAgent
from agent.rule_agent import RuleAgent
import envs.wrappers as wrappers
from utils.parallel import Parallel, Damy
from utils.buffer import make_dataset, load_episodes
from utils.logger import Logger
from networks.init_weight import recursively_load_optim_state_dict, recursively_collect_optim_state_dict
from utils.tools import set_seed_everywhere,enable_deterministic_run, args_type
from utils.simulate import simulate
import random
from envs.gym_carla_rlbirdview import create_env
import torch
import hydra
from ruamel.yaml import YAML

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
        (pathlib.Path(sys.argv[0]).parent / "configs.yaml").read_text()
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
    config.traindir = config.traindir or logdir / "train_eps"
    config.evaldir = config.evaldir or logdir / "eval_eps"
    config.steps //= config.action_repeat
    config.eval_every //= config.action_repeat
    config.log_every //= config.action_repeat
    config.time_limit //= config.action_repeat

    print("Logdir", logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    config.traindir.mkdir(parents=True, exist_ok=True)
    config.evaldir.mkdir(parents=True, exist_ok=True)
    step = count_steps(config.traindir)
    # step in logger is environmental step
    logger = Logger(logdir, config.action_repeat * step)

    print("Create envs.")
    if config.offline_traindir:
        directory = config.offline_traindir.format(**vars(config))
    else:
        directory = config.traindir
    train_eps = load_episodes(directory, limit=config.dataset_size)
    if config.offline_evaldir:
        directory = config.offline_evaldir.format(**vars(config))
    else:
        directory = config.evaldir
    eval_eps = load_episodes(directory, limit=1)
    # make = lambda mode, id: make_env(config, mode, id)
    train_envs = [make_env(carla_cfg) for i in range(config.envs)]
    # eval_envs = [make("eval", i) for i in range(config.envs)]
    if config.parallel:
        train_envs = [Parallel(env, "process") for env in train_envs]
        # eval_envs = [Parallel(env, "process") for env in eval_envs]
    else:
        train_envs = [Damy(env) for env in train_envs]
        # eval_envs = [Damy(env) for env in eval_envs]
    acts = train_envs[0].action_space
    print("Action Space", acts)
    config.num_actions = acts.n if hasattr(acts, "n") else acts.shape[0]

    state = None
    if not config.offline_traindir:
        prefill = max(0, config.prefill - count_steps(config.traindir))
        print(f"Prefill dataset ({prefill} steps).")
        random_agent = RandomAgent(acts, config)
        rule_agent = RuleAgent(train_envs[0], acts, config)

        state = simulate(
            rule_agent.agent,
            train_envs,
            train_eps,
            config.traindir,
            logger,
            limit=config.dataset_size,
            steps=prefill,
        )
        logger.step += prefill * config.action_repeat
        print(f"Logger: ({logger.step} steps).")

        state = simulate(
            random_agent.random_agent,
            train_envs,
            train_eps,
            config.traindir,
            logger,
            limit=config.dataset_size,
            steps=prefill,
        )
        logger.step += prefill * config.action_repeat
        print(f"Logger: ({logger.step} steps).")

    print("Simulate agent.")
    train_dataset = make_dataset(train_eps, config)
    eval_dataset = make_dataset(eval_eps, config)
    agent = Dreamer(
        train_envs[0].observation_space(),
        train_envs[0].action_space,
        config,
        logger,
        train_dataset,
    ).to(config.device)
    agent.requires_grad_(requires_grad=True)
    if (logdir / config.pt_name).exists():
        checkpoint = torch.load(logdir / config.pt_name)
        agent.load_state_dict(checkpoint["agent_state_dict"],strict=False)
        recursively_load_optim_state_dict(agent, checkpoint["optims_state_dict"])
        agent._should_pretrain._once = False
    
    # Save a copy of config.yaml in the logdir folder
    import shutil

    config_yaml_path = pathlib.Path(sys.argv[0]).parent / "configs.yaml"
    log_config_yaml_path = logdir / "config.yaml"
    shutil.copyfile(config_yaml_path, log_config_yaml_path)
    
    # agent.reset_task_behavior()

    # make sure eval will be executed once after config.steps
    save_step = 0
    unfreeze_wm = True
    use_lips_net = True
    while agent._step < config.steps + config.eval_every:
        logger.write()
        if config.eval_episode_num > 0:
            print("Start evaluation.")
            eval_policy = functools.partial(agent, training=False)
            simulate(
                eval_policy,
                train_envs,
                eval_eps,
                config.evaldir,
                logger,
                is_eval=True,
                episodes=config.eval_episode_num,
            )
            if config.video_pred_log:
                video_pred = agent._wm.video_pred(next(eval_dataset))
                logger.video("eval_openl", to_np(video_pred))
        print("Start training.")
        state = simulate(
            agent,
            train_envs,
            train_eps,
            config.traindir,
            logger,
            limit=config.dataset_size,
            steps=config.eval_every,
            state=state,
            use_lips=config.use_lips,
        )
        if agent._step - save_step > 5000:
            # agent._task_behavior._config.reg_lambda += 0.1
            items_to_save = {
                "agent_state_dict": agent.state_dict(),
                "optims_state_dict": recursively_collect_optim_state_dict(agent),
            }
            save_step = agent._step
            torch.save(items_to_save, logdir / f"{agent._step}.pt")
            torch.save(items_to_save, logdir / "latest.pt")
            # # 以30%的概率重置
            # if random.random() < 0.2 and agent._step > 50000:
            #     agent.reset_task_behavior()
        # if agent._step > 100000 and unfreeze_wm:
        #     agent._wm.unfreeze_wm()
        #     unfreeze_wm = False
        # if agent._step > 50000 and use_lips_net:
        #     agent._wm.freeze_wm()
        #     agent.use_lips_net()
        #     use_lips_net =  False
        

    items_to_save = {
        "agent_state_dict": agent.state_dict(),
        "optims_state_dict": recursively_collect_optim_state_dict(agent),
    }
    torch.save(items_to_save, logdir / f"{agent._step}.pt")
    torch.save(items_to_save, logdir / "latest.pt")
    for env in train_envs:
        try:
            env.close()
        except Exception:
            pass


if __name__ == "__main__":
    
    main()
