import argparse
from collections import deque
from utils.train_state import restore_training, save_training
import os
import pathlib
import sys
import json

os.environ["MUJOCO_GL"] = "osmesa"

import ruamel.yaml as yaml
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(str(pathlib.Path(__file__).parent))
from agent.random_agent import RandomAgent
from agent.rule_agent import RuleAgentMulti
from agent.dreamer_agent import Dreamer
from envs.gym_carla_rlbirdview import (
    create_env,
    CarlaTrainingEnv,
    make_env_fn,
    start_carla_servers,
    stop_carla_servers,
    prepare_carla_envs,
)
import hydra
from utils.tools import *
from utils.risk import configure as configure_risk_labels
from utils.distributed import *
from utils.logger import FullLogger,SimpleLogger
from utils.parallel import Parallel, Damy
from utils.dataset import make_dataset,load_episodes
import torch
import time

to_np = lambda x: x.detach().cpu().numpy()

def get_cfg(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--configs", nargs="+")
    args, remaining = parser.parse_known_args(argv)
    configs = yaml.safe_load(
        (pathlib.Path(__file__).parent / "configs.yaml").read_text(encoding="utf-8")
    )

    def recursive_update(base, update):
        for key, value in update.items():
            if isinstance(value, dict) and key in base:
                recursive_update(base[key], value)
            else:
                base[key] = value

    # Hydra overrides can follow --configs; argparse otherwise consumes them.
    names = args.configs or []
    hydra_overrides = [name for name in names if "=" in name]
    names = [name for name in names if "=" not in name]
    remaining = hydra_overrides + remaining
    name_list = ["defaults", *names]
    defaults = {}
    for name in name_list:
        recursive_update(defaults, configs[name])
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for key, value in sorted(defaults.items(), key=lambda x: x[0]):
        arg_type = args_type(value)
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
    parser.add_argument('--simple_log', default=True, type=bool)
    parser.add_argument('--bev_noise_train', action='store_true')
    parser.add_argument('--nomlr', action='store_true')
    parser.add_argument('--nosimsr', action='store_true')
    parser.add_argument('--post_mlr', action='store_true')
    return parser.parse_known_args(remaining)


@hydra.main(config_path='configs', config_name='train_dreamer_remote.yaml')
def main(cfg):
    config = _dreamer_config
    collect_b2d = getattr(config, "b2d_scale", 0) > 0
    if not collect_b2d and "b2d" in config.grad_heads:
        config.grad_heads = tuple(k for k in config.grad_heads if k != "b2d")
    if collect_b2d and (config.carla_fps != 10 or config.action_repeat != 1):
        raise ValueError("B2D supervision requires 10 Hz and action_repeat=1")
    configure_risk_labels(
        config.risk_horizon, config.risk_dist_cap, config.risk_ttc_safe
    )
    set_seed_everywhere(config.seed)
    if getattr(config, "tf32", False):
        torch.backends.cuda.matmul.allow_tf32 = True
    if config.deterministic_run:
        enable_deterministic_run()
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
    full_state = getattr(config, "save_training_state", False)
    training_path = logdir / "training_state.pt"
    resume = None
    if full_state and training_path.exists():
        resume = torch.load(training_path, weights_only=True, map_location="cpu")
        step = resume["step"]
        cfg.seed += step  # fresh tasks after restarting the simulators
    if full_state and step >= config.steps:
        print(f"Already at {step} steps.")
        return
    # step in logger is environmental step
    logger = SimpleLogger(logdir, config.action_repeat * step) if config.simple_log else FullLogger(logdir, config.videodir, config.action_repeat * step)

    print("Create envs.")
    train_eps = load_episodes(config.traindir, limit=config.dataset_size) # collections.OrderedDict()
    server_manager = start_carla_servers(cfg)
    env_configs = server_manager.env_configs
    reserve = getattr(config, "reset_reserve", 0)
    config.envs = len(env_configs) - reserve
    if reserve < 0 or config.envs < 1:
        raise ValueError("reset_reserve must leave at least one active server")
    print(f"CARLA envs={config.envs} ports={[c['port'] for c in env_configs]}")

    bev_noise_config = None
    if getattr(config, "bev_noise_train", False):
        bev_noise_config = {
            "enabled": config.bev_noise,
            "position_std_px": config.bev_noise_position_std_px,
            "position_clip_px": config.bev_noise_position_clip_px,
            "vehicle_dropout_prob": config.bev_noise_vehicle_dropout_prob,
            "latency_prob": config.bev_noise_latency_prob,
            "seed": config.seed,
        }
        print("Structured BEV noise:", bev_noise_config)

    env_fns = []
    for env_idx, env_cfg in enumerate(env_configs):
        env_bev_noise_config = None
        if bev_noise_config is not None:
            env_bev_noise_config = dict(bev_noise_config)
            env_bev_noise_config["seed"] += env_idx
        env_fns.append(make_env_fn(cfg, env_cfg, env_bev_noise_config, collect_b2d=collect_b2d))

    if config.parallel:
        train_envs = [
            CarlaTrainingEnv(fn, server_manager, ec["port"])
            if ec["env_id"] == "Bench2Drive-v0" else Parallel(fn, "process")
            for fn, ec in zip(env_fns, env_configs)
        ]
    else:
        train_envs = [Damy(fn()) for fn in env_fns]
    all_envs = train_envs
    prepare_carla_envs(all_envs, global_step=step)
    train_envs = all_envs[:config.envs]
    reset_pool = None
    if hasattr(config, "reset_reserve"):
        reset_pool = deque((env, env.reset(global_step=step)) for env in all_envs[config.envs:])
    action_spaces = [env.action_space for env in train_envs]
    acts = action_spaces[0]
    config.num_actions = acts.n if hasattr(acts, "n") else acts.shape[0]

    state = None
    if not config.offline_traindir and step < config.prefill:
        prefill = max(0, min(config.prefill, config.steps) - step)
        print(f"Prefill dataset ({prefill} steps).")
        if hasattr(acts, "discrete"):
            random_actor = OneHotDist(torch.zeros(config.num_actions).repeat(config.envs, 1))
        else:
            random_agent = RandomAgent(acts, config)
            rule_agent = RuleAgentMulti(train_envs)

        state = simulate(
            rule_agent.agent,
            train_envs,
            train_eps,
            config.traindir,
            logger,
            limit=config.dataset_size,
            steps=prefill,
            reset_pool=reset_pool,
            prefill=True,
        )
        if config.action_repeat != 1:
            logger.step = (step + prefill) * config.action_repeat
        print(f"Logger: ({logger.step} steps).")

    print("Simulate agent.")
    train_dataset = make_dataset(train_eps, config)
    agent = Dreamer(
        train_envs[0].observation_space,
        train_envs[0].action_space,
        config,
        logger,
        train_dataset,
    ).to(config.device)
    agent.requires_grad_(requires_grad=False)
    checkpoint_path = logdir / (f"{step}.pt" if resume is not None else "latest.pt")
    if resume is not None and not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    if checkpoint_path.exists():
        print(f"Loading checkpoint from {checkpoint_path}")
        # A GPU checkpoint duplicates the live model and survives through training.
        checkpoint = torch.load(checkpoint_path, weights_only=True, map_location='cpu')
        missing, unexpected = agent.load_state_dict(checkpoint, strict=False)
        del checkpoint
        if missing:
            print(f"[checkpoint] Missing keys ({len(missing)}): {missing[:5]}"+ (" ..." if len(missing) > 5 else ""))
        if unexpected:
            print(f"[checkpoint] Unexpected keys ({len(unexpected)}): {unexpected[:5]}"+ (" ..." if len(unexpected) > 5 else ""))
        print(f"[checkpoint] Resumed agent at step {agent._step}")
    if resume is not None:
        if missing or unexpected:
            raise RuntimeError("Training checkpoint architecture mismatch")
        restore_training(agent, resume)
        del resume

    while agent._step < config.steps:
        logger.write()
        print("Start training.")
        state = simulate(
            agent,
            train_envs,
            train_eps,
            config.traindir,
            logger,
            limit=config.dataset_size,
            steps=min(config.eval_every - agent._step % config.eval_every, config.steps - agent._step),
            state=state,
            reset_pool=reset_pool,
        )
        if full_state:
            save_training(agent, logdir)
        else:
            torch.save(agent.state_dict(), logdir / "latest.pt")
            torch.save(agent.state_dict(), logdir / f"{agent._step}.pt")
    for env in all_envs:
        try:
            env.close()
        except Exception:
            pass
    stop_carla_servers(env_configs)


if __name__ == "__main__":
    _dreamer_config, hydra_args = get_cfg()
    sys.argv = [sys.argv[0], *hydra_args]
    main()
