import argparse
import os
import pathlib
import sys
import json

os.environ["MUJOCO_GL"] = "osmesa"

import numpy as np
import ruamel.yaml as yaml
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.append(str(pathlib.Path(__file__).parent))
from envs.gym_carla_rlbirdview import create_env
import hydra
from utils.tools import *
from utils.parallel import Parallel, Damy
from utils.dataset import make_dataset
from agent.dreamer_agent import Dreamer
import torch
from envs.gym_carla_rlbirdview import (
    create_env,
    make_env_fn,
    start_carla_servers,
    stop_carla_servers,
)
import collections
from utils.logger import FullLogger,SimpleLogger

to_np = lambda x: x.detach().cpu().numpy()

def get_cfg(run_dir):
    run_dir = pathlib.Path(run_dir).expanduser().resolve()
    config_path = run_dir / "config.json"

    with config_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(f"配置文件必须是 JSON 对象: {config_path}")

    config = argparse.Namespace(**data)
    config.logdir = str(run_dir)

    return config


@hydra.main(config_path='configs', config_name='train_dreamer.yaml')
def main(cfg):
    logdir = hydra.utils.to_absolute_path(os.path.expanduser(str(cfg.test_logdir)))
    config = get_cfg(logdir)
    checkpoint_path = pathlib.Path(logdir) / "latest.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    set_seed_everywhere(config.seed)
    if config.deterministic_run:
        enable_deterministic_run()
    logdir = pathlib.Path(config.logdir).expanduser()
    print("Logdir", logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    config.evaldir = config.evaldir or logdir / "eval_eps"
    config.videodir = config.videodir or logdir / "video"
    config.steps //= config.action_repeat
    config.eval_every //= config.action_repeat
    config.log_every //= config.action_repeat
    config.time_limit //= config.action_repeat

    if not config.simple_log:
        config.videodir.mkdir(parents=True, exist_ok=True)
    step = 0
    # step in logger is environmental step
    logger = SimpleLogger(logdir, config.action_repeat * step) if config.simple_log else FullLogger(logdir, config.videodir, config.action_repeat * step)

    print("Create envs.")
    server_manager = start_carla_servers(cfg)
    eval_eps = collections.OrderedDict()
    env_configs = server_manager.env_configs
    config.envs = len(env_configs)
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
        env_fns.append(make_env_fn(cfg, env_cfg, env_bev_noise_config, evaluation=True))

    if config.parallel:
        eavl_envs = [Parallel(fn, "process") for fn in env_fns]
    else:
        eavl_envs = [Damy(fn()) for fn in env_fns]

    acts = eavl_envs[0].action_space
    config.num_actions = acts.n if hasattr(acts, "n") else acts.shape[0]

    state = None
    print("Simulate agent.")
    eval_dataset = make_dataset(eval_eps, config)
    agent = Dreamer(
        eavl_envs[0].observation_space,
        eavl_envs[0].action_space,
        config,
        logger,
        eval_dataset,
    ).to(config.device)
    agent.requires_grad_(requires_grad=False)
    if checkpoint_path.exists():
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, weights_only=True, map_location=config.device)
        missing, unexpected = agent.load_state_dict(checkpoint, strict=False)
        if missing:
            print(f"[checkpoint] Missing keys ({len(missing)}): {missing[:5]}"+ (" ..." if len(missing) > 5 else ""))
        if unexpected:
            print(f"[checkpoint] Unexpected keys ({len(unexpected)}): {unexpected[:5]}"+ (" ..." if len(unexpected) > 5 else ""))
        print(f"[checkpoint] Resumed agent at step {agent._step}")

    # make sure eval will be executed once after config.steps
    # logger.write()
    print("Start eval.")
    simulate(
        agent,
        eavl_envs,
        eval_eps,
        config.evaldir,
        logger,
        is_eval=True,
        limit=config.dataset_size,
        episodes=int(cfg.test_episodes),
        state=state,
    )

    for env in eavl_envs:
        try:
            env.close()
        except Exception:
            pass
    stop_carla_servers(env_configs)


if __name__ == "__main__":
    main()
