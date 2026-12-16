"""Collect disjoint route samples with HR's PID for offline camera calibration."""
from pathlib import Path
import random

import hydra
import numpy as np

from agent.navsim.diffusiondrive.adapter import TransfuserConfig, build_features, carla_rotation_matrix
from agent.rule_agent import PIDController
from envs.gym_carla_rlbirdview import make_env_fn, start_carla_servers, stop_carla_servers


def collect(env, cfg, root):
    town = env.unwrapped.carla_map
    if any(next((root / split / town).rglob("*.npz"), None) for split in ("calibration", "holdout")):
        raise FileExistsError(f"Select a fresh sample directory for {town} to keep routes disjoint")
    tasks = list(enumerate(env.unwrapped._all_tasks))
    random.Random(cfg.seed).shuffle(tasks)
    model_cfg = TransfuserConfig()
    rotation = carla_rotation_matrix(cfg.agent.navsim.obs_configs.lidar_pc.rotation)
    used = set()
    for index, task in tasks:
        route = task["route_id"]
        if route in used:
            continue
        split = "calibration" if len(used) < 4 else "holdout"
        out = root / split / town / str(route)
        out.mkdir(parents=True, exist_ok=True)
        env.set_task_idx(index)
        env.reset()
        pid = PIDController(1 / cfg.navsim_run.control_interval)
        for step in range(61):
            if step % 10 == 0:
                features = build_features(env.get_raw_observation(), model_cfg, rotation)
                camera = features["camera_feature"].permute(1, 2, 0).mul(255).round().byte().numpy()
                np.savez_compressed(out / f"{step:04d}.npz", camera=camera,
                                    lidar=features["lidar_feature"].numpy(),
                                    status=features["status_feature"].numpy())
            if step == 60:
                break
            acc, steer = pid.get_control(env)
            action = np.array([max(0, acc), steer, max(0, -acc)], dtype=np.float32)
            _, _, done, _ = env.step(action)
            if done:
                break
        used.add(route)
        print(f"{town} route={route} split={split} last_step={step}", flush=True)
        if len(used) == 6:
            return
    raise ValueError(f"{town} has fewer than six distinct routes")


@hydra.main(config_path="../../configs", config_name="diffusion", version_base="1.1")
def main(cfg):
    root = Path(hydra.utils.to_absolute_path(str(cfg.sample_dir)))
    manager = start_carla_servers(cfg)
    try:
        for ec in manager.env_configs:
            ec["env_configs"]["full_route"] = True
            env = make_env_fn(cfg, ec)()
            try:
                collect(env, cfg, root)
            finally:
                env.close()
    finally:
        stop_carla_servers(manager.env_configs)


if __name__ == "__main__":
    main()
