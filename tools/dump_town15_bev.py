#!/usr/bin/env python3
"""Dump a few Town15 BEV images (5 ppm, 128 px = identical format to Town03).

Creates one env on a running CARLA, walks over a spread of task indices (the
routes are generated ring by ring, so a spread hits different roundabouts),
resets, drives two ticks and saves the rendered birdview.

    python tools/dump_town15_bev.py --port 30020 \
        --out envs/carla_gym/envs/roundabout/Town15/bev_samples --count 8
"""

import argparse
import os

import carla
import gym
import numpy as np
from PIL import Image

import envs.carla_gym  # noqa: F401  (registers Endless-v0)

# Town15 now has a 5 ppm h5, so this is exactly the Town03 `birdview` config.
OBS = {
    "birdview": {
        "module": "birdview.chauffeurnet",
        "width_in_pixels": 128,
        "pixels_ev_to_bottom": 32,
        "pixels_per_meter": 5.0,
        "history_idx": [-16, -11, -6, -1],
        "scale_bbox": True,
        "scale_mask_col": 1.0,
        "masks": False,
    },
    "speed": {"module": "actor_state.speed"},
    "control": {"module": "actor_state.control"},
    "velocity": {"module": "actor_state.velocity"},
    "route": {"module": "actor_state.route", "route_steps": 10},
}
REWARD = {"hero": {"entry_point": "reward.valeo_action:ValeoAction", "kwargs": {}}}
TERMINAL = {"hero": {"entry_point": "terminal.valeo:Valeo", "kwargs": {
    "is_timeout": True, "max_step": 500, "exploration_suggest": True, "eval_mode": False,
    "no_run_rl": False, "no_run_stop": False}}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=30020)
    ap.add_argument("--carla_map", default="Town15")
    ap.add_argument("--out", default="envs/carla_gym/envs/roundabout/Town15/bev_samples")
    ap.add_argument("--count", type=int, default=8)
    ap.add_argument("--zoom", type=int, default=3, help="integer upscale for viewing")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    env = gym.make(
        "Endless-v0",
        carla_map=args.carla_map,
        obs_configs={"hero": OBS},
        reward_configs=REWARD,
        terminal_configs=TERMINAL,
        host=args.host,
        port=args.port,
        seed=0,
        no_rendering=True,
        num_zombie_vehicles=[2, 4],
        num_zombie_walkers=[0, 1],
        weather_group="ClearNoon",
    )
    try:
        n_tasks = len(env.unwrapped._all_tasks)
        print(f"{args.carla_map}: tasks={n_tasks}")
        idxs = np.linspace(0, max(0, n_tasks - 1), args.count).astype(int)
        for k, idx in enumerate(idxs):
            env.unwrapped.set_task_idx(int(idx))
            try:
                obs = env.reset()
            except Exception as exc:
                print("  task %3d: reset failed (%s), skipped" % (idx, type(exc).__name__))
                continue
            ev = "hero"
            img = obs[ev]["birdview"]["rendered"]
            for _ in range(2):
                obs, _r, _d, _i = env.step({ev: carla.VehicleControl(throttle=0.35, steer=0.0, gear=1)})
                img = obs[ev]["birdview"]["rendered"]
            tf = env.unwrapped._ev_handler.ego_vehicles[ev].vehicle.get_transform()
            route = env.unwrapped._ev_handler.ego_vehicles[ev].route_plan
            road = (img == np.array([46, 52, 54])).all(-1).mean()
            lane = ((img == np.array([255, 0, 255])) | (img == np.array([255, 140, 255]))).all(-1).mean()
            name = f"{args.carla_map.lower()}_task{int(idx):03d}_k{k:02d}.png"
            Image.fromarray(img).resize(
                (img.shape[1] * args.zoom, img.shape[0] * args.zoom), Image.NEAREST
            ).save(os.path.join(args.out, name))
            print(f"  task {idx:3d}: ego=({tf.location.x:7.1f},{tf.location.y:7.1f}) "
                  f"route_len={env.unwrapped._ev_handler.ego_vehicles[ev].info_criteria['route_completion']['route_length_in_m']:6.1f}m "
                  f"road={road*100:4.1f}% lane={lane*100:4.1f}% -> {name}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
