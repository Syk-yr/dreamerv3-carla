#!/usr/bin/env python3
"""Wire Town15 roundabout routes into the endless env + verify BEV/route.

1. copies the generated routes_2.xml into the repo (done outside this script);
2. `EndlessEnv` prefers `routes_2.xml` for Town15 (Town03 keeps `routes.xml`);
3. creates one Town15 env against a *fresh* CARLA server, spawns the ego on a
   generated route and checks that:
     - the route plan is long (> 100 m)  -> routes_2.xml was picked up
     - the BEV image has road pixels      -> the 8 ppm h5 matches the map
   then prints the first/last waypoint and the BEV statistics.
"""

import numpy as np
import carla
import gym

import envs.carla_gym  # noqa: F401  (registers Endless-v0)


OBS = {
    "birdview": {
        "module": "birdview.chauffeurnet",
        "width_in_pixels": 208,
        "pixels_ev_to_bottom": 52,
        "pixels_per_meter": 8.0,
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
TERMINAL = {
    "hero": {
        "entry_point": "terminal.valeo:Valeo",
        "kwargs": {
            "is_timeout": True,
            "max_step": 500,
            "exploration_suggest": True,
            "eval_mode": False,
            "no_run_rl": False,
            "no_run_stop": False,
        },
    }
}


def main():
    env = gym.make(
        "Endless-v0",
        carla_map="Town15",
        obs_configs={"hero": OBS},
        reward_configs=REWARD,
        terminal_configs=TERMINAL,
        host="localhost",
        port=30020,
        seed=0,
        no_rendering=True,
        num_zombie_vehicles=[0, 1],
        num_zombie_walkers=[0, 1],
        weather_group="ClearNoon",
    )
    try:
        obs = env.reset()
        ev = "hero"
        route = env.unwrapped._ev_handler.ego_vehicles[ev].info_criteria["route_completion"]
        print(f"route: length={route['route_length_in_m']:.1f} m  completed={route['route_completed_in_m']:.1f} m")
        bv = obs[ev]["birdview"]
        print("birdview keys:", list(bv.keys()))
        img = bv["rendered"]
        print("rendered:", img.shape, img.dtype, "mean", float(img.mean()), "nonblack", float((img.sum(-1) > 0).mean()))
        for i in range(3):
            action = {ev: carla.VehicleControl(throttle=0.3, steer=0.0, brake=0.0, gear=1)}
            obs, reward, done, info = env.step(action)
            img = obs[ev]["birdview"]["rendered"]
            print(f"  step {i}: reward={float(reward[ev]):+.3f} done={bool(done[ev])} "
                  f"bev_nonblack={float((img.sum(-1) > 0).mean()):.3f} "
                  f"road={float((img == np.array([46, 52, 54])).all(-1).mean()):.3f}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
