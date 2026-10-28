#!/usr/bin/env python3
"""Break down where Town15 episode setup time goes.

Times (a) the GlobalRoutePlanner graph build, (b) one `trace_route` call,
(c) the full per-route planning loop that `TaskVehicle._init_route` performs,
(d) a cold and a warm `env.reset()`.
"""

import time

import carla
import gym
import numpy as np
import xml.etree.ElementTree as ET

import envs.carla_gym  # noqa: F401
from envs.carla_gym.agents.navigation.global_route_planner import GlobalRoutePlanner

OBS = {"birdview": {"module": "birdview.chauffeurnet", "width_in_pixels": 128,
                    "pixels_ev_to_bottom": 32, "pixels_per_meter": 5.0,
                    "history_idx": [-16, -11, -6, -1], "scale_bbox": True,
                    "scale_mask_col": 1.0, "masks": False},
       "speed": {"module": "actor_state.speed"},
       "control": {"module": "actor_state.control"},
       "velocity": {"module": "actor_state.velocity"},
       "route": {"module": "actor_state.route", "route_steps": 10}}
REWARD = {"hero": {"entry_point": "reward.valeo_action:ValeoAction", "kwargs": {}}}
TERMINAL = {"hero": {"entry_point": "terminal.valeo:Valeo", "kwargs": {
    "is_timeout": True, "max_step": 500, "exploration_suggest": True, "eval_mode": False,
    "no_run_rl": False, "no_run_stop": False}}}


def main():
    c = carla.Client("localhost", 30020)
    c.set_timeout(120.0)
    t0 = time.time()
    world = c.load_world("Town15")
    print(f"load_world                {time.time()-t0:6.2f}s")
    m = world.get_map()

    t0 = time.time()
    p = GlobalRoutePlanner(m, 2.0)
    build = time.time() - t0
    print(f"GlobalRoutePlanner build  {build:6.2f}s   (graph nodes ~{len(p._graph) if hasattr(p,'_graph') else '?'})")

    tree = ET.parse("/home/syk/workspace/HR/envs/carla_gym/envs/roundabout/Town15/routes_2.xml")
    route = [(float(w.get("x")), float(w.get("y")), float(w.get("z")))
             for w in list(tree.getroot())[0].iter("waypoint")]
    print(f"route 0: {len(route)} waypoints")

    locs = [carla.Location(x=x, y=y, z=z) for x, y, z in route]
    t0 = time.time()
    for i in range(len(locs) - 1):
        p.trace_route(locs[i], locs[i + 1])
    total = time.time() - t0
    print(f"trace_route x{len(locs)-1}          {total:6.2f}s  -> {total/max(1,len(locs)-1)*1000:.0f} ms/call")

    env = gym.make("Endless-v0", carla_map="Town15", obs_configs={"hero": OBS},
                   reward_configs=REWARD, terminal_configs=TERMINAL, host="localhost",
                   port=30020, seed=0, no_rendering=True,
                   num_zombie_vehicles=[2, 4], num_zombie_walkers=[0, 1],
                   weather_group="ClearNoon")
    try:
        t0 = time.time()
        env.reset()
        print(f"env.reset() cold          {time.time()-t0:6.2f}s")
        for i in range(3):
            env.unwrapped.set_task_idx((i + 1) * 17 % len(env.unwrapped._all_tasks))
            t0 = time.time()
            env.reset()
            print(f"env.reset() warm #{i+1}      {time.time()-t0:6.2f}s")
        t0 = time.time()
        for _ in range(20):
            env.step({"hero": carla.VehicleControl(throttle=0.4, gear=1)})
        print(f"20 env.step()             {time.time()-t0:6.2f}s")
    finally:
        env.close()


if __name__ == "__main__":
    main()
