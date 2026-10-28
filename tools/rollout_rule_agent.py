#!/usr/bin/env python3
"""Drive N random Town15 roundabout routes with the PID rule agent.

The rule agent is `agent/rule_agent.py:PIDController`, the same controller the
repo uses for tuning; it consumes the `pid_info` dict that the birdview wrapper
builds from `route`/`speed` observations.  BEV images are written only when
`--save-dir` is given, so this script can never leak images into a training run.

    python tools/rollout_rule_agent.py --port 30020 --count 10 \
        --save-dir envs/carla_gym/envs/roundabout/Town15/bev_samples/rule_agent
"""

import argparse
import csv
import os

import carla
import gym
import numpy as np

import envs.carla_gym  # noqa: F401  (registers Endless-v0)
from agent.rule_agent import PIDController

OBS = {
    "birdview": {"module": "birdview.chauffeurnet", "width_in_pixels": 128,
                 "pixels_ev_to_bottom": 32, "pixels_per_meter": 5.0,
                 "history_idx": [-16, -11, -6, -1], "scale_bbox": True,
                 "scale_mask_col": 1.0, "masks": False},
    "speed": {"module": "actor_state.speed"},
    "control": {"module": "actor_state.control"},
    "velocity": {"module": "actor_state.velocity"},
    "route": {"module": "actor_state.route", "route_steps": 10},
}
REWARD = {"hero": {"entry_point": "reward.valeo_action:ValeoAction", "kwargs": {}}}
TERMINAL = {"hero": {"entry_point": "terminal.valeo:Valeo", "kwargs": {
    "is_timeout": True, "max_step": 500, "exploration_suggest": True,
    "eval_mode": False, "no_run_rl": False, "no_run_stop": False}}}


def pid_info(obs_ev):
    route = obs_ev["route"]
    heading = float(np.asarray(route["ev_heading"]).reshape(-1)[0])
    return {
        "waypoint": np.asarray(route["route_points"]).reshape(-1, 3)[-1],
        "ev_pos": np.asarray(route["ev_pos"]).reshape(2),
        "ev_heading": np.array([np.cos(heading), np.sin(heading)], dtype=np.float32),
        "forward_speed": float(np.asarray(obs_ev["speed"]["forward_speed"]).reshape(-1)[0]),
    }


def to_control(acc, steer):
    acc = float(np.clip(acc, -1.0, 1.0))
    steer = float(np.clip(steer, -1.0, 1.0))
    return carla.VehicleControl(throttle=max(0.0, acc), brake=max(0.0, -acc),
                                steer=steer, gear=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=30020)
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--target-speed", type=float, default=7.0)
    ap.add_argument("--save-dir", default="")
    ap.add_argument("--zoom", type=int, default=3)
    ap.add_argument("--csv", default="")
    args = ap.parse_args()

    save = bool(args.save_dir)
    if save:
        os.makedirs(args.save_dir, exist_ok=True)
        from PIL import Image

    env = gym.make("Endless-v0", carla_map="Town15", obs_configs={"hero": OBS},
                   reward_configs=REWARD, terminal_configs=TERMINAL,
                   host=args.host, port=args.port, seed=0, no_rendering=True,
                   num_zombie_vehicles=[4, 8], num_zombie_walkers=[0, 2],
                   weather_group="ClearNoon")
    rows = []
    try:
        n_tasks = len(env.unwrapped._all_tasks)
        rng = np.random.RandomState(args.seed)
        picks = rng.choice(n_tasks, size=min(args.count, n_tasks), replace=False)
        print(f"tasks={n_tasks}  running {len(picks)} random routes -> {picks.tolist()}")

        for k, idx in enumerate(picks):
            env.unwrapped.set_task_idx(int(idx))
            rule = PIDController(FPS=25)
            rule.target_speed = args.target_speed
            obs = env.reset()
            total_reward, steps, done = 0.0, 0, False
            info_h, shots = {}, 0
            while not done and steps < args.max_steps:
                acc, steer = rule.get_control_from_info(pid_info(obs["hero"]))
                obs, reward, done, info = env.step({"hero": to_control(acc, steer)})
                # done["hero"] is {"done": bool, "success": bool}
                done = bool(done["hero"]["done"]) if isinstance(done["hero"], dict) else bool(done["hero"])
                info_h = info["hero"]
                total_reward += float(reward["hero"])
                steps += 1
                if save and steps in (1, args.max_steps // 2) or (save and done):
                    img = obs["hero"]["birdview"]["rendered"]
                    Image.fromarray(img).resize(
                        (img.shape[1] * args.zoom, img.shape[0] * args.zoom), Image.NEAREST
                    ).save(os.path.join(args.save_dir, f"task{int(idx):03d}_step{steps:03d}.png"))
                    shots += 1
            rc = info_h.get("route_completion", {}) or {}
            length = float(rc.get("route_length_in_m", 0.0))
            done_m = float(rc.get("route_completed_in_m", 0.0))
            tdbg = info_h.get("terminal_debug", {}) or {}
            row = {
                "task": int(idx), "steps": steps,
                "route_len_m": round(length, 1),
                "completed_pct": round(100.0 * done_m / length, 1) if length > 0 else 0.0,
                "reward_sum": round(total_reward, 2),
                "collision": int(info_h.get("collision") is not None),
                "timeout": int(bool(info_h.get("timeout", False))),
                "outcome": tdbg.get("outcome", "running"),
                "images": shots,
            }
            rows.append(row)
            print(f"  {k+1:2d}/{len(picks)} task {int(idx):3d}: {row['steps']:3d} steps, "
                  f"{row['completed_pct']:5.1f}% of {row['route_len_m']:5.1f} m, "
                  f"R={row['reward_sum']:+7.2f}, collision={row['collision']}, {row['outcome']}")
    finally:
        env.close()

    if rows:
        print("\n== summary ==")
        print(f"  episodes        {len(rows)}")
        print(f"  completed<99%   {sum(r['completed_pct'] < 99 for r in rows)}")
        print(f"  collisions      {sum(r['collision'] for r in rows)}")
        print(f"  timeouts        {sum(r['timeout'] for r in rows)}")
        print(f"  mean steps      {np.mean([r['steps'] for r in rows]):.0f}")
        print(f"  mean completed  {np.mean([r['completed_pct'] for r in rows]):.1f}%")
        print(f"  mean reward     {np.mean([r['reward_sum'] for r in rows]):+.2f}")
        outcomes = {}
        for r in rows:
            outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
        print(f"  outcomes        {outcomes}")
        out_csv = args.csv or (os.path.join(args.save_dir, "rollout.csv") if save else "")
        if out_csv:
            with open(out_csv, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
            print("  csv ->", out_csv)


if __name__ == "__main__":
    main()
