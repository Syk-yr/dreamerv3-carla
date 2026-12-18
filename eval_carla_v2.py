"""Closed-loop HR checkpoints on a fixed ordered CARLA split, without replay or learning."""
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf

from agent.dreamer_agent import Dreamer
from envs.gym_carla_rlbirdview import make_env_fn, start_carla_servers, stop_carla_servers
from utils.tools import set_seed_everywhere


def summarize(records):
    if not records:
        return {}
    stats = {key: float(np.mean([r[key] for r in records]))
             for key in ("rc", "completed", "clean", "hr_score", "speed_mps", "abs_lat_m")}
    return dict(n=len(records), outcomes=dict(Counter(r["outcome"] for r in records)), **stats)


@torch.no_grad()
def rollout(agent, env, index, seed):
    t0 = time.monotonic()
    set_seed_everywhere(seed)
    env.set_task_idx(index)
    base = env.unwrapped
    base._rng.seed(seed)
    base._tm.set_random_device_seed(seed)
    obs = env.reset()
    reset_s = time.monotonic() - t0
    start = time.monotonic()
    state = None
    frames = []
    while True:
        inputs = {k: np.expand_dims(v, 0) for k, v in obs.items() if not k.startswith("log_")}
        pred, state = agent(inputs, np.array([state is None]), state, training=False)
        action = pred["action"][0].cpu().numpy()
        if not np.isfinite(action).all() or np.max(np.abs(action)) > 1.00001:
            raise ValueError(f"Invalid policy output {action}")
        obs, reward, done, info = env.step(action)
        end = info["terminal_debug"]["end_info"]
        frames.append((end["ev_speed"], end["lat_dist"], *action, reward))
        if done:
            break
    f = np.asarray(frames)
    if not np.isfinite(f).all() or abs(info["sim_time"] - len(f) / base.carla_fps) > .005:
        raise ValueError("Non-finite values or dropped CARLA frame")
    events = info["episode_event"]
    violations = {k: len(events[k]) for k in
                  ("collisions_layout", "collisions_vehicle", "collisions_pedestrian",
                   "collisions_others", "red_light", "stop_infraction", "outside_lane", "wrong_lane")}
    return dict(index=index, seed=seed, route=int(info["b2d_route_id"]),
                scenario=info["b2d_scenario_type"], length_m=float(info["b2d_route_length_m"]),
                actors=int(info["b2d_scene_actors"]), traffic=len(base._zv_handler.zombie_vehicles),
                steps=len(f), speed_mps=float(f[:, 0].mean()), abs_lat_m=float(np.abs(f[:, 1]).mean()),
                acc_cmd=float(f[:, 2].mean()), abs_steer=float(np.abs(f[:, 3]).mean()),
                reward=float(f[:, 4].sum()), sim_time=float(info["sim_time"]),
                rc=float(end["route_completion_ratio"]), outcome=end["outcome"],
                hr_score=float(info["episode_stat"]["score_composed"]),
                completed=bool(end["c_success"]), clean=bool(end["c_success"] and not any(violations.values())),
                reset_s=round(reset_s, 2), drive_s=round(time.monotonic() - start, 2), **violations)


@hydra.main(config_path="configs", config_name="train_dreamer", version_base="1.1")
def main(cfg):
    logdir = Path(cfg.test_logdir).expanduser()
    config = SimpleNamespace(**json.loads((logdir / "config.json").read_text()))
    step = int(cfg.eval_checkpoint)
    weights = logdir / f"{step}.pt"
    if not weights.is_file():
        raise FileNotFoundError(weights)
    config.compile = False
    config.collect_dyn_sample = False
    config.eval_noise = 0.0
    config.envs = 1
    set_seed_everywhere(config.seed)
    suite = cfg.train_envs[0].env_configs
    routes = Path(suite.route_file)
    stem = f"{routes.stem}_{step}" + str(cfg.get("eval_suffix", ""))
    out = logdir / "closed_loop"
    out.mkdir(parents=True, exist_ok=True)
    results = out / f"{stem}.jsonl"
    metadata = dict(step=step, sha256=hashlib.sha256(routes.read_bytes()).hexdigest(),
                    suite=OmegaConf.to_container(suite, resolve=True), seed=int(cfg.seed),
                    terminal=OmegaConf.to_container(cfg.actors.hero.terminal, resolve=True),
                    mode="posterior mode, actor mode")
    meta_path = out / f"{stem}.config.json"
    if meta_path.exists() and metadata != json.loads(meta_path.read_text()):
        raise ValueError("Split/settings changed. Specify a different +eval_suffix.")
    meta_path.write_text(json.dumps(metadata, indent=2))
    rows = [json.loads(line) for line in results.read_text().splitlines()] if results.exists() else []
    done = {r["index"] for r in rows}
    if len(done) != len(rows):
        raise ValueError("Duplicated evaluation indices")
    manager = start_carla_servers(cfg)
    env = None
    try:
        if len(manager.env_configs) != 1:
            raise ValueError("Use one CARLA process per evaluation shard")
        env = make_env_fn(cfg, manager.env_configs[0], evaluation=True)()
        env.unwrapped.set_evaluation(True)
        config.num_actions = env.action_space.shape[0]
        agent = Dreamer(env.observation_space, env.action_space, config,
                        SimpleNamespace(step=step), None).to(config.device)
        agent.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        agent.eval().requires_grad_(False)
        n = env.unwrapped.num_tasks
        indices = cfg.get("eval_indices", list(range(n)))
        for idx in indices:
            idx = int(idx)
            if idx in done:
                continue
            if not 0 <= idx < n:
                raise IndexError(idx)
            row = rollout(agent, env, idx, int(cfg.seed) + idx)
            if cfg.get("require_sequential_ids", True) and row["route"] != idx:
                raise RuntimeError(f"Route substitution at index {idx}")
            with results.open("a") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            done.add(idx)
            print(f"step={step} {row['scenario']} #{idx} {row['outcome']} "
                  f"rc={row['rc']:.3f} v={row['speed_mps']:.2f} reset={row['reset_s']}s "
                  f"drive={row['drive_s']}s", flush=True)
        print(json.dumps(summarize(rows)), flush=True)
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            stop_carla_servers(manager.env_configs)


if __name__ == "__main__":
    main()
