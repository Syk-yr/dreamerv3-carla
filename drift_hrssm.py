"""Drift multi-mode MPC using the existing HRSSM and CARLA vector environment."""
import argparse
from functools import partial
import json
import math
import time
from pathlib import Path

import hydra
import numpy as np
import torch

from agent.navsim.drift_planner.rollout import comfort_score, evaluate_modes, kinematic_bridge, route_progress
from navsim_test import run_planner
from net.models import WorldModel
from utils.b2d import BG_SPEED
from utils.dataset import add_to_cache, erase_over_episodes, load_episodes, make_dataset, save_episodes
from utils.risk import configure as configure_risk
from utils.tools import set_seed_everywhere


def run_path(path):
    return Path(hydra.utils.to_absolute_path(str(Path(path).expanduser())))


def model_setup(cfg, envs):
    opts = cfg.hrssm
    root = run_path(opts.run_dir)
    local = root / "latest.pt"
    source = root if local.is_file() else (run_path(opts.init_dir) if opts.init_dir else None)
    if source is None:
        if opts.mode == "test":
            raise FileNotFoundError(f"No HRSSM checkpoint at {local}; set hrssm.init_dir or train first")
        from dreamer import get_cfg
        config, _ = get_cfg([])
        config.carla_fps = 10
    else:
        config = argparse.Namespace(**json.loads((source / "config.json").read_text()))
    if getattr(config, "carla_fps", None) != 10 or config.action_repeat != 1:
        raise ValueError("Supply a native 10 Hz checkpoint (carla_fps=10, action_repeat=1)")
    if envs.action_space.shape != (2,) or not config.risk_head:
        raise ValueError("Expected signed pedal/steer and an HRSSM risk head")
    config.logdir, config.traindir = str(root), str(root / "train_eps")
    config.num_actions = 2
    config.device = str(cfg.navsim_run.device)
    configure_risk(config.risk_horizon, config.risk_dist_cap, config.risk_ttc_safe)
    set_seed_everywhere(config.seed)
    wm = WorldModel(envs.observation_space, envs.action_space, 0, config).to(config.device)
    updates, pretrained = 0, False
    if source is not None:
        ckpt = torch.load(source / "latest.pt", weights_only=True, map_location="cpu")
        if "world_model" in ckpt:
            wm.load_state_dict(ckpt["world_model"])
            updates, pretrained = ckpt["updates"], ckpt["pretrained"]
            if opts.mode == "train" and source == root:
                wm._model_opt._opt.load_state_dict(ckpt["optimizer"])
                wm._model_opt._scaler.load_state_dict(ckpt["scaler"])
        else:
            if opts.mode == "train" and source == root:
                raise ValueError("To initialize from Dreamer, use init_dir and a separate run_dir")
            weights = {k.removeprefix("_wm.").removeprefix("_orig_mod."): v
                       for k, v in ckpt.items() if k.startswith("_wm.")}
            wm.load_state_dict(weights, strict=True)
            pretrained = True
    wm.requires_grad_(False).eval()
    if opts.mode == "train":
        root.mkdir(parents=True, exist_ok=True)
        (root / "config.json").write_text(json.dumps(vars(config), indent=2))
    return wm, config, updates, pretrained


def save_model(root, wm, updates, pretrained):
    temp = root / "latest.tmp"
    torch.save(dict(world_model=wm.state_dict(), optimizer=wm._model_opt._opt.state_dict(),
                    scaler=wm._model_opt._scaler.state_dict(), updates=updates, pretrained=pretrained), temp)
    temp.replace(root / "latest.pt")


def nav_routes(raw, device):
    # Pad by repeating the last waypoint, giving extra segments zero length.
    routes = [np.asarray(o["route_plan"]["location"], dtype=np.float32).reshape(-1, 2) for o in raw]
    length = max(2, max(map(len, routes)))
    padded = np.zeros((len(raw), length, 2), np.float32)
    for i, route in enumerate(routes):
        if len(route):
            padded[i, :len(route)] = route
            padded[i, len(route):] = route[-1]
    padded[..., 1] *= -1
    return torch.as_tensor(padded, device=device)


@torch.no_grad()
def replan(planner, wm, post, last_action, raw, geometry, bridge, opts, run, trust_world, has_traffic=None):
    poses, logits = planner.predict_candidates(raw)
    device = poses.device
    speed_np = np.array([max(0, o["velocity"]["vel_xy"][0]) for o in raw], np.float32)
    wheelbase, limits = [], []
    for speed, car in zip(speed_np, geometry):
        curve = np.asarray(car["steering_curve"])
        limits.append(car["max_steer_radians"] * np.interp(speed*3.6, curve[:, 0], curve[:, 1]))
        wheelbase.append(car["wheelbase"])
    if not np.isfinite(limits).all() or min(limits) <= 0:
        raise ValueError("Invalid effective steering angles")
    tensors = [torch.as_tensor(x, dtype=poses.dtype, device=device) for x in (speed_np, wheelbase, limits)]
    actions, xy, speed_path, lateral = bridge(poses, *tensors, opts.horizon, opts.accel, opts.brake, run.max_speed)
    budget = 0.1 * speed_path.sum(-1)
    progress = route_progress(xy[:, :, -1], nav_routes(raw, device), budget, run.max_speed * opts.horizon * 0.1)
    comfort = comfort_score(actions, lateral, last_action[:, 0], opts.accel, opts.brake)
    parts = evaluate_modes(wm, post, actions, progress, comfort, wm._config.risk_horizon, opts.reward_scale, has_traffic)
    score = parts["score"]
    if not torch.isfinite(score).all():
        raise ValueError("Non-finite HRSSM trajectory score")
    native = logits.argmax(-1)
    # Drift confidence breaks exact ties in the explicit score.
    selected = logits.masked_fill(score != score.amax(1, keepdim=True), -torch.inf).argmax(1) if trust_world else native
    indices = torch.arange(len(raw), device=device)
    diagnostics = {k: v.tolist() for k, v in parts.items()}
    diagnostics.update(native=native.tolist(), selected=selected.tolist(), trajectory=poses[indices, selected].tolist())
    return actions[indices, selected].cpu().numpy(), diagnostics


def replay_row(obs, action, reward, sim_time, *, terminal=False, done=False, collision=False):
    return dict(image=obs["image"], state=obs["state"], action=action, reward=np.float32(reward),
                is_first=sim_time == 0, is_last=bool(done), is_terminal=bool(terminal),
                discount=np.float32(not terminal), sim_time=np.float32(sim_time),
                min_ttc=np.float32(obs["min_ttc"]), collision=np.float32(collision))


def drive(cfg, envs, ports, planner, run, period, write, obs):
    opts = cfg.hrssm
    wm, config, updates, pretrained = model_setup(cfg, envs)
    train = opts.mode == "train"
    root = run_path(opts.run_dir)
    bridge = kinematic_bridge
    if opts.compile_bridge and planner.device.type == "cuda":
        bridge = torch.compile(bridge, mode="reduce-overhead", fullgraph=True)
    n = len(ports)
    age = np.zeros(n, dtype=int)
    collect_b2d = "b2d" in wm.heads
    has_traffic = np.zeros(n, dtype=bool)
    if collect_b2d:
        envs.set_attr("collect_b2d", True)
    geometry = [None] * n
    pending = np.zeros((n, opts.horizon, 2), np.float32)
    previous = torch.zeros(n, 2, device=config.device)
    post = wm.dynamics.initial(n)
    if train:
        replay = load_episodes(root / "train_eps", limit=opts.replay_size)
        dataset = make_dataset(replay, config)
        active = {}
        episode_ids = [None] * n
    write(dict(event="model", hrssm_updates=updates, mode=opts.mode, horizon=opts.horizon,
               training_source=str(opts.init_dir), model_dir=str(root), accel=opts.accel, brake=opts.brake,
               reward_scale=opts.reward_scale))
    tick = 0
    saved_updates = updates
    try:
        while not opts.steps or tick < opts.steps:
            first = age == 0
            for i in np.flatnonzero(first):
                vehicle = envs.env_method("state", indices=int(i))[0]
                write(dict(event="start", port=ports[i], vehicle_id=vehicle["vehicle_id"], task=vehicle["task"], tick=tick))
                geometry[i] = envs.env_method("vehicle_control_parameters", indices=int(i))[0]
                if train:
                    episode_ids[i] = envs.get_attr("id", indices=int(i))[0]
                    row = {k: v[i] for k, v in obs.items()}
                    add_to_cache(active, episode_ids[i], replay_row(row, np.zeros(2, np.float32), 0, 0))
            with torch.no_grad():
                filtered = wm.preprocess(dict(image=obs["image"], state=obs["state"],
                                              is_first=first, is_terminal=np.zeros(n)))
                post, _ = wm.dynamics.obs_step(post, previous, wm.encoder(filtered), filtered["is_first"], sample=False)
            due = np.flatnonzero(age % period == 0).tolist()
            if due:
                raw = envs.env_method("get_raw_observation", indices=due)
                trust_world = not train or pretrained or updates >= opts.warmup_updates
                start = time.perf_counter()
                pending[due], diagnostic = replan(planner, wm, {k: v[due] for k, v in post.items()},
                                                  previous[due], raw, [geometry[i] for i in due],
                                                  bridge, opts, run, trust_world, has_traffic[due])
                elapsed_ms = (time.perf_counter() - start) * 1000
                for row, i in enumerate(due):
                    write(dict(event="plan", port=ports[i], tick=tick, episode_step=int(age[i]), controls=pending[i].tolist(),
                               frame=int(raw[row]["cam_f0"]["frame"]), world_selection=trust_world, batch_ms=elapsed_ms,
                               **{k: v[row] for k, v in diagnostic.items()}))
            actions = pending[np.arange(n), age % period]
            previous = torch.as_tensor(actions, device=config.device)
            obs, rewards, dones, infos = envs.step(actions)
            age += 1
            tick += 1
            for i, info in enumerate(infos):
                if collect_b2d:
                    has_traffic[i] = not dones[i] and info["b2d_raw"][BG_SPEED] >= .5
                write(dict(event="step", port=ports[i], tick=tick, action=actions[i], sim_time=info["sim_time"], reward=float(rewards[i]),
                           done=bool(dones[i]), route_completion=info.get("route_completion"),
                           outcome=info.get("terminal_debug", {}).get("outcome") if dones[i] else None))
                if train:
                    result = info["terminal_observation"] if dones[i] else {k: v[i] for k, v in obs.items()}
                    row = replay_row(result, actions[i], rewards[i], info["sim_time"], done=dones[i],
                                     terminal=dones[i] and result["is_terminal"], collision=info.get("collision") is not None)
                    if collect_b2d:
                        row["b2d_raw"] = info["b2d_raw"]
                    key = episode_ids[i]
                    add_to_cache(active, key, row)
                    if dones[i]:
                        episode = active.pop(key)
                        save_episodes(root / "train_eps", {key: episode})
                        replay[key] = episode
                        erase_over_episodes(replay, opts.replay_size)
            age[dones] = 0
            if train and replay and tick % opts.train_every == 0:
                wm.train()
                _, _, metrics = wm._train(next(dataset))
                wm.eval()
                updates += 1
                write(dict(event="update", tick=tick, update=updates, loss=float(metrics["model_loss"])))
                if updates % opts.save_every == 0:
                    save_model(root, wm, updates, pretrained)
                    saved_updates = updates
    finally:
        if train and updates > saved_updates:
            save_model(root, wm, updates, pretrained)


@hydra.main(config_path="configs", config_name="drift_hrssm", version_base="1.1")
def main(cfg):
    opts, run = cfg.hrssm, cfg.navsim_run
    if opts.mode not in ("train", "test") or opts.horizon not in (10, 15) or opts.steps < 0:
        raise ValueError("Use train/test, a horizon of 10 or 15 and non-negative steps")
    if not all(math.isfinite(x) and x > 0 for x in (opts.accel, opts.brake, opts.reward_scale, run.max_speed)):
        raise ValueError("Acceleration, braking, reward scale and speed cap must be positive")
    if (run.planner != "drift" or not math.isclose(run.control_interval, 0.1) or
            run.replan_interval > 0.1 * opts.horizon or min(opts.train_every, opts.save_every, opts.replay_size) < 1 or opts.warmup_updates < 0):
        raise ValueError("Invalid Drift/10 Hz rollout or training configuration")
    if opts.mode == "test" and not (run_path(opts.run_dir) / "latest.pt").is_file() and not opts.init_dir:
        raise FileNotFoundError("Set hrssm.init_dir to a native 10 Hz checkpoint, or train in hrssm.run_dir first")
    run_planner(cfg, partial(drive, cfg), evaluation=opts.mode == "test")


if __name__ == "__main__":
    main()
