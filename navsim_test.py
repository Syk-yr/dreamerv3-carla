"""Run a NAVSIM planner on the CARLA servers configured in train_envs."""
from contextlib import suppress
import json
import math
from pathlib import Path
import random
from types import SimpleNamespace

import hydra
import numpy as np
from stable_baselines3.common.vec_env import SubprocVecEnv

from envs.gym_carla_rlbirdview import env_configs_from_cfg, make_env_fn, start_carla_servers, stop_carla_servers
from envs.navsim_control import NavsimTrajectoryController


def drive(envs, ports, planner, run, period, write, initial_obs=None):
    """Workers advance in parallel. Indices stay bound to their original ports across auto-resets."""
    n = len(ports)
    episodes = [1] * n
    steps = [0] * n
    controllers = [None] * n
    rng = [random.Random(f"{run.seed}:{port}") for port in ports]
    while True:
        states = envs.env_method("state", float(run.trajectory_reference_offset))
        due = [i for i in range(n) if steps[i] % period == 0]
        records = []
        for i, state in enumerate(states):
            if state["port"] != ports[i]:
                raise RuntimeError(f"Expected port {ports[i]}, received {state['port']}")
            if steps[i] == 0:
                vehicle = envs.env_method("vehicle_control_parameters", indices=i)[0]
                controllers[i] = NavsimTrajectoryController(SimpleNamespace(
                    **vehicle, max_speed=float(run.max_speed), control_dt=float(run.control_interval),
                    trajectory_dt=float(run.trajectory_interval), resample_dt=0.1))
                print(f"[{ports[i]}] episode {episodes[i]}: {state['task']}", flush=True)
                write(dict(event="start", port=ports[i], episode=episodes[i], task=state["task"],
                           vehicle_id=state["vehicle_id"]))
            records.append(dict(port=ports[i], episode=episodes[i], step=steps[i], frame=state["frame"],
                                simulation_time=state["time"], vehicle_id=state["vehicle_id"]))
        if due:
            inputs = envs.env_method("get_raw_observation", indices=due)
            seeds = [rng[i].getrandbits(63) for i in due]
            for i, obs in zip(due, inputs):
                if int(obs["cam_f0"]["frame"]) != states[i]["frame"]:
                    raise RuntimeError(f"Observation and vehicle state frames differ on port {ports[i]}")
            trajectories = planner.predict_batch(inputs, seeds)
            for i, trajectory, seed in zip(due, trajectories, seeds):
                controllers[i].set_plan(trajectory, states[i]["pose"], states[i]["time"])
                records[i].update(trajectory=trajectory.tolist())
                if getattr(run, "planner", "diffusiondrive") == "diffusiondrive":
                    records[i]["diffusion_seed"] = seed

        actions = []
        for controller, state in zip(controllers, states):
            control = controller.run(state["pose"], state["speed"], state["time"])
            actions.append(dict(throttle=control.throttle, steer=control.steer, brake=control.brake))
        # SubprocVecEnv resets only finished workers before returning. infos still describes the OLD episode.
        _, rewards, dones, infos = envs.step(actions)
        for i, (done, info) in enumerate(zip(dones, infos)):
            outcome = info["terminal_debug"]["outcome"] if done else None
            write(dict(records[i], control=actions[i], reward=float(rewards[i]), done=bool(done), outcome=outcome,
                       route_completion=info.get("route_completion"), collision=info.get("collision")))
            if done:
                print(f"[{ports[i]}] episode {episodes[i]}: {outcome}", flush=True)
                episodes[i] += 1
                steps[i] = 0  # New actor: rebuild its controller and replan from its reset observation next tick.
            else:
                steps[i] += 1


def run_planner(cfg, drive_fn, evaluation=True):
    run = cfg.navsim_run
    if getattr(run, "planner", "diffusiondrive") == "drift":
        from agent.navsim.drift_planner.adapter import DriftPlanner as Planner
    elif getattr(run, "planner", "diffusiondrive") == "diffusiondrive":
        from agent.navsim.diffusiondrive.adapter import DiffusionDrivePlanner as Planner
    else:
        raise ValueError(f"Unknown planner {run.planner!r}")
    dt, replan = float(run.control_interval), float(run.replan_interval)
    if not (0 < dt <= replan and math.isclose(replan/dt, round(replan/dt), abs_tol=1e-7)):
        raise ValueError("replan_interval must be a positive multiple of control_interval")
    if not math.isclose(float(run.trajectory_interval), Planner.trajectory_interval):
        raise ValueError("trajectory_interval does not match the model output sampling")
    checkpoint = hydra.utils.to_absolute_path(str(Path(run.checkpoint).expanduser()))
    anchor = hydra.utils.to_absolute_path(str(Path(run.anchor).expanduser()))
    for path in (checkpoint, anchor):
        if not Path(path).is_file():
            raise FileNotFoundError(f"Planner asset not found: {path}")
    output = Path(hydra.utils.to_absolute_path(str(Path(run.output).expanduser())))
    output.parent.mkdir(parents=True, exist_ok=True)
    manager = envs = None
    try:
        manager = start_carla_servers(cfg) if run.start_server else None
        configs = manager.env_configs if manager is not None else env_configs_from_cfg(cfg)
        if not configs:
            raise ValueError("Configure at least one CARLA server in train_envs")
        for conf in configs:
            conf["env_configs"].setdefault("full_route", True)
        envs = SubprocVecEnv([make_env_fn(cfg, conf, evaluation=evaluation) for conf in configs], start_method="spawn")
        initial_obs = envs.reset()  # Only the initial reset comes from this entry point.
        envs.env_method("validate_simulation_timing", dt)
        planner = Planner(checkpoint, anchor, device=str(run.device), seed=int(run.seed),
                          route_distance=float(run.route_distance), route_threshold=float(run.route_threshold),
                          lidar_rotation=cfg.agent[cfg.actors[cfg.ev_id].agent].obs_configs.lidar_pc.rotation)
        profile = run.get("camera_profile")
        if profile:
            from agent.navsim.camera_alignment import load_profile
            profile = hydra.utils.to_absolute_path(str(Path(profile).expanduser()))
            load_profile(planner, profile, checkpoint)
        ports = [int(conf["port"]) for conf in configs]
        with output.open("w", encoding="utf8", buffering=1) as log:
            def write(record):
                log.write(json.dumps(record, allow_nan=False, default=lambda v: v.tolist() if isinstance(v, np.ndarray)
                                     else v.item() if isinstance(v, np.generic) else str(v)) + "\n")
            write(dict(event="run", ports=ports, camera_profile=profile, checkpoint=checkpoint, anchor=anchor, control_interval=dt,
                       replan_interval=replan, trajectory_interval=float(run.trajectory_interval)))
            drive_fn(envs, ports, planner, run, round(replan/dt), write, initial_obs)
    finally:
        try:
            if envs is not None:
                with suppress(EOFError, BrokenPipeError, ConnectionResetError):
                    envs.close()
        finally:
            if manager is not None:
                stop_carla_servers(manager.env_configs)


@hydra.main(config_path="configs", config_name="diffusion", version_base="1.1")
def main(cfg):
    run_planner(cfg, drive)


if __name__ == "__main__":
    main()
