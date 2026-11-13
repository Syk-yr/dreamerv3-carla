"""Run a NAVSIM-trained DiffusionDrive policy in the existing HR CARLA environment."""
import json
import math
from pathlib import Path
from types import SimpleNamespace

import hydra
import numpy as np

from agent.navsim.diffusiondrive.adapter import DiffusionDrivePlanner
from envs.gym_carla_rlbirdview import env_configs_from_cfg, make_env_fn, start_carla_servers, stop_carla_servers
from envs.navsim_control import NavsimTrajectoryController, wheelbase_from_world


def controller_for_vehicle(vehicle, run):
    physics = vehicle.get_physics_control()
    wheels = [[wheel.position.x, wheel.position.y, wheel.position.z] for wheel in physics.wheels]
    return NavsimTrajectoryController(SimpleNamespace(
        wheelbase=wheelbase_from_world(wheels, vehicle.get_transform().get_matrix()),
        max_steer_radians=float(np.deg2rad(max(w.max_steer_angle for w in physics.wheels))),
        steering_curve=[(point.x, point.y) for point in physics.steering_curve],
        max_speed=float(run.max_speed), control_dt=float(run.control_interval),
        trajectory_dt=float(run.trajectory_interval), resample_dt=0.1))


def reference_pose(pose, offset):
    pose = np.asarray(pose, dtype=np.float64).copy()
    pose[:2] += float(offset) * np.array([math.cos(pose[2]), math.sin(pose[2])])
    return pose


@hydra.main(config_path="configs", config_name="test_navsim", version_base="1.1")
def main(cfg):
    run = cfg.navsim_run
    if not run.checkpoint or not run.anchor:
        raise ValueError("Set navsim_run.checkpoint and navsim_run.anchor to compatible files")
    if int(run.max_steps) < 1:
        raise ValueError("max_steps must be positive")
    interval = float(run.control_interval)
    replan = float(run.replan_interval)
    if interval <= 0 or replan <= 0 or not math.isclose(replan / interval, round(replan / interval), abs_tol=1e-7):
        raise ValueError("replan_interval must be a positive multiple of control_interval")
    checkpoint = hydra.utils.to_absolute_path(str(Path(run.checkpoint).expanduser()))
    anchor = hydra.utils.to_absolute_path(str(Path(run.anchor).expanduser()))
    planner = DiffusionDrivePlanner(checkpoint, anchor, device=str(run.device), seed=int(run.seed),
                                    route_distance=float(run.route_distance), route_threshold=float(run.route_threshold),
                                    lidar_rotation=cfg.agent[cfg.actors[cfg.ev_id].agent].obs_configs.lidar_pc.rotation)
    if not math.isclose(float(run.trajectory_interval), planner.trajectory_interval, abs_tol=1e-8):
        raise ValueError("trajectory_interval does not match the model output sampling")
    output = Path(hydra.utils.to_absolute_path(str(Path(run.output).expanduser())))
    output.parent.mkdir(parents=True, exist_ok=True)
    manager = env = None
    try:
        # Existing servers are the default: the HR server launcher kills processes on its port.
        if run.start_server:
            manager = start_carla_servers(cfg)
            env_configs = manager.env_configs
        else:
            env_configs = env_configs_from_cfg(cfg)
        if len(env_configs) != 1:
            raise ValueError("Exactly one CARLA environment is required")
        env = make_env_fn(cfg, env_configs[0], evaluation=True)()
        route = env.select_route(run.route_id, run.route_match_index)
        obs = env.reset()
        settings = env.unwrapped.world.get_settings()
        if not settings.synchronous_mode or not math.isclose(settings.fixed_delta_seconds, interval, abs_tol=1e-6):
            raise ValueError("CARLA must use synchronous mode and the configured control interval")
        state = env.state()
        controller = controller_for_vehicle(state["vehicle"], run)
        steps_per_plan = int(round(replan / interval))
        with output.open("w", encoding="utf8") as log:
            def write(record):
                log.write(json.dumps(record, allow_nan=False,
                                     default=lambda value: value.tolist() if isinstance(value, np.ndarray)
                                     else value.item() if isinstance(value, np.generic) else str(value)) + "\n")
                log.flush()
            write({"event": "start", "route": route, "checkpoint": checkpoint, "anchor": anchor,
                   "control_interval": interval, "replan_interval": replan,
                   "trajectory_interval": float(run.trajectory_interval),
                   "trajectory_reference_offset": float(run.trajectory_reference_offset)})
            for step in range(int(run.max_steps)):
                state = env.state()
                pose = reference_pose(state["pose"], run.trajectory_reference_offset)
                record = {"step": step, "frame": state["frame"], "simulation_time": state["time"]}
                if step % steps_per_plan == 0:
                    trajectory = planner.predict(obs)
                    controller.set_plan(trajectory, pose, state["time"])
                    record["trajectory"] = trajectory.tolist()
                control = controller.run(pose, state["speed"], state["time"])
                action = [control.throttle, control.steer, control.brake]
                obs, reward, done, info = env.step(action)
                record.update(control=action, reward=float(reward), done=bool(done),
                              route_completion=info.get("route_completion"), collision=info.get("collision"))
                write(record)
                if done:
                    break
    finally:
        if env is not None:
            env.close()
        if manager is not None:
            stop_carla_servers(manager.env_configs)


if __name__ == "__main__":
    main()
