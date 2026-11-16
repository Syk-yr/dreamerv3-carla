"""Track NAVSIM local trajectories in CARLA using simulation timestamps.

The tracker reuses HR's trajectory controller. CARLA poses are world-frame
(x, y, yaw in radians); NAVSIM trajectory points are x forward, y left and
begin at trajectory_dt after the observation frame.
"""
import math
from types import SimpleNamespace

import numpy as np

# Control implementation copied from the prior HR controller.
from dataclasses import dataclass
import math
import numpy as np


@dataclass(frozen=True)
class Control:
    throttle: float = 0.0
    steer: float = 0.0
    brake: float = 0.0

    def to_carla(self):
        import carla
        return carla.VehicleControl(throttle=self.throttle, steer=self.steer, brake=self.brake,
                                   hand_brake=False, reverse=False, manual_gear_shift=False)


class TrajectoryController:
    def __init__(self, config):
        self.config = config
        self.integral = 0.0
        self.previous_error = 0.0

    def reset(self):
        self.integral = 0.0
        self.previous_error = 0.0

    def brake(self):
        self.reset()
        return Control(brake=1.0)

    def run(self, trajectory, speed, speed_limit=None, remaining=None):
        cfg = self.config
        if trajectory is None or not np.isfinite(trajectory).all():
            return self.brake()
        xy = trajectory[:, :2]
        lookahead = np.clip(2 + speed * 0.5, 2, 8)
        distance = np.linalg.norm(xy, axis=1)
        forward = np.flatnonzero((xy[:, 0] > 0.2) & (distance >= lookahead))
        if len(forward):
            aim = xy[forward[0]]
        else:
            forward = np.flatnonzero(xy[:, 0] > 0.2)
            if not len(forward):
                return self.brake()
            aim = xy[forward[-1]]
        curvature = 2 * aim[1] / max(float(aim @ aim), 1e-4)
        wheel_angle = math.atan(cfg.wheelbase * curvature)
        # UE4 PhysX applies this speed-dependent scale internally (speed km/h).
        curve = np.asarray(cfg.steering_curve, dtype=float)
        effective_max = cfg.max_steer_radians * np.interp(abs(speed)*3.6, curve[:, 0], curve[:, 1])
        # Network y-left positive turn -> CARLA negative/right-handed steer sign.
        steer = float(np.clip(-wheel_angle/effective_max, -1, 1))
        # Average over 2.5 seconds to detect planned acceleration from rest.
        n = min(max(1, round(2.5 / cfg.model_dt)), len(xy))
        target = float(np.linalg.norm(np.diff(np.vstack([[0, 0], xy[:n]]), axis=0), axis=1).sum() / (n*cfg.model_dt))
        target = min(target, cfg.max_speed)
        if speed_limit is not None and speed_limit > 0:
            target = min(target, speed_limit)
        if remaining is not None:
            target = min(target, math.sqrt(max(0, 2*2.0*remaining)))
        if target < 0.15:
            return self.brake()
        error = target-speed

        proposed = float(np.clip(self.integral + error*cfg.control_dt, -7.5, 7.5))
        unconstrained = 0.45*error + 0.1*proposed
        if -1 <= unconstrained <= 0.75 or error*unconstrained < 0:
            self.integral = proposed
        derivative = (error-self.previous_error)/cfg.control_dt
        self.previous_error = error
        output = 0.45*error + 0.1*self.integral + 0.01*derivative
        if error < -0.2:
            return Control(steer=steer, brake=float(np.clip(-output, 0, 1)))
        return Control(throttle=float(np.clip(output, 0, 0.75)), steer=steer)


def wheelbase_from_world(wheel_positions_cm, actor_matrix):
    wheels = np.asarray(wheel_positions_cm, dtype=float) / 100.0
    if wheels.shape != (4, 3) or not np.isfinite(wheels).all():
        raise ValueError('Invalid wheel positions')
    points = np.column_stack([wheels, np.ones(4)])
    local = points @ np.linalg.inv(np.asarray(actor_matrix, dtype=float)).T
    x = np.sort(local[:, 0])
    wheelbase = float(x[2:].mean() - x[:2].mean())
    if not 1.0 <= wheelbase <= 5.0:
        raise ValueError(f'Unreasonable wheelbase {wheelbase} m')
    return wheelbase


class NavsimTrajectoryController:
    def __init__(self, config):
        self.trajectory_dt = float(getattr(config, 'trajectory_dt', 0.5))
        self.resample_dt = float(getattr(config, 'resample_dt', 0.1))
        self.control_dt = float(config.control_dt)
        if not all(math.isfinite(x) and x > 0 for x in
                   (self.trajectory_dt, self.resample_dt, self.control_dt)):
            raise ValueError('trajectory, resampling and control intervals must be positive')
        if not (config.wheelbase > 0 and config.max_steer_radians > 0 and config.max_speed > 0):
            raise ValueError('Invalid vehicle geometry or maximum speed')
        curve = np.asarray(config.steering_curve, dtype=float)
        if (curve.ndim != 2 or curve.shape[1] != 2 or len(curve) == 0
                or not np.isfinite(curve).all() or np.any(curve[:, 1] <= 0)
                or np.any(np.diff(curve[:, 0]) < 0)):
            raise ValueError('Invalid CARLA steering curve')
        cfg = SimpleNamespace(wheelbase=float(config.wheelbase),
                              max_steer_radians=float(config.max_steer_radians),
                              steering_curve=curve, max_speed=float(config.max_speed),
                              model_dt=self.resample_dt, control_dt=self.control_dt)
        self.tracker = TrajectoryController(cfg)
        self.reset()

    def reset(self):
        self.tracker.reset()
        self._plan = None
        self._start = None
        self._last_time = None

    def set_plan(self, trajectory, pose, timestamp):
        traj = np.asarray(trajectory, dtype=float)
        pose = np.asarray(pose, dtype=float)
        if (traj.ndim != 2 or traj.shape[1] != 3 or not len(traj)
                or not np.isfinite(traj).all() or pose.shape != (3,)
                or not np.isfinite(pose).all() or not math.isfinite(timestamp)):
            raise ValueError('Invalid trajectory, CARLA pose or simulation timestamp')
        if self._last_time is not None and timestamp < self._last_time - 1e-6:
            raise ValueError('Plan timestamp precedes last control timestamp')
        c, s = math.cos(pose[2]), math.sin(pose[2])
        # NAVSIM left-positive -> CARLA right-positive -> CARLA world frame.
        local = traj[:, :2] * [1.0, -1.0]
        rotation = np.array([[c, -s], [s, c]])
        self._plan = local @ rotation.T + pose[:2]
        self._origin = pose[:2].copy()
        self._start = float(timestamp)

    def run(self, pose, speed, timestamp):
        pose = np.asarray(pose, dtype=float)
        if (self._plan is None or pose.shape != (3,) or not np.isfinite(pose).all()
                or not math.isfinite(speed) or not math.isfinite(timestamp)):
            return self.tracker.brake()
        elapsed = float(timestamp) - self._start
        if elapsed < -1e-6 or (self._last_time is not None and timestamp < self._last_time - 1e-6):
            return self.tracker.brake()
        self._last_time = float(timestamp)
        horizon = len(self._plan) * self.trajectory_dt
        # Do not extrapolate a stale plan or silently hold its final waypoint.
        count = int(math.floor((horizon - max(0.0, elapsed) + 1e-8) / self.resample_dt))
        if count < 1:
            return self.tracker.brake()
        times = max(0.0, elapsed) + self.resample_dt * np.arange(1, count + 1)
        source_t = self.trajectory_dt * np.arange(1, len(self._plan) + 1)
        # t=0 is the observation-frame vehicle position, not the first prediction.
        source_t = np.r_[0.0, source_t]
        points = np.vstack([self._origin, self._plan])
        world = np.column_stack([np.interp(times, source_t, points[:, axis]) for axis in (0, 1)])
        c, s = math.cos(pose[2]), math.sin(pose[2])
        inverse = np.array([[c, s], [-s, c]])
        local = (world - pose[:2]) @ inverse.T
        local[:, 1] *= -1.0
        return self.tracker.run(local, max(0.0, float(speed)))
