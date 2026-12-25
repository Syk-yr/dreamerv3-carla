"""Track planner trajectories with HR or the B2D PID. No implicit creep override."""
from collections import deque
import math

import numpy as np


class PID:
    def __init__(self, gains, dt):
        self.kp, self.ki, self.kd = gains
        self.dt = dt
        n = max(2, round(2. / dt))
        self.history = deque([0.] * n, maxlen=n)

    def step(self, error):
        self.history.append(error)
        return (self.kp * error + self.ki * np.mean(self.history)
                + self.kd * (error - self.history[-2]) * .05 / self.dt)


class HRTracker:
    """Feed the existing HR NAVSIM tracker absolute CARLA poses and ego-relative plans."""
    def __init__(self, dt, interval, geometry, max_speed):
        from types import SimpleNamespace
        from envs.navsim_control import NavsimTrajectoryController
        config = SimpleNamespace(**geometry, max_speed=max_speed, trajectory_dt=interval,
                                 resample_dt=dt, control_dt=dt)
        self.tracker = NavsimTrajectoryController(config)
        self.dt, self.interval = dt, interval

    @staticmethod
    def _carla(pose):
        return pose * np.array([1., -1., -1.])

    def plan(self, pose, trajectory, timestamp):
        self.tracker.set_plan(trajectory, self._carla(pose), timestamp)
        self.used_knots = 0

    def control(self, pose, speed, timestamp):
        carla_pose = self._carla(pose)
        # HR takes the first forward lookahead point and up to 2.5 s for speed.
        # A qualifying knot proves its suffix cannot affect this tick. Requiring
        # an actual knot (not an interpolant) is conservative. Otherwise keep all.
        xy = self.tracker._plan - carla_pose[:2]
        heading = carla_pose[2]
        forward = xy @ [math.cos(heading), math.sin(heading)]
        reach = np.clip(2. + max(0., speed) * .5, 2., 8.)
        hit = np.flatnonzero((forward > .25) & (np.linalg.norm(xy, axis=-1) > reach + .05))
        elapsed = timestamp - self.tracker._start
        upto = len(xy)
        if len(hit) and 0. <= elapsed < self.interval and self.dt <= .1:
            speed_end = elapsed + round(2.5 / self.dt) * self.dt
            upto = min(upto, max(int(hit[0]) + 1, math.ceil(speed_end / self.interval)))
        self.used_knots = max(self.used_knots, upto)
        control = self.tracker.run(carla_pose, speed, timestamp)
        return np.array([control.throttle, control.steer, control.brake], dtype=np.float32)


class B2DTracker:
    def __init__(self, dt, interval):
        self.turn = PID((1.25, .75, .3), dt)
        self.speed = PID((5., .5, 1.), dt)
        self.interval = interval

    def plan(self, pose, trajectory, timestamp):
        self.start = timestamp
        trajectory = np.asarray(trajectory, dtype=np.float64)
        if (trajectory.ndim != 2 or trajectory.shape[0] < 2 or trajectory.shape[1] != 3
                or not np.isfinite(trajectory).all()):
            raise ValueError("A plan must contain at least two finite x/y/yaw poses")
        c, s = math.cos(pose[2]), math.sin(pose[2])
        xy = trajectory[:, :2] @ np.array([[c, s], [-s, c]])
        self.knots = np.vstack([np.zeros(2), xy]) + pose[:2]

    def position(self, elapsed):
        index = np.clip(elapsed / self.interval, 0., len(self.knots) - 1)
        i = min(int(index), len(self.knots) - 2)
        return self.knots[i] + (index - i) * (self.knots[i + 1] - self.knots[i])

    def control(self, pose, speed, timestamp):
        elapsed = timestamp - self.start
        c, s = math.cos(pose[2]), math.sin(pose[2])
        delta = self.position(elapsed + self.interval) - self.position(elapsed)
        desired = max(0., float(delta @ [c, s])) / self.interval
        aim_distance = 10. if speed > 6.5 else 4.
        aim = self.knots[-1]
        for t in np.arange(elapsed, (len(self.knots) - 1) * self.interval, .05):
            point = self.position(t)
            if np.linalg.norm(point - pose[:2]) >= aim_distance:
                aim = point
                break
        x, y = aim - pose[:2]
        forward, left = c * x + s * y, -s * x + c * y
        turn = math.atan2(left, forward) * 2 / math.pi if forward >= .5 else 0.
        # CARLA steer is right-positive. The planner and pose are left-positive.
        steer = np.clip(-self.turn.step(turn), -1., 1.)
        brake = desired < .15 or speed > 1.1 * max(desired, .1)
        throttle = np.clip(self.speed.step(np.clip(desired - speed, 0., .25)), 0., .75)
        return np.array([0. if brake else throttle, steer, float(brake)], dtype=np.float32)
