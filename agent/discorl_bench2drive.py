"""Local MAP evaluation of the HR trajectory policy with the Bench2Drive runner."""
import math
from pathlib import Path
from types import SimpleNamespace

import carla
import numpy as np
import torch
from leaderboard.autoagents.autonomous_agent import AutonomousAgent, Track
from srunner.scenariomanager.timer import GameTime

from discorl.checkpoint import write_json
from discorl.control import HRTracker
from discorl.execution import Continuity
from discorl.study import shadow
from discorl.traffic import Traffic
from envs.carla_gym.core.task_actor.common.task_vehicle import TaskVehicle
from envs.gym_carla_rlbirdview import RlBirdviewWrapper


def get_entry_point():
    return "DiscoBenchAgent"


class RouteCursor:
    """Same route truncation as HR. Leaderboard provides the dense reference line."""

    _compute_route_length = staticmethod(TaskVehicle._compute_route_length)

    def __init__(self, vehicle, route):
        self.vehicle = vehicle
        self._route_completed = self._route_offset = 0
        ordered = route[::2] + (route[-1:] if len(route) % 2 == 0 else [])
        if len(ordered) < 2:
            raise ValueError("Missing official route")
        road_map = vehicle.get_world().get_map()
        self._global_route = []
        for transform, command in ordered:
            lane = road_map.get_waypoint(transform.location)
            point = SimpleNamespace(transform=transform, is_junction=bool(lane and lane.is_junction))
            self._global_route.append((point, command))

    def observe(self):
        TaskVehicle._truncate_global_route_till_local_target(self)
        points, junctions = [], []
        for wp, command in self._global_route[:80]:
            p = wp.transform.location
            points.append((p.x, -p.y, int(command.value)))
            junctions.append(wp.is_junction)
        return np.asarray(points, dtype=np.float64), np.asarray(junctions, dtype=bool)


class LiveTraffic(Traffic):
    """ScenarioRunner can spawn and remove vehicles during a drive. Diagnostics only."""

    def __init__(self, world, ego):
        super().__init__(world, ego)
        self.seen = set()
        self.participants = set()

    def tick(self):
        ids = {a.id for a in self.world.get_snapshot()}
        new = ids - self.seen
        if new:
            for obj in self.world.get_actors(list(new)):
                if obj.id != self.ego and obj.type_id.startswith(("vehicle.", "walker.pedestrian.")):
                    self.participants.add(obj.id)
        self.seen = ids
        self.participants.intersection_update(ids)
        self.ids = list(self.participants)
        super().tick()


def geometry(vehicle):
    ego = SimpleNamespace(vehicle=vehicle)
    handler = SimpleNamespace(ego_vehicles={"hero": ego})
    env = SimpleNamespace(unwrapped=SimpleNamespace(ev_handler=handler))
    return RlBirdviewWrapper.vehicle_control_parameters(SimpleNamespace(env=env, _ev_id="hero"))


class DiscoBenchAgent(AutonomousAgent):
    # One runtime per evaluator process. There is no transfer of recurrent state.
    runtime = None

    def set_global_plan(self, gps, world_plan):
        self.plan = list(world_plan)

    def setup(self, path_to_conf_file):
        folder, save_name = path_to_conf_file.rsplit("+", 1)
        self.track = Track.MAP
        self.metric_file = Path(folder) / "metrics" / save_name / "metric_info.json"
        self.metrics = {}
        self.policy = self.runtime.policy
        if hasattr(self.policy.planner, "reset_episode"):
            self.policy.planner.reset_episode()
        self.label = self.runtime.label
        self.params = self.runtime.arms[self.label]
        self.config = self.runtime.cfg
        self.route = RouteCursor(self.hero_actor, self.plan)
        self.world = self.hero_actor.get_world()
        if not math.isclose(self.world.get_settings().fixed_delta_seconds, .05, abs_tol=1e-6):
            raise RuntimeError("Expected a 20 Hz Bench2Drive world")
        self.tracker = HRTracker(.1, self.policy.planner.interval, geometry(self.hero_actor), 8.)
        self.every = round(self.policy.planner.interval / .1)
        if self.every < 1 or not math.isclose(self.every * .1, self.policy.planner.interval):
            raise ValueError("Invalid plan period")
        self.history = Continuity()
        self.calls = self.gaps = 0
        self.distance = self.interval_distance = 0.
        self.last_pose = self.last_frame = None
        self.trace, self.caches = [], []
        self.runtime.current = self

    def sensors(self):
        result = []
        for name, camera in self.config.agent[self.config.planner].obs_configs.items():
            if camera.module != "camera.rgb":
                raise ValueError("This benchmark adapter supports the HR RGB rig")
            x, y, z = camera.location
            roll, pitch, yaw = camera.rotation
            result.append(dict(type="sensor.camera.rgb", id=name, width=camera.width,
                               height=camera.height, fov=camera.fov, roll=roll,
                               pitch=pitch, yaw=yaw, x=x, y=y, z=z))
        return result

    def __call__(self):
        # Same synchronous sensor interface as the upstream base class, without
        # printing a separate log line for every 50 ms of simulation.
        data = self.sensor_interface.get_data(GameTime.get_frame())
        return self.run_step(data, GameTime.get_time())

    @torch.no_grad()
    def run_step(self, input_data, timestamp):
        frame = int(GameTime.get_frame())
        if self.last_frame is not None:
            self.gaps += int(frame != self.last_frame + 1)
        self.last_frame = frame
        self.calls += 1
        if self.calls % 2 == 0:
            return self.control
        tick = self.calls // 2
        if tick == 0:
            self.monitor = LiveTraffic(self.world, self.hero_actor)
        self.monitor.tick()
        self.metrics[tick] = self.get_metric_info()
        tf = self.hero_actor.get_transform()
        v = self.hero_actor.get_velocity()
        pose = np.array([tf.location.x, -tf.location.y, -math.radians(tf.rotation.yaw)])
        if self.last_pose is not None:
            length = float(np.linalg.norm(pose[:2] - self.last_pose[:2]))
            self.distance += length
            self.interval_distance += length
        self.last_pose = pose
        route, junctions = self.route.observe()
        if tick % self.every == 0:
            if self.trace:
                previous = self.trace[-1]
                previous['next_pose'] = pose.tolist()
                self.history.observe(previous['selected'], self.policy.planner.modes,
                                     self.interval_distance, timestamp - previous['timestamp'])
            self.interval_distance = 0.
            sensors = {}
            for name in self.config.agent[self.config.planner].obs_configs:
                fid, image = input_data[name]
                if fid != frame:
                    raise RuntimeError("RGB and CARLA physics frame differ")
                sensors[name] = dict(frame=fid, data=np.ascontiguousarray(image[:, :, 2::-1]))
            acc = self.hero_actor.get_acceleration()
            cache = self.policy.planner.encode(dict(sensors=sensors, pose=pose, time=timestamp,
                frame=frame, velocity=[v.x, -v.y], acceleration=[acc.x, -acc.y],
                route=route, junctions=junctions,
                prev_controls=self.trace[-1]["controls"] if self.trace else None))
            if self.policy.joint:
                cache["continuity"] = self.history.features(self.policy.std)
            action, sample, logits, plans = self.policy.act(self.params, cache, greedy=True)
            selected, prior = int(action.item()), int(plans.prior.argmax().item())
            if self.label in ("base", "repeat") and (selected != prior or prior >= self.policy.planner.modes):
                raise RuntimeError("Base action is not the original planner argmax")
            trajectory = sample[0].cpu().numpy()
            self.tracker.plan(pose, trajectory, timestamp)
            self.trace.append(dict(frame=frame, tick=tick, timestamp=timestamp, pose=pose.tolist(),
                selected=selected, prior_best=prior, top1_prob=logits.softmax(-1).amax().item(),
                plan=trajectory.tolist(), controls=[], multi_ticks=self.monitor.simultaneous))
            if self.label == "base" and getattr(self.runtime, "collect_shadow", True):
                self.caches.append((cache, action, sample, logits, plans.means))
        throttle, steer, brake = self.tracker.control(pose, math.hypot(v.x, v.y), timestamp).tolist()
        if not all(math.isfinite(x) and abs(x) <= 1.00001 for x in (throttle, steer, brake)):
            raise ValueError("Invalid control")
        self.trace[-1]["controls"].append([throttle, steer, brake])
        self.control = carla.VehicleControl(throttle=throttle, steer=steer, brake=brake)
        return self.control

    @torch.no_grad()
    def finish(self):
        if not self.trace:
            raise RuntimeError("No sensor frame completed")
        self.trace[-1]["next_pose"] = self.last_pose.tolist()
        extra = None
        if self.caches:
            cache = {k: torch.cat([row[0][k] for row in self.caches]) for k in self.caches[0][0]}
            ep = SimpleNamespace(cache=cache, **{
                k: torch.cat([row[j] for row in self.caches])
                for j, k in enumerate(("actions", "sampled", "behavior", "means"), 1)})
            extra = shadow(self.policy, ep, self.runtime.arms, self.runtime.comparisons)
            self.caches.clear()
        return dict(native_modes=self.policy.planner.modes, modes=self.policy.modes,
                    steps=len(self.metrics), decisions=len(self.trace), ticks_20hz=self.calls,
                    gaps=self.gaps, distance_m=self.distance, spawn_sha256=self.monitor.initial,
                    shadow=extra, **self.monitor.stats())

    def destroy(self):
        if getattr(self, "metrics", None):
            self.metric_file.parent.mkdir(exist_ok=True, parents=True)
            write_json(self.metric_file, self.metrics)
