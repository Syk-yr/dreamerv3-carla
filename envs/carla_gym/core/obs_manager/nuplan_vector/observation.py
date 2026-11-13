from collections import deque
from dataclasses import dataclass, field
import math
import numpy as np
from .geometry import Pose, carla_xyz, wrap_angle, road_level_mask


@dataclass(frozen=True)
class ActorState:
    actor_id: int
    xyz: np.ndarray
    yaw: float
    velocity: np.ndarray
    width: float
    length: float
    kind: int  # dynamic: vehicle=0, pedestrian=1, bicycle=2
    yaw_rate: float = 0.0  # Observed current angular velocity, radians/s.


@dataclass
class SceneFrame:
    timestamp: float
    ego_pose: Pose
    ego_velocity: np.ndarray
    ego_acceleration: np.ndarray
    ego_yaw_rate: float
    dynamic: dict
    static: list
    actor_forecasts: dict = field(default_factory=dict)


def actor_kind(actor):
    name = actor.type_id.lower()
    if name.startswith("walker.pedestrian"):
        return "dynamic", 1
    if name.startswith("vehicle."):
        bicycle = any(x in name for x in ("bh.crossbike", "diamondback", "gazelle"))
        # Motorcycles are motor vehicles, not silently mislabeled bicycles.
        return "dynamic", 2 if bicycle else 0
    if name.startswith("static.prop."):
        if "cone" in name:
            return "static", 2
        if any(x in name for x in ("barrier", "fence", "warningconstruction")):
            return "static", 1
        if any(x in name for x in ("warning", "construction", "sign")):
            return "static", 0
        return "static", 3
    return None, None


def read_actor(actor, kind):
    transform, box = actor.get_transform(), actor.bounding_box
    # CARLA bounding_box.location is relative to the actor, not its world pose.
    matrix = np.asarray(transform.get_matrix(), dtype=np.float64)
    center = matrix @ np.array([box.location.x, box.location.y, box.location.z, 1.0])
    xyz = center[:3] * np.array([1.0, -1.0, 1.0])
    yaw = -math.radians(transform.rotation.yaw + box.rotation.yaw)
    return ActorState(actor.id, xyz, yaw, carla_xyz(actor.get_velocity())[:2],
                      2 * box.extent.y, 2 * box.extent.x, kind,
                      -math.radians(actor.get_angular_velocity().z) if actor.type_id.startswith("vehicle.") else 0.0)


def capture_scene(world, ego, timestamp, config, route=None):
    pose = Pose.from_carla(ego.get_transform(), config.rear_axle_offset)
    route_points = route.update(pose, config.map_radius)[0] if route is not None else None
    dynamic, static = {}, []
    for actor in world.get_actors():
        if actor.id == ego.id:
            continue
        category, kind = actor_kind(actor)
        if category is None:
            continue
        try:
            state = read_actor(actor, kind)
        except RuntimeError:  # An actor may disappear between enumeration and read.
            continue
        if np.linalg.norm(state.xyz[:2] - pose.xy) > config.map_radius:
            continue
        if category == "dynamic":
            dynamic[state.actor_id] = state
        else:
            static.append(state)
    states = list(dynamic.values())+static
    if states:
        keep = road_level_mask([s.xyz for s in states], pose, config.max_height_difference, route_points)
        valid_ids = {s.actor_id for s, valid in zip(states, keep) if valid}
        dynamic = {key: state for key, state in dynamic.items() if key in valid_ids}
        static = [state for state in static if state.actor_id in valid_ids]
    velocity = carla_xyz(ego.get_velocity())[:2]
    yaw_rate = -math.radians(ego.get_angular_velocity().z)
    # Rigid-body velocity at the rear axle differs from actor-origin velocity.
    offset = -config.rear_axle_offset * np.array([math.cos(pose.yaw), math.sin(pose.yaw)])
    velocity = velocity + yaw_rate * np.array([-offset[1], offset[0]])
    return SceneFrame(float(timestamp), pose, velocity, carla_xyz(ego.get_acceleration())[:2],
                      yaw_rate, dynamic, static)


class ObservationBuilder:
    def __init__(self, model_config, config):
        self.model_config, self.config = model_config, config
        self.frames = deque()
        self.started = None

    def reset(self):
        self.frames.clear()
        self.started = None

    def append(self, frame):
        if self.frames and frame.timestamp < self.frames[-1].timestamp - 1e-7:
            self.reset()
        if self.frames and abs(frame.timestamp - self.frames[-1].timestamp) < 1e-7:
            self.frames[-1] = frame
            return
        if self.started is None:
            self.started = frame.timestamp
        self.frames.append(frame)
        horizon = (self.model_config.time_len - 1) * self.config.model_dt
        while len(self.frames) > 2 and self.frames[1].timestamp < frame.timestamp - horizon - 0.1:
            self.frames.popleft()

    @property
    def ready(self):
        if not self.frames or self.frames[-1].timestamp - self.started < self.config.warmup_seconds - 1e-6:
            return False
        # Elapsed time alone does not prove that the full history was observed:
        # after a missed environment step interpolation must not invent a frame.
        horizon = (self.model_config.time_len - 1) * self.config.model_dt
        start = self.frames[-1].timestamp - horizon
        times = [frame.timestamp for frame in self.frames]
        first = max(0, int(np.searchsorted(times, start, side="right")) - 1)
        if times[first] > start + 1e-6:
            return False
        return all(b - a <= self.config.model_dt + 1e-6
                   for a, b in zip(times[first:], times[first + 1:]))

    def _history_states(self, actor_id, targets):
        available = [(f.timestamp, f.dynamic[actor_id]) for f in self.frames if actor_id in f.dynamic]
        ts = np.array([x[0] for x in available])
        states = [x[1] for x in available]
        # No future relative to the current observation is queried. Interpolate
        # recorded history at 10 Hz; missing/pre-spawn history is backfilled.
        out = []
        for t in targets:
            right = int(np.searchsorted(ts, t, side="left"))
            if right == 0 or right == len(ts):
                out.append(states[0 if right == 0 else -1])
                continue
            a, b = states[right - 1], states[right]
            alpha = (t - ts[right - 1]) / (ts[right] - ts[right - 1])
            # Match nuPlan reverse-fill for gaps where the track was absent.
            if ts[right] - ts[right - 1] > 2.1 * self.config.control_dt:
                out.append(b)
                continue
            out.append(ActorState(actor_id, a.xyz * (1-alpha) + b.xyz * alpha,
                                  float(a.yaw + alpha * wrap_angle(b.yaw-a.yaw)),
                                  a.velocity * (1-alpha) + b.velocity * alpha,
                                  b.width, b.length, b.kind, a.yaw_rate*(1-alpha)+b.yaw_rate*alpha))
        return out

    def build(self, map_features):
        if not self.frames:
            raise RuntimeError("Capture a frame before building observations")
        cfg, frame = self.model_config, self.frames[-1]
        pose = frame.ego_pose
        agents = np.zeros((cfg.agent_num, cfg.time_len, 11), np.float32)
        current = sorted(frame.dynamic.values(), key=lambda a: (np.linalg.norm(a.xyz[:2]-pose.xy), a.actor_id))
        if len(current) > cfg.agent_num:
            vulnerable = [a for a in current if a.kind in (1, 2)]
            selected = vulnerable[:10] + [a for a in current if a.kind == 0]
            selected += vulnerable[10:10 + max(0, cfg.agent_num-len(selected))]
            current = sorted(selected, key=lambda a: (np.linalg.norm(a.xyz[:2]-pose.xy), a.actor_id))
        targets = frame.timestamp + (np.arange(cfg.time_len) - cfg.time_len + 1) * self.config.model_dt
        for i, actor in enumerate(current[:cfg.agent_num]):
            for j, state in enumerate(self._history_states(actor.actor_id, targets)):
                yaw = state.yaw - pose.yaw
                agents[i, j, :8] = np.r_[pose.points_to_local(state.xyz[:2]), np.cos(yaw), np.sin(yaw),
                                         pose.vectors_to_local(state.velocity), state.width, state.length]
                agents[i, j, 8 + actor.kind] = 1
        objects = np.zeros((cfg.static_objects_num, 10), np.float32)
        for i, state in enumerate(sorted(frame.static, key=lambda a: np.linalg.norm(a.xyz[:2]-pose.xy))[:cfg.static_objects_num]):
            yaw = state.yaw - pose.yaw
            objects[i, :6] = np.r_[pose.points_to_local(state.xyz[:2]), np.cos(yaw), np.sin(yaw), state.width, state.length]
            objects[i, 6 + state.kind] = 1
        velocity = pose.vectors_to_local(frame.ego_velocity)
        # Convert actor-origin acceleration to rear axle using rigid-body
        # acceleration. Estimate angular acceleration from simulation snapshots.
        offset = -self.config.rear_axle_offset * np.array([math.cos(pose.yaw), math.sin(pose.yaw)])
        angular_acceleration = 0.0
        if len(self.frames) > 1:
            previous = self.frames[-2]
            dt = frame.timestamp - previous.timestamp
            if dt > 1e-7:
                angular_acceleration = (frame.ego_yaw_rate - previous.ego_yaw_rate) / dt
        rear_acceleration = (frame.ego_acceleration - frame.ego_yaw_rate ** 2 * offset
                             + angular_acceleration * np.array([-offset[1], offset[0]]))
        acceleration = pose.vectors_to_local(rear_acceleration)
        yaw_rate = 0.0
        if len(self.frames) > 1 and abs(velocity[0]) >= 0.2:
            target = frame.timestamp - self.config.model_dt
            frames = list(self.frames)
            index = int(np.searchsorted([f.timestamp for f in frames], target))
            if index == 0:
                previous_yaw, previous_time = frames[0].ego_pose.yaw, frames[0].timestamp
            elif index == len(frames):
                previous_yaw, previous_time = frames[-2].ego_pose.yaw, frames[-2].timestamp
            else:
                a, b = frames[index - 1], frames[index]
                alpha = (target - a.timestamp) / (b.timestamp - a.timestamp)
                previous_yaw = a.ego_pose.yaw + alpha * wrap_angle(b.ego_pose.yaw - a.ego_pose.yaw)
                previous_time = target
            dt = frame.timestamp - previous_time
            if dt > 0:
                yaw_rate = wrap_angle(pose.yaw - previous_yaw) / dt
        steering = np.clip(np.arctan(yaw_rate * 3.089 / abs(velocity[0])),
                           -2 * np.pi / 3, 2 * np.pi / 3) if abs(velocity[0]) >= 0.2 else 0.0
        ego = np.array([0, 0, 1, 0, *velocity, *acceleration, steering,
                        np.clip(yaw_rate, -0.95, 0.95)], np.float32)
        return {"ego_current_state": ego, "neighbor_agents_past": agents,
                "static_objects": objects, **map_features}
