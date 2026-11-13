"""Build a drivable, dense ego route from a Bench2Drive XML route.

Bench2Drive ships two very different kinds of road settings:

* the benchmark files (``bench2drive220``, ``0.0.4_val``, ``dev10``) store a
  dense ~2 m polyline for a short (~100 m) route;
* the training/validation files store sparse keypoints (one every few hundred
  metres) for 5-10 km routes, and the actual road must be recovered with the
  map's lane graph.

Both cases end up as a :class:`EpisodeRoute`: a dense list of
``carla.Transform`` + ``carla.Waypoint`` at (approximately)
``route_resolution`` metres, sliced to the episode window so that the configured
scenario is actually reached inside HR's finite (``max_step``) episode.

The generator deliberately avoids tracing the whole 10 km route: only the
keypoints around the selected scenario are traced, then the window is cut.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from typing import List, Tuple

import carla

from envs.carla_gym.envs.bench2drive.config import Bench2DriveConfig
from envs.carla_gym.envs.bench2drive.route_parser import Point3, RouteSpec, ScenarioSpec
from envs.carla_gym.core.task_actor.common.navigation.map_utils import RoadOption, remove_retraced_lane_prefix


def _yaw_deg(origin: carla.Location, target: carla.Location) -> float:
    return math.degrees(math.atan2(target.y - origin.y, target.x - origin.x))


def _dist(a: carla.Location, b: carla.Location) -> float:
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2 + (a.z - b.z) ** 2)


@dataclass
class EpisodeRoute:
    """A dense ego route window with the scenario trigger located inside it."""

    transforms: List[carla.Transform]
    waypoints: List[carla.Waypoint]
    cumulative: List[float]
    trigger_index: int
    #: metres from the spawn pose to the scenario trigger point
    trigger_distance: float
    options: List[RoadOption] = None
    #: number of small keypoint-trace gaps bridged to keep the route continuous
    bridges: int = 0
    #: name of the route file / route id / scenario, kept for logging
    route_file: str = ''
    route_id: int = -1
    scenario_type: str = ''
    scenario_name: str = ''

    @property
    def length(self) -> float:
        return self.cumulative[-1] if self.cumulative else 0.0

    def route_plan(self):
        """``TaskVehicle`` compatible plan: ``[(carla.Waypoint, road_option)]``."""
        return list(zip(self.waypoints, self.options or [RoadOption.LANEFOLLOW] * len(self.waypoints)))

    def transform_at(self, distance: float) -> carla.Transform:
        """Interpolate a pose at ``distance`` metres from the spawn point."""
        if not self.transforms:
            raise ValueError('empty EpisodeRoute')
        distance = max(0.0, min(float(distance), self.length))
        idx = self._index_at(distance)
        if idx >= len(self.transforms) - 1:
            return self.transforms[-1]
        seg_start = self.cumulative[idx]
        seg_len = max(self.cumulative[idx + 1] - seg_start, 1e-6)
        ratio = (distance - seg_start) / seg_len
        start = self.transforms[idx]
        end = self.transforms[idx + 1]
        location = carla.Location(
            x=start.location.x + (end.location.x - start.location.x) * ratio,
            y=start.location.y + (end.location.y - start.location.y) * ratio,
            z=start.location.z + (end.location.z - start.location.z) * ratio,
        )
        return carla.Transform(location, start.rotation)

    def waypoint_at(self, distance: float) -> carla.Waypoint:
        return self.waypoints[self._index_at(distance)]

    def _index_at(self, distance: float) -> int:
        lo, hi = 0, len(self.cumulative) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if self.cumulative[mid] < distance:
                lo = mid + 1
            else:
                hi = mid
        if self.cumulative[lo] > distance and lo > 0:
            lo -= 1
        return lo

    def nearest_index(self, point: Point3) -> int:
        best_idx, best_dist = 0, float('inf')
        for idx, transform in enumerate(self.transforms):
            location = transform.location
            dist = (location.x - point.x) ** 2 + (location.y - point.y) ** 2
            if dist < best_dist:
                best_idx, best_dist = idx, dist
        return best_idx


class RoutePathBuilder:
    """Turn Bench2Drive route XML into :class:`EpisodeRoute` windows (cached)."""

    def __init__(self, carla_map: carla.Map, resolution: float = 2.0, cache_size: int = 8):
        self._map = carla_map
        self._resolution = float(resolution)
        self._cache_size = max(1, int(cache_size))
        self._cache: 'OrderedDict[Tuple, EpisodeRoute]' = OrderedDict()
        self._planner = None

    # ------------------------------------------------------------------ public
    def build(
        self,
        route: RouteSpec,
        scenario: ScenarioSpec,
        cfg: Bench2DriveConfig,
    ) -> EpisodeRoute:
        key = (
            route.source,
            int(route.route_id),
            scenario.name,
            scenario.type,
            (scenario.trigger.x, scenario.trigger.y, scenario.trigger.z) if scenario.trigger else None,
            cfg.spawn_mode,
            cfg.full_route,
            round(float(cfg.approach_distance), 1),
            round(float(cfg.max_route_len), 1),
            float(cfg.dense_threshold),
        )
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        self._bridged_traces = 0

        if scenario.trigger is None:
            raise ValueError(
                'scenario {}/{} has no trigger point; cannot place the ego vehicle'.format(
                    scenario.type, scenario.name
                )
            )

        if self._is_dense(route, cfg):
            dense = self._build_from_points(route.points)
        else:
            dense = self._build_from_keypoints(route, scenario.trigger, cfg)

        episode = self._slice(dense, scenario, cfg)
        episode.bridges = int(getattr(self, '_bridged_traces', 0))
        episode.route_file = route.source
        episode.route_id = route.route_id
        episode.scenario_type = scenario.type
        episode.scenario_name = scenario.name

        self._cache[key] = episode
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return episode

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _is_dense(route: RouteSpec, cfg: Bench2DriveConfig) -> bool:
        return route.median_segment_m <= float(cfg.dense_threshold)

    def _get_planner(self):
        if self._planner is None:
            try:
                # Imported lazily: the module needs carla anyway, but this keeps
                # the four-second import out of the carla-free code paths.
                from envs.carla_gym.core.task_actor.common.navigation.global_route_planner import (
                    GlobalRoutePlanner,
                )

                self._planner = GlobalRoutePlanner(self._map, resolution=self._resolution)
            except Exception as exc:
                raise RuntimeError('Bench2Drive could not initialize the CARLA route planner') from exc
        return self._planner

    def _build_from_points(self, points: List[Point3]):
        transforms: List[carla.Transform] = []
        for idx, point in enumerate(points):
            if idx + 1 < len(points):
                nxt = points[idx + 1]
                yaw = math.degrees(math.atan2(nxt.y - point.y, nxt.x - point.x))
            elif len(transforms) > 0:
                yaw = transforms[-1].rotation.yaw
            else:
                yaw = 0.0
            transforms.append(
                carla.Transform(
                    carla.Location(x=point.x, y=point.y, z=point.z),
                    carla.Rotation(yaw=yaw),
                )
            )
        waypoints = [self._waypoint_for(transform) for transform in transforms]
        for transform, waypoint in zip(transforms, waypoints):
            if waypoint is None or _dist(transform.location, waypoint.transform.location) > 8.0:
                raise ValueError('Bench2Drive dense route is not on a nearby driving lane')
        cumulative = [0.0]
        for idx in range(1, len(transforms)):
            cumulative.append(
                cumulative[-1] + _dist(transforms[idx - 1].location, transforms[idx].location)
            )
        if any(wp is None for wp in waypoints):
            raise ValueError('Bench2Drive dense route contains a point that cannot be projected onto a driving lane')
        return transforms, waypoints, cumulative, [RoadOption.LANEFOLLOW] * len(waypoints)

    def _waypoint_for(self, transform: carla.Transform) -> carla.Waypoint:
        waypoint = self._map.get_waypoint(
            transform.location,
            project_to_road=True,
            lane_type=carla.LaneType.Driving,
        )
        if waypoint is None:  # pragma: no cover - defensive, CARLA always projects
            waypoint = self._map.get_waypoint(transform.location, project_to_road=True)
        return waypoint

    def _build_from_keypoints(
        self,
        route: RouteSpec,
        trigger: Point3,
        cfg: Bench2DriveConfig,
    ):
        points = route.points
        # Locate the keypoint nearest to the scenario trigger.
        trigger_kp = min(
            range(len(points)),
            key=lambda i: (points[i].x - trigger.x) ** 2 + (points[i].y - trigger.y) ** 2,
        )

        # Keep a margin so the spawn point and the scene actors are inside the
        # traced window even when a keypoint is coarse.
        before = float(cfg.approach_distance) + 120.0
        after = max(float(cfg.max_route_len) - float(cfg.approach_distance), 0.0) + 150.0

        start_kp = trigger_kp
        travelled = 0.0
        while start_kp > 0 and travelled < before:
            travelled += points[start_kp].distance_xy(points[start_kp - 1])
            start_kp -= 1
        if cfg.spawn_mode == 'start' or cfg.full_route:
            start_kp = 0

        end_kp = trigger_kp
        travelled = 0.0
        while end_kp < len(points) - 1 and travelled < after:
            travelled += points[end_kp].distance_xy(points[end_kp + 1])
            end_kp += 1

        if cfg.full_route:
            end_kp = len(points) - 1

        transforms: List[carla.Transform] = []
        waypoints: List[carla.Waypoint] = []
        options = []
        planner = self._get_planner()
        self._bridged_traces = 0

        for idx in range(start_kp, end_kp):
            origin = points[idx]
            destination = points[idx + 1]
            origin_loc = carla.Location(x=origin.x, y=origin.y, z=origin.z)
            destination_loc = carla.Location(x=destination.x, y=destination.y, z=destination.z)
            try:
                trace = planner.trace_route(origin_loc, destination_loc)
            except Exception as exc:
                raise RuntimeError('Bench2Drive route {} failed to trace keypoints {}->{}'.format(
                    route.route_id, idx, idx + 1)) from exc
            if not trace:
                raise ValueError('Bench2Drive route {} has no road trace for keypoints {}->{}'.format(
                    route.route_id, idx, idx + 1))

            if trace[0][0] is None:
                raise ValueError('Bench2Drive route planner returned an invalid waypoint')
            if waypoints:
                trace = remove_retraced_lane_prefix([(waypoints[-1], options[-1])], trace)
            if not trace:
                continue
            tolerance = max(10.0, 4.0 * self._resolution)
            if transforms and _dist(transforms[-1].location, trace[0][0].transform.location) > tolerance:
                # trace_route can start at the path point sampled nearest the
                # previous keypoint, which lies up to one junction lane away.
                # Trace the short bridge from the actual previous waypoint to
                # that start point instead of dropping the route.
                start_location = trace[0][0].transform.location
                missing = _dist(transforms[-1].location, start_location)
                try:
                    bridge = planner.trace_route(transforms[-1].location, start_location)
                except Exception:
                    bridge = []
                bridged = bool(bridge) and bridge[0][0] is not None
                if bridged:
                    bridged = _dist(transforms[-1].location, bridge[0][0].transform.location) <= tolerance
                if bridged:
                    length = sum(_dist(a[0].transform.location, b[0].transform.location)
                                 for a, b in zip(bridge, bridge[1:]))
                    if length > max(40.0, 4.0 * missing):
                        bridged = False
                if not bridged:
                    raise ValueError('Bench2Drive route {} is discontinuous at keypoint {}'.format(route.route_id, idx))
                for waypoint, option in bridge:
                    transform = waypoint.transform
                    if _dist(transforms[-1].location, transform.location) < 0.5:
                        continue
                    transforms.append(transform)
                    waypoints.append(waypoint)
                    options.append(option)
                self._bridged_traces += 1
                trace = remove_retraced_lane_prefix([(waypoints[-1], options[-1])], trace)

            for waypoint, option in trace:
                if waypoint is None or not hasattr(option, 'value'):
                    raise ValueError('Bench2Drive route planner returned an invalid waypoint or command')
                transform = waypoint.transform
                if transforms and _dist(transforms[-1].location, transform.location) < 0.5:
                    continue
                transforms.append(transform)
                waypoints.append(waypoint)
                options.append(option)

        if len(transforms) < 2:
            raise ValueError('Bench2Drive route {} has fewer than two distinct road waypoints'.format(route.route_id))

        cumulative = [0.0]
        for idx in range(1, len(transforms)):
            cumulative.append(
                cumulative[-1] + _dist(transforms[idx - 1].location, transforms[idx].location)
            )
        return transforms, waypoints, cumulative, options

    def _linear_segment(self, origin: Point3, destination: Point3, resolution: float):
        length = origin.distance_xy(destination)
        steps = max(2, int(math.ceil(length / max(resolution, 0.5))) + 1)
        transforms: List[carla.Transform] = []
        waypoints: List[carla.Waypoint] = []
        yaw = math.degrees(math.atan2(destination.y - origin.y, destination.x - origin.x))
        for idx in range(steps):
            ratio = idx / float(steps - 1)
            location = carla.Location(
                x=origin.x + (destination.x - origin.x) * ratio,
                y=origin.y + (destination.y - origin.y) * ratio,
                z=origin.z + (destination.z - origin.z) * ratio,
            )
            transform = carla.Transform(location, carla.Rotation(yaw=yaw))
            transforms.append(transform)
            waypoints.append(self._waypoint_for(transform))
        return transforms, waypoints

    def _slice(self, dense, scenario: ScenarioSpec, cfg: Bench2DriveConfig) -> EpisodeRoute:
        transforms, waypoints, cumulative, options = dense
        trigger_idx = 0
        best = float('inf')
        for idx, transform in enumerate(transforms):
            dist = (
                (transform.location.x - scenario.trigger.x) ** 2
                + (transform.location.y - scenario.trigger.y) ** 2
            )
            if dist < best:
                best, trigger_idx = dist, idx
        if best > 30.0 ** 2:
            raise ValueError('Bench2Drive scenario {}/{} trigger is {:.1f}m from the selected route'.format(
                scenario.type, scenario.name, math.sqrt(best)))

        if cfg.spawn_mode == 'start' or cfg.full_route:
            spawn_idx = 0
        else:
            trigger_distance = cumulative[trigger_idx]
            target = max(0.0, trigger_distance - float(cfg.approach_distance))
            spawn_idx = 0
            for idx, value in enumerate(cumulative):
                if value >= target:
                    spawn_idx = idx
                    break

        end_idx = spawn_idx
        for idx in range(spawn_idx, len(cumulative)):
            if cfg.full_route or cumulative[idx] - cumulative[spawn_idx] <= float(cfg.max_route_len):
                end_idx = idx
            else:
                break
        if end_idx < trigger_idx:
            raise ValueError('Bench2Drive scenario trigger lies beyond max_route_len from the spawn point')

        sliced_transforms = transforms[spawn_idx:end_idx + 1]
        sliced_waypoints = waypoints[spawn_idx:end_idx + 1]
        sliced_options = options[spawn_idx:end_idx + 1]
        base = cumulative[spawn_idx]
        sliced_cumulative = [value - base for value in cumulative[spawn_idx:end_idx + 1]]
        if len(sliced_transforms) < 2 or sliced_cumulative[-1] <= 0.01:
            raise ValueError('Bench2Drive route is too short to build an episode')
        if sum(_dist(sliced_waypoints[i-1].transform.location, sliced_waypoints[i].transform.location)
               for i in range(1, len(sliced_waypoints))) <= 0.01:
            raise ValueError('Bench2Drive route projects to fewer than two distinct road points')

        return EpisodeRoute(
            transforms=sliced_transforms,
            waypoints=sliced_waypoints,
            cumulative=sliced_cumulative,
            trigger_index=max(0, min(trigger_idx - spawn_idx, len(sliced_transforms) - 1)),
            trigger_distance=sliced_cumulative[max(0, min(trigger_idx - spawn_idx, len(sliced_cumulative) - 1))],
            options=sliced_options,
        )
