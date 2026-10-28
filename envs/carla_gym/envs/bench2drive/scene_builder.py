"""Approximate Bench2Drive scene actors from the route XML parameters.

Bench2Drive's real actors are created by the py_trees scenario classes in
``scenario_runner``; the XML only carries the scenario type, trigger point and a
handful of parameters (distance, direction, speed, ...).  The functions here
translate those parameters into concrete spawn poses and short routes on top of
the dense ego route, grouped by the interaction families in
:mod:`envs.bench2drive.catalog`.

This is deliberately an approximation, not a re-implementation of the scenario
behaviour trees. Generation failures are reported explicitly so an episode
cannot silently become a different, actor-free scene.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import carla

from envs.carla_gym.envs.bench2drive.catalog import scenario_family
from envs.carla_gym.envs.bench2drive.config import Bench2DriveConfig
from envs.carla_gym.envs.bench2drive.route_builder import EpisodeRoute
from envs.carla_gym.envs.bench2drive.route_parser import ScenarioSpec

KIND_VEHICLE_STATIC = 'vehicle_static'
KIND_VEHICLE_ROUTE = 'vehicle_route'
KIND_WALKER = 'walker'

BEHAVIOR_STATIC = 'static'
BEHAVIOR_FOLLOW = 'follow'
BEHAVIOR_BRAKE_ON_APPROACH = 'brake_on_approach'
BEHAVIOR_CROSS = 'cross'

VEHICLE_MODEL = 'vehicle.*'
WALKER_MODEL = 'walker.pedestrian.*'


@dataclass
class ActorSpec:
    """One scene actor, fully described before CARLA spawns it."""

    actor_id: str
    kind: str
    model: str
    spawn: carla.Transform
    behavior: str = BEHAVIOR_STATIC
    route: List[carla.Transform] = field(default_factory=list)
    target_speed: float = 0.0
    activation_distance: float = 0.0
    crossing_direction: Tuple[float, float, float] = (1.0, 0.0, 0.0)
    crossing_distance: float = 0.0
    role_name: str = ''

    def is_valid(self) -> bool:
        if self.kind == KIND_VEHICLE_ROUTE:
            return len(self.route) >= 2
        return True


class SceneBuilder:
    """Build :class:`ActorSpec` lists for a route window and scenario."""

    def __init__(self, carla_map: carla.Map):
        self._map = carla_map

    # ------------------------------------------------------------------ public
    def build(
        self,
        episode: EpisodeRoute,
        scenario: ScenarioSpec,
        cfg: Bench2DriveConfig,
    ) -> List[ActorSpec]:
        if cfg.scenario_actors == 'off':
            return []
        family = scenario_family(scenario.type)
        if family == 'none':
            return []
        # ``static`` keeps only obstacles / lead vehicles; merging, crossing,
        # flow and oncoming actors are dynamic by definition.
        if cfg.scenario_actors == 'static' and family in (
            'cut_in', 'crossing', 'flow', 'oncoming'
        ):
            return []

        builder = {
            'route_obstacle': self._route_obstacles,
            'slow_lead': self._slow_lead,
            'cut_in': self._cut_in,
            'crossing': self._crossing,
            'flow': self._flow,
            'oncoming': self._oncoming,
        }.get(family)
        if builder is None:
            return []

        try:
            specs = builder(episode, scenario, cfg)
        except Exception as exc:
            raise RuntimeError('Bench2Drive scene generation failed for {}/{}'.format(
                scenario.type, scenario.name)) from exc

        specs = [spec for spec in specs if spec.is_valid()]
        if not specs:
            raise ValueError('Bench2Drive scene {}/{} produced no usable actors'.format(
                scenario.type, scenario.name))
        if cfg.max_scene_actors > 0:
            specs = specs[: cfg.max_scene_actors]
        return specs

    # ------------------------------------------------------------- families
    def _route_obstacles(
        self, episode: EpisodeRoute, scenario: ScenarioSpec, cfg: Bench2DriveConfig
    ) -> List[ActorSpec]:
        lane = self._lane_width(episode, episode.trigger_index)
        direction = scenario.str_param('direction', 'right').lower()
        offset = -lane if direction == 'left' else 0.0
        distance = self._scene_distance(
            episode, scenario.float_param('distance', 120.0), cfg
        )

        specs: List[ActorSpec] = []
        if scenario.type in ('HazardAtSideLane', 'HazardAtSideLaneTwoWays'):
            offsets = (lane * 1.35, -lane * 1.35)
            for idx, lateral in enumerate(offsets):
                transform = self._pose(episode, distance + idx * 4.0, lateral)
                if transform is not None:
                    specs.append(self._static_vehicle(scenario, idx, transform))
        elif scenario.type == 'VehicleOpensDoorTwoWays':
            transform = self._pose(episode, distance, lane * 1.2)
            if transform is not None:
                specs.append(self._static_vehicle(scenario, 0, transform))
        elif scenario.type == 'BlockedIntersection':
            for idx, delta in enumerate((-8.0, 0.0, 8.0)):
                transform = self._pose(episode, max(8.0, distance + delta), offset)
                if transform is not None:
                    specs.append(self._static_vehicle(scenario, idx, transform))
        else:
            transform = self._pose(episode, distance, offset)
            if transform is not None:
                specs.append(self._static_vehicle(scenario, 0, transform))
            if scenario.type.endswith('TwoWays'):
                opposite = self._pose(episode, distance + 6.0, -lane)
                if opposite is not None:
                    specs.append(self._static_vehicle(scenario, 1, opposite))
        return specs

    def _slow_lead(
        self, episode: EpisodeRoute, scenario: ScenarioSpec, cfg: Bench2DriveConfig
    ) -> List[ActorSpec]:
        distance = self._scene_distance(
            episode, scenario.float_param('distance', 45.0), cfg
        )
        # HardBreakRoute must force a brake without parking in the lane forever:
        # a very slow (not stopped) lead keeps the episode recoverable.
        if scenario.type == 'HardBreakRoute':
            speed = 0.5
        else:
            speed = scenario.float_param('speed', 3.0)
        start = max(12.0, distance)
        route = self._route_transforms(
            episode, start, min(start + 150.0, episode.length)
        )
        transform = self._pose(episode, start, 0.0)
        if transform is None or len(route) < 2:
            return []
        return [
            ActorSpec(
                actor_id='b2d_{}_lead'.format(scenario.type),
                kind=KIND_VEHICLE_ROUTE,
                model=VEHICLE_MODEL,
                spawn=transform,
                behavior=BEHAVIOR_FOLLOW,
                route=route,
                target_speed=max(0.0, speed),
                activation_distance=0.0,
                role_name='b2d_lead',
            )
        ]

    def _cut_in(
        self, episode: EpisodeRoute, scenario: ScenarioSpec, cfg: Bench2DriveConfig
    ) -> List[ActorSpec]:
        lane = self._lane_width(episode, episode.trigger_index)
        # Spawn slightly behind the trigger in the adjacent lane, then merge
        # into the ego lane shortly after the trigger.
        merge_at = min(
            episode.length - 10.0,
            max(episode.trigger_distance + 15.0, 30.0),
        )
        start = max(6.0, merge_at - 45.0)
        lateral = -lane if scenario.type == 'ParkingCutIn' else lane
        if scenario.type == 'ParkingExit':
            lateral = lane * 1.6
        route = self._merge_route(episode, start, merge_at, lateral, cfg)
        transform = self._pose(episode, start, lateral)
        if transform is None or len(route) < 2:
            return []
        return [
            ActorSpec(
                actor_id='b2d_{}_cutin'.format(scenario.type),
                kind=KIND_VEHICLE_ROUTE,
                model=VEHICLE_MODEL,
                spawn=transform,
                behavior=BEHAVIOR_FOLLOW,
                route=route,
                target_speed=max(3.0, scenario.float_param('speed', 5.0)),
                activation_distance=float(cfg.actor_activation_distance),
                role_name='b2d_cutin',
            )
        ]

    def _crossing(
        self, episode: EpisodeRoute, scenario: ScenarioSpec, cfg: Bench2DriveConfig
    ) -> List[ActorSpec]:
        lane = self._lane_width(episode, episode.trigger_index)
        distance = self._scene_distance(
            episode, scenario.float_param('distance', 8.0), cfg
        )
        direction = scenario.str_param('direction', 'right').lower()
        side = 1.0 if direction == 'right' else -1.0
        lateral = side * lane * 1.8
        transform = self._pose(episode, distance, lateral)
        if transform is None:
            return []

        yaw = math.radians(transform.rotation.yaw)
        right = (-math.sin(yaw), math.cos(yaw), 0.0)
        crossing_dir = tuple(-side * component for component in right)
        width = float(getattr(episode.waypoint_at(distance), 'lane_width', lane) or lane)

        specs = [
            ActorSpec(
                actor_id='b2d_{}_ped'.format(scenario.type),
                kind=KIND_WALKER,
                model=WALKER_MODEL,
                spawn=transform,
                behavior=BEHAVIOR_CROSS,
                activation_distance=float(cfg.actor_activation_distance),
                crossing_direction=crossing_dir,
                crossing_distance=width * 3.0 + 4.0,
                target_speed=1.6,
                role_name='b2d_pedestrian',
            )
        ]
        # DynamicObjectCrossing uses a parked blocker that hides the pedestrian.
        if scenario.type == 'DynamicObjectCrossing':
            blocker = self._pose(episode, distance + 6.0, -lane * 1.2)
            if blocker is not None:
                specs.append(self._static_vehicle(scenario, 1, blocker))
        return specs

    def _flow(
        self, episode: EpisodeRoute, scenario: ScenarioSpec, cfg: Bench2DriveConfig
    ) -> List[ActorSpec]:
        if scenario.type in ('MergerIntoSlowTraffic', 'MergerIntoSlowTrafficV2'):
            return self._slow_lead(episode, scenario, cfg)

        lane = self._lane_width(episode, episode.trigger_index)
        speed = max(4.0, scenario.float_param('flow_speed', 8.0))
        approach = max(25.0, episode.trigger_distance + 25.0)
        approach = min(approach, episode.length - 5.0)
        end = max(10.0, episode.trigger_distance - 25.0)
        route = self._route_transforms(
            episode, end, approach, lateral=-lane, reverse=True
        )
        transform = self._pose(episode, approach, -lane)
        if transform is None or len(route) < 2:
            return []
        return [
            ActorSpec(
                actor_id='b2d_{}_flow0'.format(scenario.type),
                kind=KIND_VEHICLE_ROUTE,
                model=VEHICLE_MODEL,
                spawn=transform,
                behavior=BEHAVIOR_FOLLOW,
                route=route,
                target_speed=speed,
                activation_distance=0.0,
                role_name='b2d_flow',
            )
        ]

    def _oncoming(
        self, episode: EpisodeRoute, scenario: ScenarioSpec, cfg: Bench2DriveConfig
    ) -> List[ActorSpec]:
        lane = self._lane_width(episode, episode.trigger_index)
        start = min(episode.length - 5.0, episode.trigger_distance + 45.0)
        end = max(5.0, episode.trigger_distance - 30.0)
        route = self._route_transforms(episode, end, start, lateral=-lane, reverse=True)
        transform = self._pose(episode, start, -lane)
        if transform is None or len(route) < 2:
            return []
        return [
            ActorSpec(
                actor_id='b2d_{}_oncoming'.format(scenario.type),
                kind=KIND_VEHICLE_ROUTE,
                model=VEHICLE_MODEL,
                spawn=transform,
                behavior=BEHAVIOR_FOLLOW,
                route=route,
                target_speed=max(5.0, scenario.float_param('flow_speed', 7.0)),
                activation_distance=0.0,
                role_name='b2d_oncoming',
            )
        ]

    # -------------------------------------------------------------- helpers
    def _static_vehicle(
        self, scenario: ScenarioSpec, index: int, transform: carla.Transform
    ) -> ActorSpec:
        return ActorSpec(
            actor_id='b2d_{}_static{}'.format(scenario.type, index),
            kind=KIND_VEHICLE_STATIC,
            model=VEHICLE_MODEL,
            spawn=transform,
            behavior=BEHAVIOR_STATIC,
            role_name='b2d_obstacle',
        )

    def _scene_distance(
        self, episode: EpisodeRoute, offset: float, cfg: Bench2DriveConfig
    ) -> float:
        """Place a scene ``offset`` metres after the trigger, compressed to fit."""
        target = episode.trigger_distance + float(offset)
        lower = max(10.0, episode.trigger_distance - 30.0)
        upper = episode.trigger_distance + float(cfg.scene_distance_cap)
        upper = min(upper, max(10.0, episode.length - 8.0))
        return float(max(lower, min(target, upper)))

    def _lane_width(self, episode: EpisodeRoute, index: int) -> float:
        index = max(0, min(int(index), len(episode.waypoints) - 1))
        try:
            return float(episode.waypoints[index].lane_width) or 3.5
        except (AttributeError, IndexError, TypeError, ValueError):
            return 3.5

    def _pose(
        self, episode: EpisodeRoute, distance: float, lateral: float
    ) -> Optional[carla.Transform]:
        """Pose on the ego route, optionally shifted to an adjacent lane."""
        if not episode.transforms:
            return None
        base = episode.transform_at(max(0.0, min(distance, episode.length)))
        if abs(lateral) < 1e-3:
            transform = carla.Transform(
                carla.Location(x=base.location.x, y=base.location.y, z=base.location.z),
                base.rotation,
            )
            self._lift_to_road(transform)
            return transform

        yaw = math.radians(base.rotation.yaw)
        right = (-math.sin(yaw), math.cos(yaw))
        location = carla.Location(
            x=base.location.x + right[0] * lateral,
            y=base.location.y + right[1] * lateral,
            z=base.location.z,
        )
        waypoint = self._map.get_waypoint(
            location, project_to_road=True, lane_type=carla.LaneType.Driving
        )
        if waypoint is None:
            return None
        transform = waypoint.transform
        transform.location.z += 0.3
        return transform

    def _lift_to_road(self, transform: carla.Transform) -> None:
        """Snap a pose to the lane centre and lift it to a spawnable height."""
        waypoint = self._map.get_waypoint(
            transform.location, project_to_road=True, lane_type=carla.LaneType.Driving
        )
        if waypoint is None:
            return
        transform.location.z = waypoint.transform.location.z + 0.3
        transform.rotation.yaw = waypoint.transform.rotation.yaw

    def _route_transforms(
        self,
        episode: EpisodeRoute,
        start: float,
        end: float,
        lateral: float = 0.0,
        reverse: bool = False,
        step: float = 4.0,
    ) -> List[carla.Transform]:
        """Sample the ego route between two distances, optionally shifted/reversed."""
        start, end = float(start), float(end)
        if end < start:
            start, end = end, start
        distances = []
        cursor = start
        while cursor < end:
            distances.append(cursor)
            cursor += max(1.0, float(step))
        distances.append(end)

        transforms: List[carla.Transform] = []
        for distance in distances:
            pose = self._pose(episode, distance, lateral)
            if pose is not None:
                transforms.append(pose)
        if reverse:
            transforms.reverse()
            for idx in range(len(transforms) - 1):
                origin = transforms[idx].location
                target = transforms[idx + 1].location
                if origin.distance(target) > 0.5:
                    transforms[idx].rotation.yaw = math.degrees(
                        math.atan2(target.y - origin.y, target.x - origin.x)
                    )
        return transforms

    def _merge_route(
        self,
        episode: EpisodeRoute,
        start: float,
        merge_at: float,
        lateral: float,
        cfg: Bench2DriveConfig,
        step: float = 4.0,
    ) -> List[carla.Transform]:
        """Adjacent-lane approach followed by a smooth merge into the ego lane."""
        transforms: List[carla.Transform] = []
        cursor = start
        blend = 20.0
        while cursor < min(episode.length, merge_at + 120.0):
            if cursor <= merge_at:
                offset = lateral
            else:
                ratio = min(1.0, (cursor - merge_at) / blend)
                offset = lateral * (1.0 - ratio)
            pose = self._pose(episode, cursor, offset)
            if pose is not None:
                transforms.append(pose)
            cursor += max(1.0, float(step))
        if len(transforms) >= 2:
            for idx in range(len(transforms) - 1):
                origin = transforms[idx].location
                target = transforms[idx + 1].location
                if origin.distance(target) > 0.5:
                    transforms[idx].rotation.yaw = math.degrees(
                        math.atan2(target.y - origin.y, target.x - origin.x)
                    )
        return transforms
