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
KIND_PROP = 'prop'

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
    door: Optional[carla.VehicleDoor] = None
    despawn_after_s: float = 0.0
    flow_interval_s: float = 0.0
    flow_max_active: int = 1
    destroy_at_end: bool = False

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
        self.parking_spawn = None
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
        side = -1. if direction == 'left' else 1.
        distance = self._scene_distance(episode, scenario.float_param('distance', 120.), cfg)
        specs: List[ActorSpec] = []

        def prop(model, along, offset=0., yaw=0.):
            pose = self._offset_pose(episode, along, offset, yaw, .08)
            specs.append(ActorSpec(f'b2d_{model}_{len(specs)}', KIND_PROP,
                                   'static.prop.' + model, pose))

        if scenario.type.startswith('ConstructionObstacle'):
            prop('trafficwarning', distance - 4., 0., 180.)
            prop('constructioncone', distance, -.35 * lane)
            prop('constructioncone', distance + 4., .35 * lane)
        elif scenario.type.startswith('HazardAtSideLane'):
            raw_spd = scenario.float_param('bicycle_speed', 10.0)
            bike_speed = min(4.5, max(2.0, raw_spd / 3.6 if raw_spd > 6.0 else raw_spd))
            drive_dist = max(20.0, min(60.0, scenario.float_param('bicycle_drive_distance', 50.0)))
            bike_models = ('vehicle.bh.crossbike', 'vehicle.diamondback.century')
            for idx, (along_off, model) in enumerate(zip((0.0, 5.0), bike_models)):
                start_d = min(max(8.0, distance + along_off), max(8.0, episode.length - 10.0))
                end_d = min(episode.length - 2.0, start_d + drive_dist)
                route = self._route_transforms(episode, start_d, end_d, lateral=0.0)
                if len(route) >= 2:
                    spawn = self._offset_pose(episode, start_d, 0.35 * lane, lift=0.3)
                    specs.append(ActorSpec(
                        actor_id=f'b2d_{scenario.type}_bike{idx}',
                        kind=KIND_VEHICLE_ROUTE,
                        model=model,
                        spawn=spawn,
                        behavior=BEHAVIOR_FOLLOW,
                        route=route,
                        target_speed=bike_speed,
                        activation_distance=min(float(cfg.actor_activation_distance), 24.0),
                        role_name='b2d_bicycle',
                    ))
                else:
                    transform = self._offset_pose(episode, start_d, 0.35 * lane, lift=0.3)
                    bike = self._static_vehicle(scenario, idx, transform)
                    bike.model = model
                    specs.append(bike)
        elif scenario.type == 'VehicleOpensDoorTwoWays':
            # Do not project the parked car back onto the driving lane.
            transform = self._offset_pose(episode, distance, side * (lane/2 + .85))
            car = self._static_vehicle(scenario, 0, transform)
            car.door = carla.VehicleDoor.FL if side > 0 else carla.VehicleDoor.FR
            car.activation_distance = min(float(cfg.actor_activation_distance), 12.)
            specs.append(car)
        elif scenario.type == 'BlockedIntersection':
            for idx, delta in enumerate((-8., 0., 8.)):
                transform = self._pose(episode, max(8., distance + delta), 0.)
                if transform is not None:
                    car = self._static_vehicle(scenario, idx, transform)
                    car.activation_distance = min(float(cfg.actor_activation_distance), 20.0)
                    car.despawn_after_s = 10.0
                    specs.append(car)
        else:
            # Leave space for a bypass on the free side of a parked vehicle.
            pose = self._offset_pose(episode, distance, side * .5)
            specs.append(self._static_vehicle(scenario, 0, pose))
            if scenario.type.startswith(('Accident', 'ParkedObstacle')):
                prop('warningaccident', max(6., distance - 7.), side * .45, 90.)

        if scenario.type.endswith('TwoWays') and cfg.scenario_actors == 'all':
            # Only actual opposing lanes qualify. A second stationary car
            # across the centre line would permanently block both lanes.
            wp = episode.waypoint_at(min(episode.length, distance + 28.)).get_left_lane()
            ref = episode.waypoint_at(distance)
            if (wp and wp.lane_type == carla.LaneType.Driving and
                    wp.transform.get_forward_vector().dot_2d(ref.transform.get_forward_vector()) < -.65):
                # Step slightly further upstream when possible so oncoming flow has clean approach room.
                for _ in range(4):
                    prev = wp.previous(4.)
                    if not prev or prev[0].lane_type != carla.LaneType.Driving:
                        break
                    wp = prev[0]
                route = [wp.transform]
                for _ in range(24):
                    nxt = wp.next(4.)
                    if not nxt:
                        break
                    wp = nxt[0]
                    route.append(wp.transform)
                if len(route) >= 9:
                    route[0].location.z += .3
                    freq_m = min(65.0, max(35.0, scenario.float_param('frequency', 45.0)))
                    opp_speed = 6.0
                    specs.append(ActorSpec(
                        'b2d_opposing', KIND_VEHICLE_ROUTE, VEHICLE_MODEL,
                        route[0], BEHAVIOR_FOLLOW, route, target_speed=opp_speed,
                        activation_distance=52., role_name='b2d_oncoming',
                        flow_interval_s=freq_m / opp_speed,
                        flow_max_active=3,
                        destroy_at_end=True,
                    ))
        return specs

    def _slow_lead(
        self, episode: EpisodeRoute, scenario: ScenarioSpec, cfg: Bench2DriveConfig
    ) -> List[ActorSpec]:
        distance = self._scene_distance(
            episode, scenario.float_param('distance', 45.0), cfg
        )
        hard_brake = scenario.type == 'HardBreakRoute'
        speed = 5. if hard_brake else scenario.float_param('speed', 3.)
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
                behavior=BEHAVIOR_BRAKE_ON_APPROACH if hard_brake else BEHAVIOR_FOLLOW,
                route=route,
                target_speed=max(0.0, speed),
                activation_distance=26. if hard_brake else 0.,
                role_name='b2d_lead',
            )
        ]

    def _cut_in(
        self, episode: EpisodeRoute, scenario: ScenarioSpec, cfg: Bench2DriveConfig
    ) -> List[ActorSpec]:
        lane = self._lane_width(episode, episode.trigger_index)
        if scenario.type == 'ParkingExit':
            # Move only the spawn pose. The driving route must still lead out of the bay.
            ref = episode.waypoints[0]
            left = scenario.str_param('direction', 'right').lower() == 'left'
            bay = ref.get_left_lane() if left else ref.get_right_lane()
            if bay is None or bay.lane_type not in (carla.LaneType.Parking, carla.LaneType.Shoulder):
                raise ValueError('ParkingExit requires an adjacent parking lane or shoulder')
            self.parking_spawn = bay.transform
            specs = []
            for index, (param, advance) in enumerate((('front_vehicle_distance', bay.next),
                                                      ('behind_vehicle_distance', bay.previous))):
                distance = min(20., max(7., scenario.float_param(param, 9.)))
                candidates = advance(distance)
                if candidates and candidates[0].lane_type == bay.lane_type:
                    pose = candidates[0].transform
                else:
                    pose = bay.transform
                    pose.location += pose.get_forward_vector() * (distance if index == 0 else -distance)
                pose.location.z += .3
                specs.append(self._static_vehicle(scenario, index, pose))
            return specs

        # Spawn slightly behind the trigger in the adjacent lane, then merge
        # into the ego lane shortly after the trigger.
        merge_at = min(
            episode.length - 10.0,
            max(episode.trigger_distance + 15.0, 30.0),
        )
        start = max(6.0, merge_at - 45.0)
        lateral = -lane if scenario.type == 'ParkingCutIn' else lane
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
        lateral = side * (lane / 2 + 1.6)
        transform = self._offset_pose(episode, distance, lateral, lift=.05)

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
                activation_distance=min(17., float(cfg.actor_activation_distance)),
                crossing_direction=crossing_dir,
                crossing_distance=width * 3.0 + 4.0,
                target_speed=1.6,
                role_name='b2d_pedestrian',
            )
        ]
        if scenario.type == 'DynamicObjectCrossing':
            # Place the occluder BEFORE the crossing, on the walker's side.
            blocker = self._offset_pose(episode, max(6., distance - 3.5), side * (lane/2 + .7), lift=.05)
            model = scenario.str_param('blocker_model', 'static.prop.busstoplb')
            if model.startswith('vehicle.'):
                blocker.location.z += .25
                car = self._static_vehicle(scenario, 1, blocker)
                car.model = model
                specs.append(car)
            else:
                specs.append(ActorSpec('b2d_crossing_screen', KIND_PROP, model, blocker))
        return specs

    def _flow(
        self, episode: EpisodeRoute, scenario: ScenarioSpec, cfg: Bench2DriveConfig
    ) -> List[ActorSpec]:
        # Resolve the actual crossing/merging road whenever the XML provides it.
        # Projecting all flows into the reversed neighbouring lane creates head-ons.
        if {'start_actor_flow', 'end_actor_flow'} <= scenario.parameters.keys():
            start, end = [carla.Location(*[float(scenario.parameters[key][k]) for k in 'xyz'])
                          for key in ('start_actor_flow', 'end_actor_flow')]
            wp = self._map.get_waypoint(start)
            route = [wp.transform]
            for _ in range(100):
                options = wp.next(4.)
                if not options or route[-1].location.distance(end) < 5.:
                    break
                wp = min(options, key=lambda w: w.transform.location.distance(end))
                route.append(wp.transform)
            if len(route) >= 6 and route[0].location.distance(episode.transforms[0].location) >= 6.:
                route[0].location.z += .3
                speed = max(4., scenario.float_param('flow_speed', 8.))
                trigger = episode.transforms[episode.trigger_index].location
                return [ActorSpec('b2d_flow0', KIND_VEHICLE_ROUTE, VEHICLE_MODEL,
                                  route[0], BEHAVIOR_FOLLOW, route, target_speed=speed,
                                  activation_distance=route[0].location.distance(trigger) + 12.,
                                  role_name='b2d_flow')]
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

    @staticmethod
    def _offset_pose(episode, distance, lateral, yaw=0., lift=.3):
        """Preserve the lateral offset of props, pedestrians and parked cars."""
        base = episode.transform_at(max(0., min(distance, episode.length)))
        loc = base.location + base.get_right_vector() * lateral
        loc.z += lift
        return carla.Transform(loc, carla.Rotation(yaw=base.rotation.yaw + yaw))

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
