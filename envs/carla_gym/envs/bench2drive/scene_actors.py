"""Runtime manager for the approximate Bench2Drive scene actors.

The manager owns every actor created from a :class:`ActorSpec`:

* ``vehicle_static``  -- parked obstacle / construction / accident vehicle;
* ``vehicle_route``   -- vehicle following a short route (lead, cut-in, flow,
  oncoming), driven by the same ``LocalPlanner`` PID controller used by the
  carla-roach scenario actors;
* ``walker``           -- pedestrian crossing the ego lane on activation.
* ``prop``             -- a fixed collision-enabled obstruction.

All actors are spawned after the ego vehicle and destroyed on ``clean()``.
Actor creation and control failures abort the episode with a useful error.
"""

from __future__ import annotations

import random
import math
from typing import List, Sequence

import carla

from envs.carla_gym.utils.constants import CARLA_FPS

from envs.carla_gym.envs.bench2drive.scene_builder import (
    BEHAVIOR_BRAKE_ON_APPROACH,
    BEHAVIOR_STATIC,
    ActorSpec,
    KIND_PROP,
    KIND_VEHICLE_STATIC,
    KIND_WALKER,
)

from envs.carla_gym.core.task_actor.scenario_actor.agents.utils.local_planner import (
    LocalPlanner, RoadOption,
)


class _SpawnedActor(object):
    """Common bookkeeping for one spawned actor."""

    def __init__(self, spec: ActorSpec, actor, ego_vehicle):
        self.spec = spec
        self.actor = actor
        self._ego = ego_vehicle
        self._active = spec.activation_distance <= 0.0
        self._destroyed = False

    def ego_distance(self) -> float:
        try:
            return self.actor.get_location().distance(self._ego.get_location())
        except Exception:  # pragma: no cover - actor may have been destroyed
            return float('inf')

    def update_activation(self) -> bool:
        if not self._active and self.ego_distance() <= self.spec.activation_distance:
            self._active = True
        return self._active

    def tick(self):
        # Fixed props need no controls.
        pass

    def clean(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        try:
            self.actor.destroy()
        except Exception:  # pragma: no cover - already gone
            pass


class _VehicleActor(_SpawnedActor):
    def __init__(self, spec, actor, ego_vehicle, carla_map):
        super(_VehicleActor, self).__init__(spec, actor, ego_vehicle)
        self._planner = LocalPlanner(target_speed=spec.target_speed) if LocalPlanner else None
        self._route_plan = self._build_plan(carla_map, spec.route)
        if spec.behavior != BEHAVIOR_STATIC and len(self._route_plan) < 2:
            raise ValueError('Scene actor {} has no usable road plan'.format(spec.actor_id))
        self._route_idx = 0
        self._brake_ticks = None
        self._despawn_ticks = None
        self._opened = False

    @staticmethod
    def _build_plan(carla_map, transforms: Sequence[carla.Transform]):
        plan = []
        if RoadOption is None:
            return plan
        for transform in transforms:
            waypoint = carla_map.get_waypoint(
                transform.location,
                project_to_road=True,
                lane_type=carla.LaneType.Driving,
            )
            if waypoint is not None:
                plan.append((waypoint, RoadOption.LANEFOLLOW))
        return plan

    def tick(self) -> None:
        if self._destroyed:
            return
        if self.spec.behavior == BEHAVIOR_STATIC:
            if self.spec.despawn_after_s > 0.0 and self.update_activation():
                if self._despawn_ticks is None:
                    self._despawn_ticks = max(1, round(self.spec.despawn_after_s * CARLA_FPS))
                else:
                    self._despawn_ticks -= 1
                if self._despawn_ticks <= 0:
                    self.clean()
                    return
            if self.spec.door is not None and not self._opened and self.update_activation():
                self.actor.open_door(self.spec.door)
                self._opened = True
            self._hold()
            return
        if not self.update_activation():
            self._hold()
            return
        if self._planner is None or len(self._route_plan) < 2:
            self._hold()
            return

        transform = self.actor.get_transform()
        location = transform.location
        # Advance along the route, but keep the search local: the vehicle cannot
        # jump more than a few waypoints per tick.
        best_idx, best_dist = self._route_idx, float('inf')
        limit = min(len(self._route_plan), self._route_idx + 12)
        for idx in range(self._route_idx, limit):
            waypoint_location = self._route_plan[idx][0].transform.location
            dist = location.distance(waypoint_location)
            if dist < best_dist:
                best_idx, best_dist = idx, dist
        self._route_idx = best_idx

        if self._route_idx >= len(self._route_plan) - 1:
            if self.spec.destroy_at_end:
                self.clean()
            else:
                self._hold()
            return

        velocity = self.actor.get_velocity()
        forward = transform.get_forward_vector()
        forward_speed = velocity.x * forward.x + velocity.y * forward.y + velocity.z * forward.z
        if self.spec.behavior == BEHAVIOR_BRAKE_ON_APPROACH:
            if self._brake_ticks is None and forward_speed > 2. and self.ego_distance() < 15.:
                self._brake_ticks = round(1.5 * CARLA_FPS)
            if self._brake_ticks:
                self._brake_ticks -= 1
                self.actor.apply_control(carla.VehicleControl(brake=1.))
                return
        try:
            throttle, steer, brake = self._planner.run_step(
                self._route_plan[self._route_idx:], transform, forward_speed
            )
        except Exception as exc:
            raise RuntimeError('Scene actor {} control failed'.format(self.spec.actor_id)) from exc

        control = carla.VehicleControl(
            throttle=float(max(0.0, min(1.0, throttle))),
            steer=float(max(-1.0, min(1.0, steer))),
            brake=float(max(0.0, min(1.0, brake))),
            gear=1,
        )
        self.actor.apply_control(control)

    def _hold(self) -> None:
        try:
            self.actor.apply_control(
                carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0, hand_brake=True, gear=1)
            )
        except Exception:  # pragma: no cover
            pass


class _WalkerActor(_SpawnedActor):
    def __init__(self, spec, actor, ego_vehicle):
        super(_WalkerActor, self).__init__(spec, actor, ego_vehicle)
        self._spawn_location = actor.get_location()
        self._done = False

    def tick(self) -> None:
        if self._done or not self.update_activation():
            return
        try:
            if self._spawn_location.distance(self.actor.get_location()) >= self.spec.crossing_distance:
                self._done = True
                self.actor.apply_control(carla.WalkerControl(carla.Vector3D(0.0, 0.0, 0.0), 0.0))
                return
            direction = carla.Vector3D(*self.spec.crossing_direction)
            if direction.length() < 1e-6:  # pragma: no cover - defensive
                self._done = True
                return
            control = carla.WalkerControl()
            control.direction = direction
            control.speed = float(self.spec.target_speed or 1.4)
            control.jump = False
            self.actor.apply_control(control)
        except Exception as exc:
            raise RuntimeError('Scene actor {} walker control failed'.format(self.spec.actor_id)) from exc


class SceneActorSpawnError(RuntimeError):
    """A scene actor could not be placed after bounded collision retries."""


class SceneActorManager(object):
    """Spawn, tick and destroy the approximate scene actors of one episode."""

    def __init__(
        self,
        world: carla.World,
        client: carla.Client,
        ego_vehicle: carla.Vehicle,
        seed: int = 0,
    ):
        self._world = world
        self._client = client
        self._ego = ego_vehicle
        self._rng = random.Random(int(seed))
        self._actors: List[_SpawnedActor] = []
        self._flow_spawners = []
        self.spawned = 0

    def spawn(self, specs: Sequence[ActorSpec]) -> int:
        if not specs:
            return 0
        try:
            for spec in specs:
                actor = self._spawn_one(spec)
                try:
                    if spec.kind == KIND_PROP:
                        actor.set_simulate_physics(False)
                        wrapped = _SpawnedActor(spec, actor, self._ego)
                    elif spec.kind == KIND_WALKER:
                        wrapped = _WalkerActor(spec, actor, self._ego)
                    else:
                        wrapped = _VehicleActor(spec, actor, self._ego, self._world.get_map())
                except Exception:
                    actor.destroy()
                    raise
                self._actors.append(wrapped)
                self.spawned += 1
                if spec.flow_interval_s > 0.0 and spec.flow_max_active > 1:
                    interval_ticks = max(10, round(spec.flow_interval_s * CARLA_FPS))
                    self._flow_spawners.append([spec, interval_ticks, interval_ticks])
        except SceneActorSpawnError:
            self.clean()
            raise
        except Exception as exc:
            self.clean()
            raise RuntimeError('Bench2Drive scene actor setup failed: {}'.format(exc)) from exc
        return self.spawned

    def _spawn_one(self, spec: ActorSpec):
        blueprint = self._blueprint(spec)
        if blueprint is None:
            raise ValueError('no blueprint available for {} (model={}, kind={})'.format(
                spec.actor_id, spec.model, spec.kind))
        original = spec.spawn.location
        yaw = math.radians(spec.spawn.rotation.yaw)
        offsets = (0.0, 2.0, -2.0, 4.0, -4.0) if (
            spec.kind == KIND_VEHICLE_STATIC and spec.behavior == BEHAVIOR_STATIC
        ) else (0.0,)
        attempts = 0
        rejected_near_ego = 0
        ego_location = self._ego.get_location() if self._ego is not None else None
        for offset in offsets:
            for z_offset in (0.0, 0.5):
                transform = carla.Transform(
                    carla.Location(
                        x=original.x + offset * math.cos(yaw),
                        y=original.y + offset * math.sin(yaw),
                        z=original.z + (0.8 if spec.kind == KIND_WALKER else 0.0) + z_offset,
                    ),
                    spec.spawn.rotation,
                )
                if ego_location is not None and transform.location.distance(ego_location) < 4.0:
                    rejected_near_ego += 1
                    continue
                attempts += 1
                actor = self._world.try_spawn_actor(blueprint, transform)
                if actor is not None:
                    return actor
        raise SceneActorSpawnError(
            'could not spawn {} at ({:.2f}, {:.2f}, {:.2f}); '
            'blueprint={}, attempts={}, rejected_near_ego={}'.format(
                spec.actor_id, original.x, original.y, original.z,
                getattr(blueprint, 'id', spec.model), attempts, rejected_near_ego))

    def _blueprint(self, spec: ActorSpec):
        library = self._world.get_blueprint_library()
        if spec.kind == KIND_PROP:
            return library.find(spec.model)
        if spec.kind == KIND_WALKER:
            candidates = list(library.filter(spec.model or 'walker.pedestrian.*'))
            if not candidates:
                return None
            blueprint = self._rng.choice(candidates)
            if blueprint.has_attribute('is_invincible'):
                blueprint.set_attribute('is_invincible', 'false')
            if blueprint.has_attribute('speed'):
                blueprint.set_attribute('speed', '{:.2f}'.format(spec.target_speed or 1.4))
            return blueprint

        generic_vehicle = (spec.model or 'vehicle.*') == 'vehicle.*'
        candidates = [
            bp
            for bp in library.filter(spec.model or 'vehicle.*')
            if (not generic_vehicle or (
                bp.has_attribute('number_of_wheels')
                and int(bp.get_attribute('number_of_wheels')) == 4
            ))
            and (spec.kind != KIND_VEHICLE_STATIC or not generic_vehicle
                 or not bp.has_attribute('base_type') or bp.get_attribute('base_type').as_str() == 'car')
            and (spec.door is None or (bp.has_attribute('has_dynamic_doors')
                                       and bp.get_attribute('has_dynamic_doors').as_bool()))
        ]
        if not candidates:
            return None
        blueprint = self._rng.choice(candidates)
        if blueprint.has_attribute('color'):
            colors = blueprint.get_attribute('color').recommended_values
            if colors:
                blueprint.set_attribute('color', self._rng.choice(colors))
        if blueprint.has_attribute('driver_id'):
            drivers = blueprint.get_attribute('driver_id').recommended_values
            if drivers:
                blueprint.set_attribute('driver_id', self._rng.choice(drivers))
        if blueprint.has_attribute('role_name'):
            blueprint.set_attribute(
                'role_name', spec.role_name or spec.actor_id
            )
        return blueprint

    def _try_spawn_flow_vehicle(self, spec: ActorSpec) -> None:
        spawn_loc = spec.spawn.location
        if self._ego is not None:
            try:
                if spawn_loc.distance(self._ego.get_location()) < 14.0:
                    return
            except Exception:
                return
        active = 0
        for item in self._actors:
            if item._destroyed:
                continue
            if item.spec.actor_id == spec.actor_id:
                active += 1
            try:
                if item.actor.get_location().distance(spawn_loc) < 12.0:
                    return
            except Exception:
                continue
        if active >= spec.flow_max_active:
            return
        blueprint = self._blueprint(spec)
        if blueprint is None:
            return
        actor = self._world.try_spawn_actor(blueprint, spec.spawn)
        if actor is None:
            return
        try:
            wrapped = _VehicleActor(spec, actor, self._ego, self._world.get_map())
        except Exception:
            actor.destroy()
            return
        self._actors.append(wrapped)
        self.spawned += 1

    def tick(self) -> None:
        for actor in self._actors:
            actor.tick()
        for entry in self._flow_spawners:
            spec, interval_ticks, cooldown = entry
            cooldown -= 1
            if cooldown <= 0:
                self._try_spawn_flow_vehicle(spec)
                cooldown = interval_ticks
            entry[2] = cooldown

    def clean(self) -> None:
        for actor in self._actors:
            actor.clean()
        self._actors = []
        self._flow_spawners = []
        self.spawned = 0

    def __len__(self) -> int:
        return len(self._actors)
