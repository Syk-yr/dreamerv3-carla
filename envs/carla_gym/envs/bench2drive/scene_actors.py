"""Runtime manager for the approximate Bench2Drive scene actors.

The manager owns every actor created from a :class:`ActorSpec`:

* ``vehicle_static``  -- parked obstacle / construction / accident vehicle;
* ``vehicle_route``   -- vehicle following a short route (lead, cut-in, flow,
  oncoming), driven by the same ``LocalPlanner`` PID controller used by the
  carla-roach scenario actors;
* ``walker``           -- pedestrian crossing the ego lane on activation.

All actors are spawned after the ego vehicle and destroyed on ``clean()``.
Actor creation and control failures abort the episode with a useful error.
"""

from __future__ import annotations

import random
from typing import List, Sequence

import carla

from envs.carla_gym.envs.bench2drive.scene_builder import (
    BEHAVIOR_BRAKE_ON_APPROACH,
    BEHAVIOR_STATIC,
    ActorSpec,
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
        if self.spec.behavior == BEHAVIOR_STATIC:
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
            self._hold()
            return

        if (
            self.spec.behavior == BEHAVIOR_BRAKE_ON_APPROACH
            and self.ego_distance() < 30.0
        ):
            self._hold()
            return

        velocity = self.actor.get_velocity()
        forward = transform.get_forward_vector()
        forward_speed = velocity.x * forward.x + velocity.y * forward.y + velocity.z * forward.z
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
        self.spawned = 0

    def spawn(self, specs: Sequence[ActorSpec]) -> int:
        if not specs:
            return 0
        try:
            for spec in specs:
                actor = self._spawn_one(spec)
                if actor is None:
                    raise RuntimeError('could not spawn {}'.format(spec.actor_id))
                try:
                    if spec.kind == KIND_WALKER:
                        wrapped = _WalkerActor(spec, actor, self._ego)
                    else:
                        wrapped = _VehicleActor(spec, actor, self._ego, self._world.get_map())
                except Exception:
                    actor.destroy()
                    raise
                self._actors.append(wrapped)
                self.spawned += 1
        except Exception as exc:
            self.clean()
            raise RuntimeError('Bench2Drive scene actor setup failed: {}'.format(exc)) from exc
        return self.spawned

    def _spawn_one(self, spec: ActorSpec):
        blueprint = self._blueprint(spec)
        if blueprint is None:
            return None
        if spec.kind == KIND_WALKER:
            transform = carla.Transform(
                carla.Location(
                    x=spec.spawn.location.x,
                    y=spec.spawn.location.y,
                    z=spec.spawn.location.z + 0.8,
                ),
                spec.spawn.rotation,
            )
        else:
            transform = carla.Transform(
                carla.Location(x=spec.spawn.location.x, y=spec.spawn.location.y,
                               z=spec.spawn.location.z), spec.spawn.rotation)

        if self._ego is not None:
            if transform.location.distance(self._ego.get_location()) < 4.0:
                return None
        actor = self._world.try_spawn_actor(blueprint, transform)
        if actor is None:
            # Retry once with a small height offset; large maps occasionally
            # report a collision at the exact lane height.
            transform.location.z += 0.5
            actor = self._world.try_spawn_actor(blueprint, transform)
        return actor

    def _blueprint(self, spec: ActorSpec):
        library = self._world.get_blueprint_library()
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

        candidates = [
            bp
            for bp in library.filter(spec.model or 'vehicle.*')
            if bp.has_attribute('number_of_wheels')
            and int(bp.get_attribute('number_of_wheels')) == 4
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

    def tick(self) -> None:
        for actor in self._actors:
            actor.tick()

    def clean(self) -> None:
        for actor in self._actors:
            actor.clean()
        self._actors = []
        self.spawned = 0

    def __len__(self) -> int:
        return len(self._actors)
