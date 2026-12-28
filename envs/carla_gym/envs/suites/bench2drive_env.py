"""``Bench2Drive-v0``: HR training environment on Bench2Drive roads and scenes.

The environment reuses HR's existing CARLA stack (birdview observations, reward,
termination, zombie traffic) and swaps only the task source:

* road settings come from the embedded Bench2Drive route XML
  (town + waypoints + weathers);
* scene settings come from the ``<scenarios>`` block of the same route
  (type, trigger point, distance/direction/speed parameters);
* the approximate scene actors are spawned by :mod:`envs.bench2drive.scene_actors`
  unless ``scenario_actors: off``.

Switching a run is a one-line change in the Hydra config, e.g.
``train_envs: b2d_town12`` instead of ``train_envs: lb_data``.
"""

from __future__ import annotations

import random
from typing import Dict, List, Optional

from envs.carla_gym.envs.bench2drive.config import Bench2DriveConfig, build_task_metas
from envs.carla_gym.envs.bench2drive.route_builder import EpisodeRoute, RoutePathBuilder
from envs.carla_gym.envs.bench2drive.route_parser import RouteSpec, load_routes
from envs.carla_gym.envs.bench2drive.scene_actors import SceneActorManager, SceneActorSpawnError
from envs.carla_gym.envs.bench2drive.scene_builder import ActorSpec, SceneBuilder
from envs.carla_gym.envs.bench2drive.weather import WeatherTimeline, resolve_weather
from envs.carla_gym.carla_multi_agent_env import CarlaMultiAgentEnv
from envs.carla_gym.utils.obstacles import reserve_parking, set_parked_visible
from envs.carla_gym.core.task_actor.ego_vehicle.ego_vehicle_handler import EgoVehicleSpawnError


# Empirical Bench2Drive difficulty priors (from HR-v2 220-route diagnostic)
# Upweights high-failure safety/interaction scenarios while keeping every scene sampled.
PLR_SCENARIO_WEIGHTS = {
    'DynamicObjectCrossing': 2.8,
    'CrossingBicycleFlow': 2.6,
    'BlockedIntersection': 2.6,
    'ConstructionObstacleTwoWays': 2.5,
    'ConstructionObstacle': 2.4,
    'AccidentTwoWays': 2.4,
    'ParkedObstacleTwoWays': 2.4,
    'HazardAtSideLaneTwoWays': 2.5,
    'HazardAtSideLane': 2.0,
    'SignalizedJunctionLeftTurn': 2.4,
    'SignalizedJunctionLeftTurnEnterFlow': 2.4,
    'SignalizedJunctionRightTurn': 2.0,
    'NonSignalizedJunctionLeftTurn': 2.2,
    'NonSignalizedJunctionLeftTurnEnterFlow': 2.2,
    'NonSignalizedJunctionRightTurn': 1.8,
    'OppositeVehicleRunningRedLight': 2.4,
    'OppositeVehicleTakingPriority': 2.2,
    'EnterActorFlow': 2.4,
    'EnterActorFlowV2': 2.4,
    'MergerIntoSlowTraffic': 2.2,
    'MergerIntoSlowTrafficV2': 2.2,
    'ParkingExit': 2.2,
    'HardBreakRoute': 2.2,
    'YieldToEmergencyVehicle': 2.0,
    'VehicleTurningRoutePedestrian': 2.4,
    'PedestrianCrossing': 2.2,
    'HighwayCutIn': 1.8,
    'HighwayExit': 1.8,
    'InterurbanActorFlow': 2.0,
    'InterurbanAdvancedActorFlow': 2.0,
}


class Bench2DriveEnv(CarlaMultiAgentEnv):
    """Multi-agent CARLA env whose tasks are Bench2Drive ``(route, scenario)`` pairs."""

    def __init__(
        self,
        carla_map: str,
        host: str,
        port: int,
        seed: int,
        no_rendering: bool,
        obs_configs: Dict,
        reward_configs: Dict,
        terminal_configs: Dict,
        **env_configs,
    ):
        self._cfg = Bench2DriveConfig.from_dict(env_configs, town=carla_map)
        if not self._cfg.town:
            self._cfg.town = carla_map

        routes = load_routes(self._cfg.route_file)
        self._routes: Dict[tuple, RouteSpec] = {
            (route.source, int(route.route_id)): route for route in routes
        }
        task_metas = build_task_metas(routes, self._cfg, town=carla_map)

        self._warmup_tasks = [idx for idx, meta in enumerate(task_metas)
                              if meta['scenario_type'] in ('LaneFollow', 'VanillaTurn')]
        self._plr_probs = None
        if bool(self._cfg.extra.get('plr_curriculum', False)) and len(task_metas) > 0:
            raw_w = [float(PLR_SCENARIO_WEIGHTS.get(m.get('scenario_type', ''), 1.0)) for m in task_metas]
            total_w = sum(raw_w)
            self._plr_probs = [w / total_w for w in raw_w]
        self._warmup = False
        self._rng = random.Random(int(seed))
        self._path_builder: Optional[RoutePathBuilder] = None
        self._scene_builder: Optional[SceneBuilder] = None
        self._scene_actors: Optional[SceneActorManager] = None
        self._episode: Optional[EpisodeRoute] = None
        self._weather: Optional[WeatherTimeline] = None
        self._pending_actor_specs: List[ActorSpec] = []
        self._weather_step = -1
        self._spawned_scene_actors = 0
        self._reserved_parking = set()

        print(
            '[bench2drive] town={} route_file={} tasks={} scenario_types={} '
            'abilities={} spawn={} actors={} weather={}'.format(
                carla_map,
                self._cfg.route_file,
                len(task_metas),
                list(self._cfg.scenario_types) or 'all',
                list(self._cfg.scenario_abilities) or 'all',
                self._cfg.spawn_mode,
                self._cfg.scenario_actors,
                self._cfg.weather_mode,
            ),
            flush=True,
        )

        super(Bench2DriveEnv, self).__init__(
            carla_map,
            host,
            port,
            seed,
            no_rendering,
            obs_configs,
            reward_configs,
            terminal_configs,
            task_metas,
        )

    def sample_task(self, rng, warmup=False):
        self._warmup = bool(warmup)
        if self._warmup and not self._warmup_tasks:
            raise ValueError('Warm-up requires LaneFollow or VanillaTurn routes')
        if self._warmup:
            return int(rng.choice(self._warmup_tasks))
        if self._plr_probs is not None:
            return int(rng.choice(self.num_tasks, p=self._plr_probs))
        return int(rng.choice(self.num_tasks))

    def reset(self):
        """Retry complete scenes on recoverable spawn failures, never partial scenes."""
        original_shuffle = self._shuffle_task
        evaluation = self._evaluation or any(
            config.get('kwargs', {}).get('eval_mode', False)
            for config in self._ev_handler._terminal_configs.values()
        )
        attempted_tasks = set()
        try:
            for attempt in range(5):
                try:
                    return super().reset()
                except (EgoVehicleSpawnError, SceneActorSpawnError) as exc:
                    attempted_tasks.add(self._task_idx)
                    print('[bench2drive] spawn failure port={} town={} route={} scenario={} '
                          'attempt={}/5: {}'.format(
                              self._port, self.carla_map, self._task.get('route_id'),
                              self._task.get('scenario_type'), attempt + 1, exc), flush=True)
                    if attempt == 4:
                        raise
                    # The parent reset cleaned all actors before re-raising.
                    self._shuffle_task = False
                    # Give the original start one more try after a clean simulation tick.
                    # Evaluation must never silently substitute a different task.
                    if attempt > 0 and not evaluation:
                        eligible = self._warmup_tasks if getattr(self, '_warmup', False) else range(self.num_tasks)
                        remaining = [i for i in eligible if i not in attempted_tasks]
                        if remaining:
                            self.set_task_idx(self._rng.choice(remaining))
        finally:
            self._shuffle_task = original_shuffle

    # ------------------------------------------------------------ HR hooks
    def _prepare_episode(self) -> None:
        """Build the ego route / weather / scene actors for the selected task."""
        meta = self._task
        if self._warmup:
            meta['num_zombie_vehicles'] = self._cfg.extra.get('warmup_vehicles', [0, 0])
        key = (str(meta['route_file']), int(meta['route_id']))
        route = self._routes.get(key)
        if route is None:
            raise KeyError('Bench2Drive route {} not found'.format(key))
        scenario_index = int(meta['scenario_index'])
        scenario = route.scenarios[scenario_index]

        builder = self._get_path_builder()
        episode = builder.build(route, scenario, self._cfg)
        self._episode = episode

        self._task['ego_vehicles'] = {
            'routes': {'hero': list(episode.transforms)},
            'actors': {'hero': {'model': 'vehicle.lincoln.mkz_2020'}},
            # A Bench2Drive route has a defined end: do not extend it randomly.
            'endless': {'hero': False},
        }
        self._task['route_plans'] = {'hero': episode.route_plan()}
        self._task['spawn_index'] = 0
        self._task['align_spawn_to_road'] = True
        self._task['scenario_actors'] = {}

        self._weather = resolve_weather(route, self._cfg, self._rng)
        self._weather.apply(self._world, 0.0)
        self._weather_step = -1

        builder = self._get_scene_builder()
        self._pending_actor_specs = builder.build(episode, scenario, self._cfg)
        if builder.parking_spawn is not None:
            self._task['ego_vehicles']['routes']['hero'][0] = builder.parking_spawn
            # Aim ahead of the bay, not perpendicular to the first road point.
            self._task['route_plans']['hero'] = self._task['route_plans']['hero'][1:]
            if self.carla_map == 'Town15':
                slots = [builder.parking_spawn] + [spec.spawn for spec in self._pending_actor_specs]
                self._reserved_parking = reserve_parking(self._world, slots)
                if self._reserved_parking:
                    self._world.tick()
        self._spawned_scene_actors = 0

    def _spawn_scene_actors(self, ev_spawn_locations) -> None:
        """Spawn the approximate Bench2Drive actors once the ego exists."""
        if not self._pending_actor_specs:
            return
        ego_vehicle = self._ev_handler.ego_vehicles['hero'].vehicle
        manager = SceneActorManager(
            self._world, self._client, ego_vehicle, seed=self._rng.randint(0, 2 ** 31 - 1)
        )
        self._scene_actors = manager
        self._spawned_scene_actors = manager.spawn(self._pending_actor_specs)
        print(
            '[bench2drive] episode route={} scenario={} actors={}/{} weather={}'.format(
                self._task['route_id'],
                self._task['scenario_type'],
                self._spawned_scene_actors,
                len(self._pending_actor_specs),
                self._weather,
            ),
            flush=True,
        )

    def _tick_scene_actors(self) -> None:
        if self._scene_actors is not None:
            self._scene_actors.tick()
        self._update_weather()

    # ------------------------------------------------------------- internal
    def _get_path_builder(self) -> RoutePathBuilder:
        if self._path_builder is None:
            self._path_builder = RoutePathBuilder(
                self._world.get_map(),
                resolution=self._cfg.route_resolution,
                cache_size=self._cfg.route_cache_size,
            )
        return self._path_builder

    def _get_scene_builder(self) -> SceneBuilder:
        if self._scene_builder is None:
            self._scene_builder = SceneBuilder(self._world.get_map())
        return self._scene_builder

    def _update_weather(self) -> None:
        """Follow the Bench2Drive weather timeline as the episode progresses."""
        if self._weather is None or not self._weather.is_dynamic:
            return
        if not self._cfg.weather_follow_route:
            return
        try:
            ego = self._ev_handler.ego_vehicles['hero']
            route_length = max(float(ego.route_length), 1e-3)
            percentage = 100.0 * float(ego.route_completed) / route_length
        except (KeyError, AttributeError, TypeError, ValueError):
            return
        step = int(max(0.0, min(99.999, percentage)))
        if step == self._weather_step:
            return
        self._weather_step = step
        self._weather.apply(self._world, float(step))

    def clean(self) -> None:
        if self._scene_actors is not None:
            try:
                self._scene_actors.clean()
            finally:
                self._scene_actors = None
        self._pending_actor_specs = []
        self._spawned_scene_actors = 0
        try:
            super(Bench2DriveEnv, self).clean()
        finally:
            if self._reserved_parking:
                set_parked_visible(self._world, self._reserved_parking, True)
                self._reserved_parking.clear()

    # ------------------------------------------------------ diagnostics API
    @property
    def bench2drive_config(self) -> Bench2DriveConfig:
        return self._cfg

    @property
    def episode_route(self) -> Optional[EpisodeRoute]:
        return self._episode

    def episode_summary(self) -> Dict[str, object]:
        """Small dict for logs / episode metadata."""
        episode = self._episode
        if episode is None:
            return {}
        return {
            'b2d_route_file': episode.route_file,
            'b2d_route_id': episode.route_id,
            'b2d_scenario_type': episode.scenario_type,
            'b2d_scenario_name': episode.scenario_name,
            'b2d_route_length_m': round(float(episode.length), 2),
            'b2d_trigger_distance_m': round(float(episode.trigger_distance), 2),
            'b2d_scene_actors': int(self._spawned_scene_actors),
        }
