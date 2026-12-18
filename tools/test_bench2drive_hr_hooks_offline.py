"""Offline contract checks for HR's suite hooks and explicit ego routes.

Run from any directory with Python + NumPy; no CARLA server or gym required.
"""
import importlib.util
import pathlib
import sys
import types
import unittest
from unittest.mock import Mock

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def module(name, **attrs):
    obj = types.ModuleType(name)
    obj.__dict__.update(attrs)
    sys.modules[name] = obj
    return obj


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    obj = importlib.util.module_from_spec(spec)
    sys.modules[name] = obj
    spec.loader.exec_module(obj)
    return obj


class Location:
    def __init__(self, x=0, y=0, z=0):
        self.x, self.y, self.z = x, y, z


class Rotation:
    def __init__(self, pitch=0, yaw=0, roll=0):
        self.pitch, self.yaw, self.roll = pitch, yaw, roll


class Transform:
    def __init__(self, location=None, rotation=None):
        self.location = location or Location()
        self.rotation = rotation or Rotation()


class StubTaskVehicle:
    def __init__(self, vehicle, targets, spawn_points, endless, route_plan=None):
        self.vehicle, self.targets, self.route_plan = vehicle, targets, route_plan


module('carla', Location=Location, Rotation=Rotation, Transform=Transform)
module('gym', Env=object)
module('cv2')
for name in ('envs', 'envs.carla_gym', 'envs.carla_gym.core',
             'envs.carla_gym.core.task_actor', 'envs.carla_gym.core.task_actor.ego_vehicle',
             'envs.carla_gym.core.task_actor.common', 'envs.carla_gym.utils'):
    module(name).__path__ = []
module('envs.carla_gym.core.task_actor.common.task_vehicle', TaskVehicle=StubTaskVehicle)
ego_mod = load('envs.carla_gym.core.task_actor.ego_vehicle.ego_vehicle_handler',
               'envs/carla_gym/core/task_actor/ego_vehicle/ego_vehicle_handler.py')
for path, name in (
    ('core.zombie_vehicle.zombie_vehicle_handler', 'ZombieVehicleHandler'),
    ('core.obs_manager.obs_manager_handler', 'ObsManagerHandler'),
    ('core.task_actor.scenario_actor.scenario_actor_handler', 'ScenarioActorHandler'),
    ('utils.traffic_light', 'TrafficLightHandler'),
):
    module('envs.carla_gym.' + path, **{name: object})
module('envs.carla_gym.utils.constants', CARLA_FPS=20)
module('envs.carla_gym.utils.hazard_actor', lbc_hazard_vehicle=lambda *a, **k: None)
env_mod = load('envs.carla_gym.carla_multi_agent_env', 'envs/carla_gym/carla_multi_agent_env.py')


class OfflineHooks(unittest.TestCase):
    def test_reset_and_step_hook_order(self):
        events = []
        task = {'ego_vehicles': {'routes': 'r'}, 'route_plans': {'hero': ['p']},
                'spawn_index': 0, 'align_spawn_to_road': True,
                'scenario_actors': {}, 'num_zombie_vehicles': [0, 0]}
        env = env_mod.CarlaMultiAgentEnv.__new__(env_mod.CarlaMultiAgentEnv)
        env._task, env._shuffle_task = task, False
        env.clean = lambda: events.append('clean')
        env._prepare_episode = lambda: events.append('prepare')
        env._spawn_scene_actors = lambda locs: events.append(('spawn', locs))
        env._tick_scene_actors = lambda: events.append('scene_tick')
        env._ev_handler = Mock(ego_vehicles={'hero': object()})
        env._ev_handler.reset.side_effect = lambda *a, **kw: events.append(('ego', a, kw)) or ['loc']
        env._ev_handler.tick.return_value = ({'hero': 1}, {'__all__': False}, {'hero': {}})
        env._sa_handler, env._zv_handler, env._om_handler = Mock(), Mock(), Mock()
        env._om_handler.get_observation.return_value = {'obs': True}
        env._world = Mock()
        stamp = types.SimpleNamespace(frame=10, platform_timestamp=1, elapsed_seconds=2)
        env._world.get_snapshot.return_value = types.SimpleNamespace(timestamp=stamp)
        self.assertEqual(env.reset(), {'obs': True})
        self.assertEqual([x if isinstance(x, str) else x[0] for x in events],
                         ['clean', 'prepare', 'ego', 'spawn'])
        self.assertEqual(events[2][2], {'route_plans': task['route_plans'], 'spawn_index': 0,
                                        'align_spawn_to_road': True})
        env._zv_handler.reset.assert_called_once_with([0, 1], ['loc'])
        env.step({'hero': 'control'})
        self.assertEqual(events[-1], 'scene_tick')
        env._ev_handler.apply_control.assert_called_once_with({'hero': 'control'})

    def test_ego_explicit_and_default_routes(self):
        handler = ego_mod.EgoVehicleHandler.__new__(ego_mod.EgoVehicleHandler)
        handler.ego_vehicles, handler.reward_buffers, handler.info_buffers = {}, {}, {}
        handler.reward_handlers, handler.terminal_handlers = {}, {}
        handler._reward_configs = handler._terminal_configs = {'hero': {}}
        handler._build_instance = lambda *a: object()
        handler._spawn_transforms = []
        actor = Mock()
        actor.get_location.return_value = 'spawn-location'
        blueprint = Mock()
        handler._world = Mock()
        handler._world.try_spawn_actor.return_value = actor
        handler._world.get_blueprint_library.return_value.filter.return_value = [blueprint]
        handler._map = Mock()
        handler._map.get_waypoint.return_value.transform.location = Location(1, 0, 5)
        transforms = [Transform(Location(x=i, z=1), Rotation(yaw=10)) for i in range(4)]
        config = {'actors': {'hero': {'model': 'vehicle.*'}}, 'routes': {'hero': transforms},
                  'endless': {'hero': False}}
        plan = [('w0', 0), ('w1', 1), ('w2', 2), ('w3', 3)]
        self.assertEqual(handler.reset(config, route_plans={'hero': plan}, spawn_index=1,
                                       align_spawn_to_road=True), ['spawn-location'])
        vehicle = handler.ego_vehicles['hero']
        self.assertEqual(vehicle.route_plan, plan[1:])
        self.assertEqual(vehicle.targets, transforms[2:])
        used_transform = handler._world.try_spawn_actor.call_args.args[1]
        self.assertEqual(used_transform.location.x, 1)
        self.assertEqual(used_transform.location.z, 6.321)
        self.assertEqual(transforms[1].location.z, 1)
        handler.reset(config)
        self.assertIsNone(handler.ego_vehicles['hero'].route_plan)
        self.assertEqual(handler.ego_vehicles['hero'].targets, transforms[1:])

    def test_failed_spawn_is_reported(self):
        handler = ego_mod.EgoVehicleHandler.__new__(ego_mod.EgoVehicleHandler)
        handler._world, handler._map, handler._spawn_transforms = Mock(), Mock(), []
        handler._map.get_waypoint.return_value.transform.location = Location()
        handler._world.get_blueprint_library.return_value.filter.return_value = [Mock()]
        handler._world.try_spawn_actor.return_value = None
        cfg = {'actors': {'hero': {'model': 'vehicle.*'}},
               'routes': {'hero': [Transform(), Transform()]}}
        with self.assertRaisesRegex(ego_mod.EgoVehicleSpawnError, 'Failed to spawn ego hero'):
            handler.reset(cfg, spawn_index=0, align_spawn_to_road=True)
        handler._world.tick.assert_not_called()
        # A transport error after CARLA accepts the spawn must not leak a hero
        # that the handler has not yet registered for cleanup.
        actor = Mock()
        handler._world.try_spawn_actor.return_value = actor
        handler._world.tick.side_effect = RuntimeError('tick failed')
        with self.assertRaisesRegex(RuntimeError, 'tick failed'):
            handler.reset(cfg, spawn_index=0, align_spawn_to_road=True)
        actor.destroy.assert_called_once_with()
        handler._world.tick.side_effect = None
        handler._map.get_waypoint.return_value.transform.location = Location(7, 0, 0)
        with self.assertRaisesRegex(RuntimeError, 'from the nearest driving lane'):
            handler.reset(cfg, spawn_index=0, align_spawn_to_road=True)


if __name__ == '__main__':
    unittest.main()
