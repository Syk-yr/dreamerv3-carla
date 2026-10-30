"""Offline lifecycle checks: python tools/test_map_preload.py

Runs the source classes with NumPy, dummy CARLA/Gym objects and an in-memory
H5 reader. No CARLA server, gym or h5py installation is needed. This checks
preload/attach ordering and cache reuse, not actual HDF5 or simulator I/O.
"""

import ast
from collections import deque
from contextlib import contextmanager
import time
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OBS_ROOT = 'envs/carla_gym/core/obs_manager/'


def source_class(relative_path, name, **namespace):
    path = ROOT / relative_path
    tree = ast.parse(path.read_text(encoding='utf-8'), filename=str(path))
    tree.body = [node for node in tree.body
                 if isinstance(node, ast.ClassDef) and node.name == name]
    assert len(tree.body) == 1, (relative_path, name)
    namespace.update(__file__=str(path), __name__='map_preload_test')
    exec(compile(tree, str(path), 'exec'), namespace)
    return namespace[name]


def world(town):
    return SimpleNamespace(get_map=lambda: SimpleNamespace(name='/Game/Carla/Maps/' + town))


def ego(town):
    return SimpleNamespace(vehicle=SimpleNamespace(get_world=lambda: world(town)))


class DummyObservation:
    """A non-map observation must stay unattached during preload."""

    def __init__(self, config):
        self.obs_space = {}
        self.parent_actor = None

    def attach_ego_vehicle(self, actor):
        self.parent_actor = actor

    def clean(self):
        self.parent_actor = None


class MemoryH5:
    def __init__(self, events):
        self.events = events
        self.maps = {'Town03': 3, 'Town12': 12, 'Town15': 15}

    def File(self, path, mode, **kwargs):
        town = path.stem
        if town not in self.maps:
            raise FileNotFoundError(str(path))
        self.events.append('read:' + town)
        value = self.maps[town]

        class Dataset(dict):
            attrs = {'world_offset_in_meters': [value, -value], 'pixels_per_meter': 5.0}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        return Dataset({key: np.full((4, 4), value, dtype=np.uint8)
                        for key in ('road', 'lane_marking_all', 'lane_marking_white_broken')})


class MapPreloadTests(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.h5 = MemoryH5(self.events)
        cache = {}

        def load_map_data(path, pixels_per_meter):
            if path.stem not in cache:
                with self.h5.File(path, 'r') as hf:
                    cache[path.stem] = dict(hf, world_offset=np.array(hf.attrs['world_offset_in_meters']))
            return cache[path.stem]

        spaces = SimpleNamespace(Dict=dict, Box=lambda **kwargs: kwargs, Discrete=lambda n: n)

        class BaseObservation:
            def __init__(self):
                self._define_obs_space()

        self.managers = {}
        for name in ('chauffeurnet', 'chauffeurnet_label'):
            self.managers['birdview.' + name] = source_class(
                OBS_ROOT + 'birdview/' + name + '.py', 'ObsManager',
                ObsManagerBase=BaseObservation, np=np, Path=Path, deque=deque,
                spaces=spaces, load_map_data=load_map_data)
        self.managers['dummy'] = DummyObservation
        self.Handler = source_class(
            OBS_ROOT + 'obs_manager_handler.py', 'ObsManagerHandler', spaces=spaces,
            import_module=lambda name: SimpleNamespace(
                ObsManager=self.managers[name.removeprefix('envs.carla_gym.core.obs_manager.')]))
        self.Env = source_class(
            'envs/carla_gym/carla_multi_agent_env.py', 'CarlaMultiAgentEnv',
            gym=SimpleNamespace(Env=object, spaces=spaces), np=np, contextmanager=contextmanager, time=time,
            ObsManagerHandler=self.Handler,
            EgoVehicleHandler=lambda *args: self.events.append('ego_handler'),
            ZombieVehicleHandler=lambda *args, **kwargs: None,
            ScenarioActorHandler=lambda *args: None)
        self.config = dict(module='birdview.chauffeurnet', width_in_pixels=64,
                           pixels_ev_to_bottom=16, pixels_per_meter=5.0, history_idx=[-1])

    def test_environment_preloads_before_ego_and_sensors(self):
        events = self.events

        def init_client(env, carla_map, host, port, **kwargs):
            events.append('carla_ready')
            # Read the actual world name, rather than the constructor's argument.
            env._world = world('Town12')
            env._client = object()
            env._tm = SimpleNamespace(get_port=lambda: 36000)

        config = {'hero': {'birdview': self.config, 'speed': {'module': 'dummy'}}}
        with patch.object(self.Env, '_init_client', init_client):
            env = self.Env('Town03', 'localhost', 30000, 0, True, config, {}, {}, [{}])
        self.assertEqual(events, ['carla_ready', 'read:Town12', 'ego_handler'])
        birdview = env.om_handler._obs_managers['hero']['birdview']
        self.assertEqual(birdview._current_map_name, 'Town12')
        self.assertIsNone(birdview._parent_actor)
        self.assertIsNone(birdview._world)
        self.assertIsNone(env.om_handler._obs_managers['hero']['speed'].parent_actor)

    def test_reset_reuses_arrays_and_attach_follows_town(self):
        for name in ('chauffeurnet', 'chauffeurnet_label'):
            with self.subTest(manager=name):
                self.events.clear()
                # Both observation types now intentionally share one map cache.
                config = dict(self.config, module='birdview.' + name)
                handler = self.Handler({'hero': {'birdview': config},
                                        'other': {'birdview': config}})
                handler.preload_map('/Game/Carla/Maps/Town12')
                first = handler._obs_managers['hero']['birdview']
                road12 = first._road
                self.assertIs(road12, handler._obs_managers['other']['birdview']._road)
                handler.preload_map('Town12')
                expected_reads = ['read:Town12'] if name == 'chauffeurnet' else []
                self.assertEqual(self.events, expected_reads)

                # reset() creates new observation managers after clean().
                handler.clean()
                handler.reset({'hero': ego('Town12'), 'other': ego('Town12')})
                current = handler._obs_managers['hero']['birdview']
                self.assertIsNot(first, current)
                self.assertIs(current._road, road12)
                self.assertEqual(self.events, expected_reads)

                # Rebinding the same manager must override the preloaded town.
                current.attach_ego_vehicle(ego('Town15'))
                self.assertEqual(current._current_map_name, 'Town15')
                self.assertTrue(np.all(current._road == 15))
                np.testing.assert_array_equal(current._world_offset, [15, -15])
                current.attach_ego_vehicle(ego('Town12'))
                self.assertIs(current._road, road12)
                expected_reads = ['read:Town12', 'read:Town15'] if name == 'chauffeurnet' else []
                self.assertEqual(self.events, expected_reads)

                # A reconstructed manager must also follow the new ego world.
                handler.clean()
                handler.reset({'hero': ego('Town15'), 'other': ego('Town15')})
                self.assertEqual(handler._obs_managers['hero']['birdview']._current_map_name, 'Town15')
                self.assertEqual(self.events, expected_reads)

    def test_lazy_attach_and_failed_preload_remain_supported(self):
        for name in ('chauffeurnet', 'chauffeurnet_label'):
            with self.subTest(manager=name):
                self.events.clear()
                manager = self.managers['birdview.' + name](self.config)
                # Existing callers that never preload still work.
                manager.attach_ego_vehicle(ego('Town03'))
                self.assertEqual(self.events, ['read:Town03'] if name == 'chauffeurnet' else [])
                road = manager._road
                with self.assertRaises(FileNotFoundError):
                    manager.preload_map('MissingTown')
                self.assertEqual(manager._current_map_name, 'Town03')
                self.assertIs(manager._road, road)
                manager.preload_map('Town12')
                self.assertEqual(manager._current_map_name, 'Town12')


if __name__ == '__main__':
    unittest.main()
