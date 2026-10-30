"""Offline regression checks, using real HDF5 and PyTorch but no CARLA server.

Run: python tools/test_carla_memory.py
"""

import ast
import copy
from contextlib import contextmanager
import time
import gc
import importlib.util
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch
import weakref

import h5py
import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parents[1]
BEV = 'envs/carla_gym/core/obs_manager/birdview/'


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


maps = module('tested_map_cache', BEV + 'map_cache.py')
warp = module('tested_warp', BEV + 'warp_utils.py')


def source_definition(path, name, **namespace):
    nodes = ast.parse((ROOT / path).read_text(encoding='utf-8')).body
    node = next(n for n in nodes if getattr(n, 'name', None) == name)
    node.decorator_list = []
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), namespace)
    return namespace[name]


class MapTests(unittest.TestCase):
    def setUp(self):
        maps._open_map.cache_clear()
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.opened = []

    def tearDown(self):
        for data in self.opened:
            data['_file'].close()
        self.opened.clear()
        maps._open_map.cache_clear()
        self.temp.cleanup()

    def make_map(self, name, shape=(33000, 256), value=1):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(path, 'w', libver='latest') as hf:
            hf.attrs['pixels_per_meter'] = 5.0
            hf.attrs['world_offset_in_meters'] = [1.0, -2.0]
            for layer in maps.LAYERS:
                data = hf.create_dataset(layer, shape=shape, dtype='u1',
                                         chunks=(128, 128), compression='gzip')
                data[100:230, 40:150] = value
        return path

    def load(self, path):
        data = maps.load_map_data(path, 5.0)
        self.opened.append(data)
        return data

    def test_bounded_lazy_cache_and_lifetime(self):
        # Three logical masks exceed 12 GiB, but no full-size allocation occurs.
        path = self.make_map('Town13.h5', shape=(66331, 66331))
        data = self.load(path)
        self.assertIs(data, self.load(path))
        self.assertIsInstance(data['road'], h5py.Dataset)
        self.assertEqual(data['road'].id.get_access_plist().get_chunk_cache()[1],
                         maps.CHUNK_CACHE_BYTES)
        with self.assertRaisesRegex(ValueError, 'pixels_per_meter'):
            maps.load_map_data(path, 8.0)
        other = self.load(self.make_map('different/Town13.h5', value=2))
        self.assertEqual(int(other['road'][110, 50]), 2)
        for i in range(5):
            self.load(self.make_map(f'Town{i}.h5'))
        self.assertEqual(maps._open_map.cache_info().currsize, 4)
        # Eviction must not invalidate datasets held by a live observation manager.
        self.assertEqual(int(data['road'][110, 50]), 1)

    def test_large_map_warp_matches_previous_array_path(self):
        data = self.load(self.make_map('Town12.h5'))
        source = data['road']
        array = source[:]
        for angle in (0, 35, -72):
            theta = np.deg2rad(angle)
            rotation = np.array([[np.cos(theta), -np.sin(theta)],
                                 [np.sin(theta), np.cos(theta)]])
            for center in ((128, 128), (5, 190), (256, 128), (-500, -500)):
                matrix = np.column_stack((rotation, [64, 64] - rotation @ center))
                np.testing.assert_array_equal(warp.warp_map_mask(source, matrix, 128),
                                              warp.warp_map_mask(array, matrix, 128))

    def test_small_dataset_is_sliced_and_not_passed_to_opencv(self):
        data = self.load(self.make_map('Town03.h5', shape=(512, 512)))
        slices = []

        class TrackedSource:
            shape = data['road'].shape

            def __getitem__(self, index):
                slices.append(index)
                return data['road'][index]

        transform = np.array([[1., 0., -64.], [0., 1., -64.]])
        result = warp.warp_map_mask(TrackedSource(), transform, 128)
        np.testing.assert_array_equal(result, data['road'][64:192, 64:192].astype(bool))
        self.assertEqual(len(slices), 1)
        self.assertLessEqual(slices[0][0].stop - slices[0][0].start, 140)


class StartupTests(unittest.TestCase):
    wrapper_path = 'envs/gym_carla_rlbirdview.py'

    def test_rendering_configuration_and_camera_guard(self):
        resolve = source_definition(self.wrapper_path, '_no_rendering_from_cfg')
        bev = {'hero': {'image': {'module': 'birdview.chauffeurnet'}}}
        camera = {'hero': {'image': {'module': 'camera.rgb'}}}
        self.assertTrue(resolve({'no_rendering': True}, bev))
        self.assertFalse(resolve({'no_rendering': False}, camera))
        with self.assertRaises(ValueError):
            resolve({'no_rendering': True}, camera)
        with self.assertRaises(ValueError):
            resolve({'no_rendering': 'false'}, bev)
        cfg = yaml.safe_load((ROOT / 'configs/train_dreamer.yaml').read_text(encoding='utf-8'))
        self.assertIs(cfg['no_rendering'], True)
        self.assertEqual(cfg['carla_quality'], 'Low')

    def test_factory_passes_rendering_mode_and_server_quality(self):
        resolve = source_definition(self.wrapper_path, '_no_rendering_from_cfg')

        class Config(dict):
            __getattr__ = dict.__getitem__

        cfg = Config(ev_id='hero', seed=1, no_rendering=True,
                     actors={'hero': NS(agent='dreamer', reward={}, terminal={})},
                     agent={'dreamer': {'obs_configs': {'birdview': {'module': 'birdview.chauffeurnet'}},
                                        'env_wrapper': {'entry_point': 'wrapper', 'kwargs': {}}}})
        make = Mock(return_value=NS())
        factory = source_definition(self.wrapper_path, 'make_env_fn',
                                    OmegaConf=NS(to_container=lambda x, **kw: copy.deepcopy(x)),
                                    _no_rendering_from_cfg=resolve, gym=NS(make=make),
                                    config_utils=NS(load_entry_point=lambda _: lambda env, **kw: env))
        for port, town in ((30020, 'Town12'), (30025, 'Town13'), (30030, 'Town15')):
            env = factory(cfg, {'env_id': 'Bench2Drive-v0', 'port': port,
                                'env_configs': {'carla_map': town}}, evaluation=True)()
            self.assertIs(make.call_args.kwargs['no_rendering'], True)
            self.assertEqual(make.call_args.kwargs['port'], port)
            self.assertEqual(make.call_args.kwargs['carla_map'], town)
            self.assertTrue(env.eval_mode)

        popen = Mock()
        manager_cls = source_definition('envs/carla_gym/utils/server_utils.py', 'CarlaServerManager',
                                        OmegaConf=NS(to_container=copy.deepcopy),
                                        os=NS(setsid=lambda: None), subprocess=NS(Popen=popen),
                                        time=NS(sleep=lambda _: None), kill_carla=lambda _: None,
                                        CARLA_FPS=20, log=Mock())
        manager = manager_cls('/carla/CarlaUE4.sh', port=30020,
                              configs=[{'gpu': [0, 0, 0]}], quality='Low')
        manager.start()
        self.assertEqual(popen.call_count, 3)
        for call, port in zip(popen.call_args_list, (30020, 30025, 30030)):
            self.assertIn('-quality-level=Low', call.args[0])
            self.assertIn(f'-carla-rpc-port={port}', call.args[0])

    def test_scene_preparation_waits_for_every_worker_and_reuses_reset(self):
        prepare_envs = source_definition(self.wrapper_path, 'prepare_carla_envs')
        events = []

        def future(index):
            events.append(('submit', index))
            return lambda: events.append(('ready', index))

        prepare_envs([NS(prepare=lambda i=i: future(i)) for i in range(3)])
        self.assertEqual(events, [(kind, i) for i in range(3) for kind in ('submit', 'ready')])
        wrapper = source_definition(self.wrapper_path, 'RlBirdviewWrapper', gym=NS(Wrapper=object))
        obj = object.__new__(wrapper)
        obj._prepared_reset = None
        obj._id_suffix = '-sim30020'
        obj.env = NS(unwrapped=NS(carla_map='Town12'))
        observation = {'is_first': True, 'image': np.ones((2, 2, 3), np.uint8)}
        obj.reset = Mock(return_value=observation)
        obj.prepare()
        obj.prepare()
        obj.reset.assert_called_once()
        self.assertIs(wrapper.reset(obj), observation)
        self.assertIsNone(obj._prepared_reset)

    def test_no_rendering_is_set_before_loading_world(self):
        events = []
        old_world, new_world = Mock(), Mock()
        old_world.get_settings.return_value = NS(synchronous_mode=True, no_rendering_mode=False)
        old_world.apply_settings.side_effect = lambda s: events.append(('settings', s.no_rendering_mode))
        client = Mock()
        client.get_world.return_value = old_world
        client.load_world.side_effect = lambda *a, **k: events.append(('load', k)) or new_world
        cls = source_definition('envs/carla_gym/carla_multi_agent_env.py', 'CarlaMultiAgentEnv',
                                gym=NS(Env=object), carla=NS(Client=lambda *a: client),
                                TrafficLightHandler=Mock(), contextmanager=contextmanager, time=time)
        env = object.__new__(cls)
        env._seed = 1
        env.set_sync_mode = Mock()
        env.set_no_rendering_mode = Mock()
        env._init_client('Town12', 'localhost', 30020, no_rendering=True)
        self.assertEqual(events, [('settings', True), ('load', {'reset_settings': False})])
        env.set_no_rendering_mode.assert_called_once_with(new_world, True)

    def test_cpu_checkpoint_copy_is_released_for_train_and_eval(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'weights.pt'
            expected = torch.nn.Linear(4, 2)
            torch.save(expected.state_dict(), path)
            for entry in ('dreamer.py', 'dreamer_test.py'):
                agent = torch.nn.Linear(4, 2)
                agent._step = 10
                tree = ast.parse((ROOT / entry).read_text(encoding='utf-8'))
                block = next(n for n in ast.walk(tree) if isinstance(n, ast.If)
                             and ast.unparse(n.test) == 'checkpoint_path.exists()')
                references = []
                real_load = torch.load

                def load(*args, **kwargs):
                    self.assertEqual(kwargs['map_location'], 'cpu')
                    state = real_load(*args, **kwargs)
                    references.extend(weakref.ref(tensor) for tensor in state.values())
                    return state

                namespace = dict(torch=torch, checkpoint_path=path, agent=agent, config=NS(device='cuda:0'))
                with patch.object(torch, 'load', load):
                    exec(compile(ast.Module(body=[block], type_ignores=[]), entry, 'exec'), namespace)
                gc.collect()
                self.assertNotIn('checkpoint', namespace)
                self.assertTrue(all(ref() is None for ref in references))
                for name, tensor in agent.state_dict().items():
                    torch.testing.assert_close(tensor, expected.state_dict()[name])


if __name__ == '__main__':
    unittest.main()
