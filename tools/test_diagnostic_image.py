"""Offline tests for sampled CARLA diagnostic images; no CARLA server required."""
import ast
import datetime
from contextlib import nullcontext
import importlib.util
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('diagnostic_image_test', ROOT / 'envs/carla_gym/utils/diagnostic_image.py')
diagnostics = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostics)
NS = types.SimpleNamespace


def fake_scene():
    location = NS(x=120.0, y=70.0, z=0.0)
    transform = NS(location=location, rotation=NS(yaw=0.0))
    actor = NS(get_transform=lambda: transform, get_velocity=lambda: NS(x=4.0, y=0.0, z=0.0))
    route = [(NS(transform=NS(location=NS(x=120.0+i, y=70.0, z=0.0))), None) for i in range(25)]
    ego = NS(vehicle=actor, route_plan=route, route_length=120.0, route_completed=30.0)
    bev = np.full((128, 128, 3), 40, dtype=np.uint8)
    bev[:, 55:75] = (75, 75, 75)
    cv2.line(bev, (64, 127), (64, 0), (180, 180, 180), 1)
    detection = {'binary_mask': np.array([1, 1, 0]),
                 'location': np.array([[10., 2., 0.], [18., -3., 0.], [0., 0., 0.]]),
                 'absolute_velocity': np.array([[2., 0., 0.], [3., 0., 0.], [0., 0., 0.]])}
    finder = NS(get_observation=lambda: detection, _max_detection_number=10, _distance_threshold=50)
    handler = NS(ego_vehicles={'hero': ego}, reward_handlers={'hero': NS(om_vehicle=finder)})
    env = NS(ev_handler=handler, task={'route_id': 12, 'scenario_type': 'StaticCutIn',
                                      'scenario_name': 'Example only'},
             carla_map='Town12', name='Bench2DriveEnv', timestamp={'step': 8})
    obs = {'hero': {'birdview': {'rendered': bev}, 'route': {'lateral_dist': [0.2]}}}
    return env, obs, NS(throttle=0.4, steer=-0.1, brake=0.0)


def load_wrapper_method(name):
    tree = ast.parse((ROOT / 'envs/gym_carla_rlbirdview.py').read_text(encoding='utf-8'))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RlBirdviewWrapper')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == name)
    module = ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[]))
    namespace = {'np': np, 'datetime': datetime,
                 'carla': NS(VehicleControl=lambda **kw: NS(**kw))}
    exec(compile(module, str(ROOT / 'envs/gym_carla_rlbirdview.py'), 'exec'), namespace)
    return namespace[name]


class DiagnosticTests(unittest.TestCase):
    def test_wrapper_disabled_does_not_initialize_diagnostic(self):
        tree = ast.parse((ROOT / 'envs/gym_carla_rlbirdview.py').read_text(encoding='utf-8'))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'RlBirdviewWrapper')
        cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '__init__']
        class FakeGymWrapper:
            def __init__(self, env):
                self.env = env
        spaces = NS(Box=lambda **kw: NS(**kw), Dict=lambda value: value)
        namespace = {'np': np, 'gym': NS(Wrapper=FakeGymWrapper, spaces=spaces),
                     'datetime': datetime, 'os': os, '__file__': str(ROOT / 'envs/gym_carla_rlbirdview.py')}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), '<wrapper>', 'exec'), namespace)
        env = NS(obs_configs={'hero': {'birdview': {'masks': False}}},
                 observation_space={'hero': {'birdview': {'rendered': object()},
                                             'speed': {'speed_xy': NS(low=np.zeros(2), high=np.ones(2))}}})
        wrapper = namespace['RlBirdviewWrapper'](env, input_states=['speed'], diagnostic_interval=0)
        self.assertIsNone(wrapper._diagnostic)
        self.assertEqual(wrapper._diagnostic_step, 0)
        with self.assertRaises(ValueError):
            namespace['RlBirdviewWrapper'](env, input_states=['speed'], diagnostic_interval=-1)

    def test_interval_images_and_process_isolation(self):
        env, obs, action = fake_scene()
        original_bev = obs['hero']['birdview']['rendered'].copy()
        original_route = [(w.transform.location.x, w.transform.location.y) for w, _ in env.ev_handler.ego_vehicles['hero'].route_plan]
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {'pixels_per_meter': 5.0, 'pixels_ev_to_bottom': 32}
            with mock.patch.object(diagnostics.os, 'getpid', return_value=111):
                image = diagnostics.DiagnosticImage(3, tmp, 'sim30020', cfg)
            with mock.patch.object(diagnostics.os, 'getpid', return_value=112):
                second = diagnostics.DiagnosticImage(3, tmp, 'sim30020', cfg)
            args = (env, 'hero', obs, action, 1.0, False, {}, 'episode/unsafe')
            self.assertIsNone(image.maybe_save(*args, 2))
            self.assertFalse(image.output_dir.exists())
            out = image.maybe_save(*args, 3)
            self.assertTrue(out.is_file())
            self.assertEqual(out.parent.name, 'episode_unsafe')
            decoded = cv2.imread(str(out))
            self.assertIsNotNone(decoded)
            self.assertGreater(np.count_nonzero(np.all(decoded == [0, 255, 255], axis=2)), 50)
            self.assertGreater(np.count_nonzero(np.all(decoded == [0, 0, 255], axis=2)), 30)
            self.assertGreater(np.count_nonzero(np.all(decoded == [255, 255, 0], axis=2)), 10)
            np.testing.assert_array_equal(obs['hero']['birdview']['rendered'], original_bev)
            self.assertEqual([(w.transform.location.x, w.transform.location.y) for w, _ in env.ev_handler.ego_vehicles['hero'].route_plan], original_route)
            self.assertEqual((action.throttle, action.steer, action.brake), (0.4, -0.1, 0.0))
            self.assertNotEqual(image.output_dir, second.output_dir)
            self.assertIsNone(diagnostics.DiagnosticImage(0, tmp, 'off', cfg).maybe_save(*args, 3))
            with mock.patch.object(diagnostics.cv2, 'imwrite', return_value=False), self.assertLogs(level='WARNING'):
                self.assertIsNone(image.maybe_save(*args, 6))
            example = os.environ.get('HR_DIAGNOSTIC_EXAMPLE')
            if example:
                cv2.putText(decoded, 'OFFLINE EXAMPLE - SYNTHETIC', (6, decoded.shape[0] - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
                self.assertTrue(cv2.imwrite(example, decoded))

    def test_wrapper_sampling_and_original_results(self):
        step = load_wrapper_method('step')
        reset = load_wrapper_method('reset')
        env, obs_ma, control = fake_scene()
        calls = []
        def env_step(a):
            calls.append(a)
            return obs_ma, {'hero': 1.5}, {'hero': False}, {'hero': {'reward_debug': {}, 'terminal_debug': {}}}
        env.step = env_step
        env.unwrapped = env
        env._reset_stage = lambda stage: nullcontext()
        env.set_task_idx = lambda idx: None
        env.num_tasks = 1
        env.reset = lambda: obs_ma
        env.ev_handler._terminal_configs = {'hero': {'kwargs': {}}}
        env.world = NS(get_snapshot=lambda: NS(timestamp=NS(frame=10, platform_timestamp=1, elapsed_seconds=1)))
        saved = []
        def wrapper(interval):
            return NS(env=env, _ev_id='hero', _acc_as_action=True, _input_states=[], _masks=False,
                      id='episode-1', _diagnostic=None if not interval else NS(maybe_save=lambda *args: saved.append(args)),
                      _diagnostic_step=0, _diagnostic_interval=interval,
                      _id_suffix='', _episode_count=0, eval_mode=False, _prepared_reset=None,
                      _render_dict={'prev_obs': {}, 'prev_im_render': np.zeros((2, 2, 3), np.uint8)},
                      process_act=lambda action, acc: control, update_pid_info=lambda obs: {},
                      process_obs=lambda obs, inputs, masks: {'is_terminal': False, 'image': obs['birdview']['rendered']},
                      update_obs=lambda obs, **kwargs: obs, ttc_from_info=lambda info: 1.0,
                      add_interaction_metrics=lambda obs, ttc_hint: obs)
        off = wrapper(0)
        expected = step(off, np.array([0.4, -0.1]))
        self.assertEqual(off._diagnostic_step, 0)
        self.assertEqual(len(saved), 0)
        on = wrapper(3)
        for i in range(7):
            if i == 2:
                reset(on)  # Two warm-up ticks must not count as policy steps.
                self.assertEqual(on._diagnostic_step, 2)
                self.assertEqual(len(saved), 0)
                self.assertIn('-ep1', on.id)
            result = step(on, np.array([0.4, -0.1]))
            self.assertEqual(result[1:3], expected[1:3])
            np.testing.assert_array_equal(result[0]['image'], expected[0]['image'])
        self.assertEqual([a[-1] for a in saved], [3, 6])
        self.assertEqual([a[-2] for a in saved], [on.id, on.id])
        self.assertEqual(sum(a['hero'] is control for a in calls), 8)


if __name__ == '__main__':
    unittest.main()
