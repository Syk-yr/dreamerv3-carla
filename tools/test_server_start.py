"""Offline CARLA readiness, worker failure and collection regression tests."""
import ast
import copy
from pathlib import Path
from functools import partial
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, call

ROOT = Path(__file__).resolve().parents[1]

def definition(path, name, **namespace):
    tree = ast.parse((ROOT / path).read_text(encoding='utf-8'))
    node = next(n for n in tree.body if getattr(n, 'name', None) == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, 'exec'), namespace)
    return namespace[name]

class StartTests(unittest.TestCase):
    def test_server_order_and_no_rendering(self):
        events = []
        settings = NS(no_rendering_mode=False)
        world = NS(get_settings=lambda: settings,
                   apply_settings=lambda value: events.append(('no_render', value.no_rendering_mode)))
        client = NS(set_timeout=lambda value: None, get_server_version=lambda: '0.9.15',
                    get_world=lambda: world)
        wait = definition('envs/gym_carla_rlbirdview.py', '_wait_carla_ready',
                          carla=NS(Client=lambda host, port: client),
                          _time=NS(time=lambda: 0, sleep=lambda seconds: None))
        manager_cls = definition('envs/carla_gym/utils/server_utils.py', 'CarlaServerManager',
                                 OmegaConf=NS(to_container=copy.deepcopy),
                                 os=NS(setsid=lambda: None),
                                 subprocess=NS(Popen=lambda cmd, **kw: events.append(('launch', cmd))),
                                 time=NS(sleep=lambda seconds: None), kill_carla=lambda port: None,
                                 CARLA_FPS=20, log=Mock())
        manager = manager_cls('CarlaUE4.sh', port=30020, configs=[{'gpu': [0, 0, 0]}], quality='Low')
        # This ordering test launches mock servers and should not bind real ports.
        manager._check_ports = Mock()
        manager.start(on_ready=lambda cfg: wait(cfg['port'], no_rendering=True))
        self.assertEqual(manager._check_ports.call_count, 3)
        self.assertEqual([event[0] for event in events], ['launch', 'no_render'] * 3)
        self.assertTrue(all(event[1] for event in events if event[0] == 'no_render'))

    def test_restart_waits_for_sockets_and_replaces_only_owned_slot(self):
        slept = []
        manager_cls = definition('envs/carla_gym/utils/server_utils.py', 'CarlaServerManager',
                                 os=NS(environ={}), time=NS(monotonic=lambda: 0., sleep=slept.append))
        m = manager_cls('CarlaUE4.sh')
        m.env_configs = [{'port': 30020}, {'port': 30025}]
        m._processes = {30020: Mock(), 30025: Mock()}
        m._stop_one, m._launch = Mock(), Mock()
        m._check_ports = Mock(side_effect=[RuntimeError('unavailable'), None])
        with self.assertRaisesRegex(ValueError, 'No owned'):
            m.restart(30030)
        m._stop_one.assert_not_called()
        m.restart(30025)
        self.assertEqual(slept, [0.2])
        m._stop_one.assert_called_once_with(30025)
        m._launch.assert_called_once_with(m.env_configs[1], fallback=False)

    def test_dead_launcher_is_detected_during_readiness(self):
        check = Mock(side_effect=RuntimeError("exited with 139"))
        wait = definition('envs/gym_carla_rlbirdview.py', '_wait_carla_ready',
                          _time=NS(time=lambda: 0))
        with self.assertRaisesRegex(RuntimeError, '139'):
            wait(30020, check_running=check)
        check.assert_called_once_with(30020)

    def test_native_startup_crash_is_retried_once_only(self):
        manager_cls = definition('envs/carla_gym/utils/server_utils.py', 'CarlaServerManager',
                                 os=NS(environ={}), time=Mock(), log=Mock())
        for status, attempts in [(139, 2), (-11, 2), (127, 1), (None, 1)]:
            m = manager_cls('CarlaUE4.sh')
            m._processes[30020] = NS(poll=lambda: status, returncode=status)
            m._stop_one = Mock()
            m._launch_once = Mock(side_effect=RuntimeError('failed'))
            with self.assertRaisesRegex(RuntimeError, 'failed'):
                m._launch({'port': 30020})
            self.assertEqual(m._launch_once.call_count, attempts)
            self.assertEqual(m._stop_one.call_count, attempts - 1)

    def test_launch_fallback_is_local_to_one_server(self):
        commands = []
        manager_cls = definition('envs/carla_gym/utils/server_utils.py', 'CarlaServerManager',
                                 os=NS(environ={}), time=Mock(), CARLA_FPS=10, log=Mock(),
                                 subprocess=NS(Popen=lambda cmd, **kw: commands.append(cmd)))
        m = manager_cls('CarlaUE4.sh', extra_args='-RenderOffScreen -norenderthread')
        m._check_ports, m._on_ready = Mock(), None
        m._launch_once({'gpu': 0, 'port': 30020}, retry=True)
        m._launch_once({'gpu': 0, 'port': 30025})
        self.assertNotIn('-norenderthread', commands[0])
        self.assertIn('-RenderOffScreen', commands[0])
        self.assertIn('-norenderthread', commands[1])

    def test_timeout_does_not_block_on_recv(self):
        worker = definition('utils/parallel.py', 'ProcessPipeWorker')
        proc = worker.__new__(worker)
        proc._results, proc._pipe = {}, Mock()
        proc._pipe.poll.return_value = False
        with self.assertRaises(TimeoutError):
            proc._receive(12, timeout=90)
        proc._pipe.poll.assert_called_once_with(90)
        proc._pipe.recv.assert_not_called()

    def test_lost_step_is_never_resent(self):
        for exc in [RuntimeError("Lost connection to worker."), TimeoutError(),
                    Exception("RuntimeError: time-out of 60000ms while waiting for the simulator"),
                    BrokenPipeError()]:
            old, fresh, last, manager = Mock(), Mock(), Mock(), Mock()
            env_class = definition('envs/gym_carla_rlbirdview.py', 'CarlaTrainingEnv',
                                   Parallel=Mock(side_effect=[old, fresh, last]), partial=partial)
            env = env_class(Mock(), manager, 30025)
            if isinstance(exc, BrokenPipeError):
                old.step.side_effect = exc
            else:
                old.step.return_value.side_effect = exc
            self.assertIsNone(env.step_train([0.4, 0.1], 123)())
            old.step.assert_called_once_with([0.4, 0.1])
            fresh.step.assert_not_called()
            manager.restart.assert_called_once_with(30025, fallback=False)
            fresh.reset.return_value.return_value = {"is_first": True}
            self.assertTrue(env.reset(global_step=123)()["is_first"])
            fresh.step.return_value.side_effect = TimeoutError()
            self.assertIsNone(env.step_train([0.2, 0.0], 128)())
            last.step.assert_not_called()
            last.reset.return_value.return_value = {"is_first": True}
            env.reset(global_step=128)()
            last.step.return_value.side_effect = TimeoutError()
            with self.assertRaises(TimeoutError):
                env.step_train([0.3, 0.0], 133)()
            self.assertEqual(manager.restart.call_count, 2)

    def test_only_the_interrupted_slot_is_discarded(self):
        import numpy as np
        from collections import deque

        class Slot:
            def __init__(self, name):
                self.id = name

            def reset(self, global_step):
                self.id += 'R'
                return lambda: {'is_first': True}

            def step_train(self, action, global_step):
                if self.id == 'lostR':
                    return lambda: None
                return lambda: ({'is_first': False}, 1., False, {'sim_time': 0.1})

        resets = []
        def policy(obs, done, state, training):
            resets.append(done.tolist())
            return np.zeros((2, 2)), None

        def append(cache, key, frame):
            cache.setdefault(key, []).append(frame)

        run = definition('utils/tools.py', 'simulate', np=np, convert=lambda x: x,
                         add_to_cache=append)
        cache = {}
        args = dict(agent=policy, envs=[Slot('lost'), Slot('ok')], cache=cache,
                    directory=None, logger=NS(step=50), steps=2, reset_pool=deque())
        state = run(**args)
        self.assertEqual(state[1], 0)
        self.assertEqual(set(cache), {'okR'})
        state = run(state=state, **args)
        self.assertEqual(resets, [[True, True], [True, False]])
        self.assertEqual(state[3].tolist(), [1, 2])
        self.assertEqual({k: len(v) for k, v in cache.items()}, {'okR': 3, 'lostRR': 2})

    def test_replacement_crash_during_world_load(self):
        timeout = 'RuntimeError: time-out of 150000ms while waiting for the simulator'
        for stage in ('dispatch', 'wait', 'dead_server'):
            old, fresh, last, manager = Mock(), Mock(), Mock(), Mock()
            workers = Mock(side_effect=[old, fresh, last])
            env_class = definition('envs/gym_carla_rlbirdview.py', 'CarlaTrainingEnv',
                                   Parallel=workers, partial=partial)
            env = env_class(Mock(), manager, 32305)
            old.reset.return_value.side_effect = Exception(timeout.replace('150000', '60000'))
            if stage == 'dispatch':
                fresh.reset.side_effect = Exception(timeout)
            elif stage == 'wait':
                fresh.reset.return_value.side_effect = Exception(timeout)
            else:
                fresh.reset.return_value.side_effect = TimeoutError()
                manager.check_running.side_effect = ConnectionError('CARLA exited (status 139)')
            last.reset.return_value.return_value = {'is_first': True}
            self.assertTrue(env.reset(global_step=334030)()['is_first'])
            self.assertEqual(manager.restart.call_args_list,
                             [call(32305, fallback=False), call(32305, fallback=True)])
            fresh.close.assert_called_once_with()
            last.reset.assert_called_once_with(global_step=334030)
            last.step.return_value.return_value = ({}, 0., False, {})
            env.step_train([0.1, 0.], 334035)()
            self.assertEqual(env._restarts, 0)

    def test_slow_prepare_waits_for_the_same_request(self):
        worker, manager = Mock(), Mock()
        env_class = definition('envs/gym_carla_rlbirdview.py', 'CarlaTrainingEnv',
                               Parallel=Mock(return_value=worker), partial=partial)
        env = env_class(Mock(), manager, 32305)
        worker.prepare.return_value.side_effect = [TimeoutError(), {'town': 'Town12'}]
        self.assertEqual(env.prepare()(), {'town': 'Town12'})
        worker.prepare.assert_called_once_with(global_step=0)
        manager.check_running.assert_called_once_with(32305)
        manager.restart.assert_not_called()

    def test_reset_only_recovers_transport_errors_with_a_limit(self):
        factory = Mock()
        manager = Mock()
        old, fresh, last = Mock(), Mock(), Mock()
        env_class = definition('envs/gym_carla_rlbirdview.py', 'CarlaTrainingEnv',
                               Parallel=Mock(side_effect=[old, fresh, last]), partial=partial)
        env = env_class(factory, manager, 30025)
        timeout = 'RuntimeError: time-out of 60000ms while waiting for the simulator'
        old.reset.return_value = Mock(side_effect=Exception('invalid route'))
        with self.assertRaisesRegex(Exception, 'invalid route'):
            env.reset(global_step=42)()
        old.step.return_value = Mock(side_effect=Exception("invalid action"))
        with self.assertRaisesRegex(Exception, 'invalid action'):
            env.step_train([1, 2], 42)()
        old.step.return_value = Mock(side_effect=Exception(timeout))
        with self.assertRaisesRegex(Exception, 'time-out'):
            env.step([0, 0])()
        manager.restart.assert_not_called()
        old.reset.return_value = Mock(side_effect=Exception('spawn rejected\n' + timeout))
        fresh.reset.return_value = Mock(side_effect=Exception(timeout))
        last.reset.return_value = Mock(side_effect=Exception(timeout))
        pending = env.reset(global_step=42)
        manager.restart.assert_not_called()
        with self.assertRaisesRegex(Exception, 'time-out'):
            pending()
        self.assertEqual(manager.restart.call_count, 2)
        old.close.assert_called_once_with()
        fresh.reset.assert_called_once_with(global_step=42)


if __name__ == '__main__':
    unittest.main()
