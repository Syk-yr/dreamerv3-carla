"""Offline contract tests for bounded Bench2Drive scene-spawn retries.

Run from any directory: python tools/test_scene_spawn_retry.py
The suite executes the actual reset method with a fake CARLA base environment;
no CARLA server, Gym, NumPy, or vehicle blueprint is required.
"""

import ast
import logging
import random
from pathlib import Path
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[1]
ENV_PATH = ROOT / 'envs/carla_gym/envs/suites/bench2drive_env.py'


class SceneActorSpawnError(RuntimeError):
    pass


class EgoVehicleSpawnError(RuntimeError):
    pass


class FakeCarlaMultiAgentEnv:
    """The real parent owns cleanup after failed scene creation."""

    def __init__(self, outcomes, *, count=8, evaluation=False, terminal_eval=False, shuffle=False):
        self._all_tasks = [{'route_id': i, 'scenario_type': f'scene{i}'} for i in range(count)]
        self._task_idx = 0
        self._task = self._all_tasks[0].copy()
        self._evaluation = evaluation
        self._shuffle_task = shuffle
        self._rng = random.Random(42)
        self._ev_handler = SimpleNamespace(_terminal_configs={
            'hero': {'kwargs': {'eval_mode': terminal_eval}}
        })
        self._cfg = SimpleNamespace(scene_spawn_max_attempts=5)
        self._port = 30020
        self.carla_map = 'Town12'
        self.outcomes = iter(outcomes)
        self.attempts = []
        self.cleanups = []

    @property
    def num_tasks(self):
        return len(self._all_tasks)

    def set_task_idx(self, index):
        self._task_idx = int(index)
        self._task = self._all_tasks[self._task_idx].copy()
        self._shuffle_task = False

    def clean(self):
        self.cleanups.append(self._task_idx)

    def reset(self):
        if self._shuffle_task:
            # Model the parent's fresh-task selection; retries must freeze it.
            self._task_idx = min(3, self.num_tasks - 1)
            self._task = self._all_tasks[self._task_idx].copy()
        self.clean()  # Parent's initial cleanup before scene setup.
        self.attempts.append(self._task_idx)
        outcome = next(self.outcomes)
        if isinstance(outcome, BaseException):
            self.clean()  # Parent's exception handler rolls back partial actors.
            raise outcome
        return outcome


def load_reset_class():
    tree = ast.parse(ENV_PATH.read_text(encoding='utf-8'), filename=str(ENV_PATH))
    cls = next(node for node in tree.body
               if isinstance(node, ast.ClassDef) and node.name == 'Bench2DriveEnv')
    reset = next(node for node in cls.body
                 if isinstance(node, ast.FunctionDef) and node.name == 'reset')
    cls.body = [reset]
    cls.decorator_list = []
    tree = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
    namespace = {'CarlaMultiAgentEnv': FakeCarlaMultiAgentEnv,
                 'SceneActorSpawnError': SceneActorSpawnError,
                 'EgoVehicleSpawnError': EgoVehicleSpawnError,
                 'random': random, 'logging': logging,
                 'logger': logging.getLogger('test_scene_spawn_retry')}
    exec(compile(tree, str(ENV_PATH), 'exec'), namespace)
    return namespace['Bench2DriveEnv']


class RetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env_class = load_reset_class()

    def environment(self, outcomes, **kwargs):
        env = self.env_class.__new__(self.env_class)
        FakeCarlaMultiAgentEnv.__init__(env, outcomes, **kwargs)
        return env

    def test_first_failure_retries_original_task_and_reuses_parent_cleanup(self):
        expected = {'hero': {'image': 'real first observation'}}
        env = self.environment([SceneActorSpawnError('spawn rejected'), expected])
        self.assertIs(env.reset(), expected)
        self.assertEqual(env.attempts, [0, 0])
        self.assertEqual(len(env.cleanups), 3)
        self.assertFalse(env._shuffle_task)

    def test_training_tries_distinct_tasks_after_original_retry_with_bounded_attempts(self):
        failures = [SceneActorSpawnError(str(i)) for i in range(4)]
        expected = {'ready': True}
        for shuffle in (False, True):
            with self.subTest(shuffle=shuffle):
                env = self.environment(failures + [expected], shuffle=shuffle)
                self.assertIs(env.reset(), expected)
                self.assertEqual(len(env.attempts), 5)
                first = 3 if shuffle else 0
                self.assertEqual(env.attempts[:2], [first, first])
                self.assertEqual(len(set(env.attempts[1:])), 4)
                self.assertEqual(len(env.cleanups), 9)
                self.assertEqual(env._shuffle_task, shuffle)

    def test_exhaustion_is_bounded_and_does_not_return_partial_observation(self):
        env = self.environment([SceneActorSpawnError('occupied') for _ in range(7)])
        with self.assertRaises(SceneActorSpawnError):
            env.reset()
        self.assertEqual(len(env.attempts), 5)
        self.assertEqual(env.attempts[:2], [0, 0])
        self.assertEqual(len(set(env.attempts[1:])), 4)
        self.assertEqual(len(env.cleanups), 10)

    def test_evaluation_never_switches_task_for_either_eval_flag(self):
        expected = {'ready': True}
        for flags in ({'evaluation': True}, {'terminal_eval': True}):
            with self.subTest(flags=flags):
                env = self.environment([SceneActorSpawnError('blocked'),
                                        SceneActorSpawnError('blocked'), expected], **flags)
                self.assertIs(env.reset(), expected)
                self.assertEqual(env.attempts, [0, 0, 0])
                self.assertEqual(len(env.cleanups), 5)

    def test_ego_retry_preserves_warmup_and_evaluation_routes(self):
        rejected = EgoVehicleSpawnError('spawn rejected')
        env = self.environment([rejected, {'ready': True}])
        self.assertEqual(env.reset(), {'ready': True})
        self.assertEqual(env.attempts, [0, 0])
        env = self.environment([rejected, rejected, {'ready': True}])
        env._warmup, env._warmup_tasks = True, [0, 6]
        self.assertEqual(env.reset(), {'ready': True})
        self.assertEqual(env.attempts, [0, 0, 6])
        for flag in ('evaluation', 'terminal_eval'):
            env = self.environment([rejected] * 5, **{flag: True})
            with self.assertRaises(EgoVehicleSpawnError):
                env.reset()
            self.assertEqual(env.attempts, [0] * 5)

    def test_unexpected_error_is_not_retried(self):
        failure = RuntimeError('CARLA connection lost')
        env = self.environment([failure, {'must_not_be_returned': True}])
        with self.assertRaisesRegex(RuntimeError, 'connection lost'):
            env.reset()
        self.assertEqual(env.attempts, [0])
        self.assertEqual(len(env.cleanups), 2)


if __name__ == '__main__':
    unittest.main()
