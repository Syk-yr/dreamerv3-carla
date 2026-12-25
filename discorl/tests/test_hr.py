"""Offline HR integration checks with the installed HR packages, no simulator."""
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from discorl.checkpoint import training_directory
from discorl.config import ROOT, settings
from discorl.planner import build_planner
from discorl.runner import summarize
from discorl.control import HRTracker, B2DTracker
from discorl.environment import PlannerEnv, RlBirdviewWrapper, evaluation_order, release_server
from discorl.routes import road_groups, split_tasks
from discorl.audit_routes import matching_routes
from agent.world4scorer.adapter import navigation_command, route_features


class HRTests(unittest.TestCase):
    def test_inherit_hr_and_separate_splits(self):
        _, cfg = settings(["--configs", "b2d", "--steps", "3"])
        _, val = settings(["eval", "--episodes", "0"])
        self.assertEqual(cfg.steps, 3)
        self.assertEqual(cfg.actors.hero.reward.entry_point, "reward.valeo_action:ValeoAction")
        self.assertEqual(cfg.actors.hero.terminal.entry_point, "terminal.valeo:Valeo")
        self.assertEqual(cfg.port, 34200)
        self.assertFalse(cfg.no_rendering)
        self.assertFalse(cfg.kill_running)
        self.assertNotIn("Town13", cfg.towns)
        self.assertEqual(list(val.towns), ["Town13"])
        self.assertFalse(cfg.actors.hero.terminal.kwargs.eval_mode)
        self.assertTrue(val.actors.hero.terminal.kwargs.eval_mode)
        self.assertEqual(len(val.train_envs), 1)
        self.assertTrue(val.train_envs[0].env_configs.route_file.endswith("/eval.xml"))
        self.assertEqual(len(cfg.agent.world4scorer.obs_configs), 4)
        with self.assertRaisesRegex(ValueError, "Training towns"):
            settings(["towns=[Town13]"])
        with self.assertRaises(ValueError):
            settings(["no_rendering=true"])

    def test_planner_switch_uses_its_own_config(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            copytree(ROOT / "configs", root / "configs")
            (root / "envs").symlink_to(ROOT / "envs", target_is_directory=True)
            (root / "configs/agent/small.yaml").write_text(
                "# @package agent.small\n"
                "entry_point: discorl.tests.test_learning:SmallPlanner\n"
                "kwargs: {}\nobs_configs: {}\n", encoding="utf-8")
            with patch("discorl.config.ROOT", root):
                _, cfg = settings(["planner=small", "device=cpu"])
            planner = build_planner(cfg.agent.small, cfg.device)
            self.assertEqual((planner.modes, planner.horizon), (5, 4))
            self.assertEqual(cfg.actors.hero.agent, "small")
            self.assertEqual(list(cfg.agent), ["small"])
            self.assertIn("/small/meta", cfg.logdir)

    def test_wait_for_owned_unreal_sockets(self):
        manager = Mock(env_configs=[dict(port=34000)])
        manager._check_ports.side_effect = [RuntimeError("busy"), RuntimeError("busy"), None]
        with patch("discorl.environment.stop_carla_servers") as stop, \
                patch("discorl.environment.time.sleep") as delay:
            release_server(manager)
        stop.assert_called_once_with(manager.env_configs)
        self.assertEqual(delay.call_count, 2)
        self.assertEqual(manager._check_ports.call_count, 3)
        manager._check_ports.assert_called_with(34000)

    def test_exclusive_logdir(self):
        with TemporaryDirectory() as d:
            _, cfg = settings(["--logdir", d])
            marker = Path(d) / "latest.pt"
            marker.write_bytes(b"dreamer")
            with self.assertRaisesRegex(RuntimeError, "dedicated"):
                with training_directory(cfg):
                    pass
            self.assertEqual(marker.read_bytes(), b"dreamer")

    def test_evaluation_keeps_outcomes_and_distance(self):
        row = dict(outcome="timeout", completion=.1, raw_return=10., distance_m=0.,
                   actors=1, actors_expected=1)
        self.assertIsNone(summarize([row])["collisions_per_100km"])
        out = summarize([row, dict(row, outcome="collision", distance_m=100., actors=0),
                         dict(row, outcome="completed", distance_m=150.)])
        self.assertAlmostEqual(out["success"], 1. / 3)
        self.assertEqual(out["outcomes"]["timeout"], 1)
        self.assertEqual(out["collisions_per_100km"], 400.)
        self.assertEqual(out["actor_shortfalls"], 1)

    def test_route_grouping_and_eval_coverage(self):
        tasks = [dict(route_id=i // 2, scenario_type=str(i // 10)) for i in range(40)]
        support, query = split_tasks(tasks, 7)
        ids = lambda indices: {tasks[i]["route_id"] for i in indices}
        self.assertFalse(ids(support) & ids(query))
        self.assertEqual(sorted(support + query), list(range(len(tasks))))
        order = evaluation_order(tasks, 7)
        self.assertEqual(order, evaluation_order(tasks, 7))
        self.assertEqual(sorted(order), list(range(len(tasks))))
        self.assertEqual(len({tasks[i]["scenario_type"] for i in order[:4]}), 4)

    def test_group_transitive_road_matches(self):
        x = np.arange(31.)
        line = np.stack([x, np.zeros_like(x)], axis=1)
        tracks = {1: line, 2: line + [0., 2.], 3: line + [0., 4.],
                  4: line[::-1], 5: line[:, ::-1], 6: line[:10]}
        self.assertEqual(road_groups(tracks), [[1, 2, 3], [4], [5], [6]])
        self.assertEqual(matching_routes([line], tracks), [1, 2])
        tasks = [dict(route_id=k) for k in tracks]
        for seed in range(6):
            support, query = split_tasks(tasks, seed, tracks)
            self.assertTrue(support and query)
            self.assertFalse(matching_routes([tracks[i+1] for i in support],
                                             {i+1: tracks[i+1] for i in query}))
        with self.assertRaisesRegex(ValueError, "share road sections"):
            split_tasks(tasks[:3], 1, tracks)

    def test_partial_macro_action_and_true_terminal(self):
        for terminal in (False, True):
            tracker = B2DTracker(.1, .5)
            wrapper = object.__new__(PlannerEnv)
            wrapper.monitor = Mock()
            wrapper.ticks, wrapper.dt, wrapper.gamma, wrapper.tracker = 5, .1, .9, tracker
            frames = iter([dict(pose=np.zeros(3), speed=0., time=.1 * i, frame=i)
                           for i in range(4)])
            wrapper._kinematics = lambda frames=frames: next(frames)
            wrapper._frame = lambda x: x
            def tick(i, terminal=terminal):
                last = i == 3
                debug = dict(is_terminal=last and terminal, outcome="running" if not last else
                             ("collision" if terminal else "timeout"), end_info={"route_completion_ratio": .4})
                return i, float(i), last, dict(reward_debug=dict(ttc=3., reward_time=float(i)),
                                              terminal_debug=debug, timeout=last and not terminal)
            with patch.object(RlBirdviewWrapper, "step", side_effect=[tick(i) for i in (1, 2, 3)]):
                obs, reward, done, info = wrapper.step(np.zeros((8, 3)))
            self.assertEqual(obs, 3)
            self.assertTrue(done)
            self.assertAlmostEqual(reward, 1. + .9 * 2 + .81 * 3)
            self.assertEqual(info["ticks"], 3)
            self.assertEqual(info["terminal"], terminal)
            self.assertEqual(info["timeout"], not terminal)
            self.assertEqual(info["raw"], 6.)

    def test_control_timing_sign_and_stops(self):
        geometry = dict(wheelbase=2.8, max_steer_radians=1., steering_curve=[(0., 1.), (50., .5)])
        pose = np.array([12., -30., 1.2])
        for tracker in (HRTracker(.1, .5, geometry, 8.), B2DTracker(.1, .5)):
            for i, dx in enumerate([0., 1.5]):
                plan = np.tile([dx, dx * .2, 0.], (8, 1)).cumsum(0)
                tracker.plan(pose, plan, 10. + i)
                throttle, steer, brake = tracker.control(pose, 0., 10. + i)
                if i:
                    self.assertGreater(throttle, 0)
                    self.assertLess(steer, 0)
                    self.assertEqual(brake, 0)
                else:
                    self.assertEqual(brake, 1)
                    self.assertEqual(throttle, 0)
        delayed = np.zeros((8, 3))
        delayed[:, 0] = [-.18, -.05, -.12, .06, .97, 2.38, 4.50, 7.13]
        tracker = HRTracker(.1, .5, geometry, 8.)
        tracker.plan(pose, delayed, 0.)
        self.assertGreater(tracker.control(pose, 0., 0.)[0], 0.)

    def test_navigation_uses_only_route_geometry(self):
        local = np.array([[0., 0.], [5., 0.], [10., 0.], [13., 2.], [14., 6.], [14., 12.]])
        arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(local, axis=0), axis=1))]
        flags = np.array([False, False, True, True, True, False])
        options = np.full(len(local), 4)
        self.assertEqual(navigation_command(local, arc, options, flags), 0)
        self.assertEqual(navigation_command(local * [1, -1], arc, options, flags), 1)
        self.assertEqual(navigation_command(local, arc, options, flags & False), 3)
        options[1] = 2
        self.assertEqual(navigation_command(local, arc, options, flags), 1)

    def test_route_status_lateral_sign_and_goal(self):
        for length in (9., 35.):
            frame = dict(pose=(5., 10., np.pi / 2), velocity=[-1., 3.], acceleration=[2., 1.],
                         route=[[5., 10. + x, 4] for x in np.arange(0., length + 1)])
            status, points, mask = route_features(frame)
            self.assertEqual(tuple(status.shape), (13,))
            torch.testing.assert_close(status[3:7], torch.tensor([3., 1., 1., -2.]))
            torch.testing.assert_close(status[-2:], torch.tensor([min(length, 20.), 0.]))
            self.assertGreater(mask.sum(), 1)
            self.assertLessEqual(points[mask][-1, 0], 30.)
