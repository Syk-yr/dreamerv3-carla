"""Coverage, interaction, trajectory credit and paired-study invariants."""
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from discorl.check import probe_meta_xy, sample_episode
from discorl.config import settings
from discorl.control import HRTracker
from discorl.core import utils
from discorl.environment import PlannerWorker, PlannerEnv, RlBirdviewWrapper, SceneActorSpawnError
from discorl.panel import arms, build_panel, modes_for, schedule
from discorl.rollout import collect_eval, LostEpisode, UnavailableScene
from discorl.runner import evaluate, local_episode, summarize, town_schedule
from discorl.study import pin, shadow, check_row, pending, worker_cases, available_steps, run_evaluations
from discorl.traffic import movers, scenario_order, Traffic
from discorl.tests.test_learning import fixture, SmallPlanner, run_cycle


class StudyTests(unittest.TestCase):
    def test_prepare_preserves_old_manifest_and_separates_guided_controls(self):
        import json
        from discorl.study import main as run_study

        with TemporaryDirectory() as tmp:
            legacy, guided = Path(tmp) / "old", Path(tmp) / "guided"
            run_study(["prepare", "--root", str(legacy)])
            previous = json.loads((legacy / "plan.json").read_text())
            self.assertEqual(previous["steps"], 24)
            self.assertNotIn("profile", previous)
            self.assertEqual(len(previous["arms"]), 8)
            run_study(["prepare", "--root", str(legacy), "--profile", "legacy"])
            run_study(["prepare", "--root", str(guided), "--profile", "guided", "--include-aux"])
            updated = json.loads((guided / "plan.json").read_text())
            self.assertEqual((updated["steps"], updated["profile"]), (12, "guided"))
            self.assertEqual(len(updated["arms"]), 10)
            with self.assertRaisesRegex(ValueError, "manifest changed"):
                run_study(["prepare", "--root", str(legacy), "--profile", "guided"])

    def test_native_rgb_crash_is_bounded_and_never_replays_a_step(self):
        worker = object.__new__(PlannerWorker)
        worker._manager = Mock()
        worker._port = 34200
        worker._factory = Mock()
        worker._worker = Mock(return_value=Mock())
        worker._env = Mock()
        worker._restarts = 0
        lost = Exception("traceback\nRuntimeError: RGB sensor timed out waiting for frame 34\n")
        for i in range(2):
            self.assertIsNone(worker._recover("step", 42, lost)())
            self.assertEqual(worker._manager.restart.call_count, i + 1)
            worker._env.step.assert_not_called()
        with self.assertRaises(TimeoutError):
            worker._recover("step", 42, lost)
        with self.assertRaisesRegex(ValueError, "wrong pose"):
            worker._recover("step", 42, ValueError("wrong pose"))

    def test_failed_panel_spawn_is_not_an_episode(self):
        wrapper = object.__new__(PlannerEnv)
        wrapper.panel = [dict(route=130, seed=235, traffic="dense")]
        wrapper.eval_mode = True
        wrapper.seed = 1
        wrapper.base = Mock(_all_tasks=[dict(route_id=130)], _task_idx=0, task=dict(route_id=130))
        with patch.object(RlBirdviewWrapper, "reset", side_effect=SceneActorSpawnError("setup")):
            info = wrapper.reset()
            self.assertEqual(info, dict(route=130, seed=235, unavailable="SceneActorSpawnError setup"))
            worker = Mock()
            worker.reset.return_value.return_value = info
            with self.assertRaises(UnavailableScene):
                collect_eval(worker, 0, None, None, None)
            worker.step_train.assert_not_called()
            wrapper.panel = None
            wrapper.traffic = "standard"
            wrapper.base._all_tasks[0]["scenario_type"] = "DynamicObjectCrossing"
            wrapper.base.num_tasks = 1
            self.assertEqual(wrapper.reset(), dict(info, seed=wrapper.seed))
            wrapper.eval_mode = False
            wrapper.supports = 2
            wrapper.partitions = (np.array([0]), np.array([0]))
            wrapper.sampler = "uniform"
            with self.assertRaises(SceneActorSpawnError):
                wrapper.reset()

    def test_single_evaluation_keeps_fixed_route_count_and_driving_failures(self):
        with TemporaryDirectory() as d:
            _, cfg = settings(["baseline", "--episodes", "3", "--logdir", d])
            row = dict(scenario="crossing", route=7, tasks=390, outcome="completed",
                       completion=1., distance_m=100., raw_return=10., actors=1, actors_expected=1)
            skip = UnavailableScene(dict(route=8, seed=5, unavailable="SceneActorSpawnError no actor"))
            outputs = [(Mock(stats=row), []), skip,
                       (Mock(stats=dict(row, route=9, outcome="collision", completion=.2)), [])]
            with patch("discorl.runner.simulator"), patch("discorl.runner.checkpoint.identity", return_value={}), \
                    patch("discorl.runner.collect_eval", side_effect=outputs) as get:
                summary = evaluate(Mock(), cfg, baseline=True)
            self.assertEqual([call.args[1] for call in get.call_args_list], [0, 1, 2])
            self.assertEqual(summary["skipped"], [8])
            self.assertEqual(summary["scored_routes"], [7, 9])
            self.assertEqual(summary["episodes"], 2)
            self.assertEqual(summary["success"], .5)
            self.assertEqual(len(list(Path(d).rglob("unavailable.json"))), 1)
            self.assertIsNone(summarize([])["success"])

    def test_eval_discards_partial_trace(self):
        attempts = []

        def step(env, ordinal, policy, params, cfg, greedy, trace):
            attempts.append(ordinal)
            trace.append(len(attempts))
            if len(attempts) == 1:
                raise LostEpisode()
            return "finished"

        with patch("discorl.rollout.collect", side_effect=step):
            ep, trace = collect_eval(None, 4, None, None, None)
        self.assertEqual(attempts, [4, 4])
        self.assertEqual(ep, "finished")
        self.assertEqual(trace, [2])
        with patch("discorl.rollout.collect", side_effect=ValueError("wrong route")) as call:
            with self.assertRaises(ValueError):
                collect_eval(None, 4, None, None, None)
            call.assert_called_once()

    def test_traffic_requires_sustained_moving_actors_and_a_conflict(self):
        self.assertEqual(movers(12, 0, 0, 0, 0, 4, 0, 0), (False, False))
        self.assertEqual(movers(12, 0, 3, -2, 0, 4, 0, 0), (False, False))
        self.assertEqual(movers(-8, 0, 0, 2, 0, 4, 0, 0), (False, False))
        self.assertEqual(movers(12, 0, 0, -2, 0, 4, 0, 0), (True, True))
        self.assertEqual(movers(12, 0, 0, 5, 0, 4, 0, 0), (True, False))
        monitor = Traffic(Mock(get_actors=lambda: []), Mock(id=0))
        for _ in range(3):
            monitor.observe({1, 2}, set())
        self.assertFalse(monitor.stats()["multi_interaction"])
        for _ in range(2):
            monitor.observe({1, 2}, {1, 2})
        monitor.observe({1}, {1})
        self.assertFalse(monitor.stats()["multi_interaction"])
        for _ in range(3):
            monitor.observe({1, 2}, {1, 2})
        self.assertTrue(monitor.stats()["multi_interaction"])
        self.assertEqual(monitor.stats()["peak_conflict"], 2)
        self.assertEqual(monitor.stats()["multi_ticks"], 1)
        self.assertEqual(monitor.stats()["conflict_actors"], 2)

    def test_balanced_coverage_and_continuous_ordinals(self):
        _, cfg = settings([])
        visits = town_schedule(cfg)
        self.assertEqual(Counter(visits), {0: 2, 1: 5, 2: 1})
        for town in set(visits):
            ordinals = [local_episode(i, 9, visits) for i in range(18 * len(visits))
                        if visits[i // 9 % len(visits)] == town]
            self.assertEqual(ordinals, list(range(18 * visits.count(town))))
        tasks = [dict(scenario_type=name) for name in (
            ["StaticCutIn"] * 10 + ["HighwayCutIn"] * 2 + ["HardBreakRoute"] * 5 + ["Accident"])]
        order = scenario_order(tasks, range(len(tasks)), 42)
        self.assertEqual(sorted(order), list(range(len(tasks))))
        self.assertEqual(len(set(tasks[i]["scenario_type"] for i in order[:3])), 3)
        np.testing.assert_array_equal(order, scenario_order(tasks, range(len(tasks)), 42))

    def test_unused_suffix_does_not_change_controls(self):
        geometry = dict(wheelbase=2.8, max_steer_radians=1., steering_curve=[(0., 1.), (50., .5)])
        rng = np.random.RandomState(42)
        count = 0
        for _ in range(50):
            pose = np.array([12., -30., rng.uniform(-3., 3.)])
            plan = rng.randn(8, 3)
            plan[:, 0] += rng.uniform(.1, 3.)
            plan = plan.cumsum(0)
            poses = [pose + [s / 3., s / 7., .02 * s] for s in range(5)]

            def controls(points, pose=pose, poses=poses):
                t = HRTracker(.1, .5, geometry, 8.)
                t.plan(pose, points, 10.)
                values = [t.control(p, 4., 10. + s * .1) for s, p in enumerate(poses)]
                return t.used_knots, values

            n, original = controls(plan)
            if n < len(plan):
                count += 1
                modified = plan.copy()
                modified[n:, :2] = rng.rand(8 - n, 2) * 100.
                np.testing.assert_allclose(original, controls(modified)[1], atol=1e-6)
        self.assertGreater(count, 10)

    def test_masked_xy_density(self):
        policy = fixture().policy
        means = torch.randn(3, 5, 4, 3, requires_grad=True)
        selected = torch.tensor([0, 1, 2])
        executed = utils.batch_lookup(means.detach(), selected) + torch.randn(3, 4, 3) * .02
        prefix = torch.tensor([1, 3, 4])
        masked = policy.xy_log_prob(means, selected, executed, prefix)
        for i, n in enumerate(prefix):
            ref = policy.xy_log_prob(means[:, :, :n], selected, executed[:, :n])
            torch.testing.assert_close(masked[i], ref[i])
        grad, = torch.autograd.grad(masked.sum(), means)
        for i, n in enumerate(prefix):
            self.assertEqual(grad[i, :, n:].abs().sum().item(), 0.)
            self.assertGreater(grad[i, :, :n].abs().sum().item(), 0.)

    def test_black_box_prior_with_explicit_sampled_credit(self):
        class BlackBox(SmallPlanner):
            sampled_credit = True

            def forward(self, cache):
                plans = super().forward(cache)
                plans.prior = plans.prior.detach()
                return plans
        learner = fixture(planner_type=BlackBox)
        self.assertGreater(probe_meta_xy(learner, learner.policy.planner.example_cache(6)), 0.)
        for mode in ("meta", "ac", "frozen"):
            self.assertGreater(run_cycle(fixture(mode, planner_type=BlackBox))["planner_update"], 0.)

    def test_parallel_workers_keep_full_disjoint_blocks(self):
        seeds = [1002, 2003]
        panel = dict(seed=28121, cases=[dict(route=3 * i) for i in range(136)])
        plan = dict(seeds=seeds)
        with TemporaryDirectory() as d:
            expected = list(pending(Path(d), panel, plan, "trial", 136, range(68, 136)))
            assigned = set()
            for rank in range(3):
                subset = worker_cases(68, 136, rank, 3)
                self.assertTrue(assigned.isdisjoint(subset))
                assigned.update(subset)
                todo = list(pending(Path(d), panel, plan, "trial", 136, subset))
                self.assertEqual(todo, [x for x in expected if x[0] in subset])
                self.assertEqual(len(todo), 8 * len(subset))
        self.assertEqual(assigned, set(range(68, 136)))
        for options in ((68, 68, 0, 1), (0, 2, 3, 3), (0, 2, 0, 3)):
            with self.assertRaises(ValueError):
                worker_cases(*options)

    def test_skip_unspawnable_route_at_all_traffic_levels(self):
        a = dict(route=5, traffic="dense")
        b = dict(route=5, traffic="standard")
        c = dict(route=7, traffic="dense")
        steps = [(0, a, "meta"), (0, a, "base"), (1, b, "base"), (2, c, "base")]
        omitted = {}
        active = available_steps(steps, omitted)
        self.assertEqual(next(active), steps[0])
        omitted[0] = dict(case=a)
        self.assertEqual(list(active), steps[3:])
        self.assertEqual(list(available_steps(steps, omitted)), steps[3:])
        with self.assertRaisesRegex(ValueError, "one worker"):
            run_evaluations(None, {"cases": [a, b, c]}, {}, 3, None, workers=2)

    def test_optional_labels_keep_original_order(self):
        panel = dict(seed=987, cases=[dict(route=i) for i in range(3)])
        seeds = [1002, 2003]
        modes = modes_for(dict(include_aux=True))
        before = list(schedule(panel, seeds))
        extended = list(schedule(panel, seeds, modes))
        self.assertEqual(len(extended), 3 * 10)
        self.assertEqual(before, [x for x in extended if not x[-1].endswith("_aux")])
        self.assertEqual(set(arms(seeds, modes)), {k for i, _, k in extended if i == 0})

    def test_strict_panel_and_reproducible_order(self):
        _, cfg = settings(["eval"])
        xml = cfg.train_envs[0].env_configs.route_file
        p = build_panel(xml, [1, 201])
        routes = {c["route"] for c in p["cases"]}
        self.assertEqual(len(routes), len(p["cases"]))
        self.assertFalse({1, 201} & routes)
        visits = list(schedule(p, [1002, 2003]))
        self.assertEqual(visits, list(schedule(p, [1002, 2003])))
        self.assertEqual(Counter(v[2] for v in visits), {k: len(routes) for k in arms([1002, 2003])})
        for case in p["cases"]:
            if case["traffic"] == "dense":
                self.assertTrue(case["family"] != "none")
        with TemporaryDirectory() as d:
            manifest = Path(d) / "run.json"
            self.assertEqual(pin(manifest, p), pin(manifest, p))
            with self.assertRaisesRegex(ValueError, "changed"):
                pin(manifest, dict(p, seed=2026))
        case = p["cases"][0]
        row = dict(case, town="Town13", actual=0, requested=0, actors=1, actors_expected=1,
                   ticks=2, start_frame=1, end_frame=3, outcome="collision", sampled_xy_noise=0.)
        check_row(row, case)
        for change in [dict(route=201), dict(actors=0), dict(actual=1), dict(seed=0),
                       dict(sampled_xy_noise=.01), dict(outcome="running")]:
            with self.assertRaises(RuntimeError):
                check_row(dict(row, **change), case)

    def test_shadow_pair_contrasts_reuse_observations_and_preserve_outputs(self):
        policy = fixture().policy
        base = {k: x.detach().clone() for k, x in policy.parameters_for_update().items()}
        ep = sample_episode(policy, base, policy.planner.example_cache(19), 0)
        ep.actions = ep.behavior.argmax(-1)
        ep.sampled = utils.batch_lookup(ep.means, ep.actions)
        modified = {k: x.clone() for k, x in base.items()}
        modified["planner.generator.bias"][::3] += .25
        arms = dict(base=base, fixed=base, tuned=modified, copy=modified)
        original = shadow(policy, ep, arms)
        extra = shadow(policy, ep, arms, dict(tuned="fixed", copy="tuned"))
        for label, values in original.items():
            for k, v in values.items():
                self.assertEqual(extra[label][k], v)
        self.assertEqual(extra["copy"]["pair_switch"], 0.)
        self.assertEqual(extra["copy"]["pair_selected_xy_m"], 0.)
        self.assertAlmostEqual(extra["tuned"]["pair_same_slot_xy_m"], .25, places=5)
        self.assertEqual(extra["tuned"]["pair_reference"], "fixed")
        with self.assertRaises(ValueError):
            shadow(policy, ep, arms, dict(tuned="missing"))

    def test_shadow_is_non_mutating_and_uses_the_same_pose(self):
        policy = fixture().policy
        base = {k: x.detach().clone() for k, x in policy.parameters_for_update().items()}
        episode = sample_episode(policy, base, policy.planner.example_cache(18), 0)
        episode.actions = episode.behavior.argmax(-1)
        episode.sampled = utils.batch_lookup(episode.means, episode.actions)
        modified = {k: x.clone() for k, x in base.items()}
        modified["planner.generator.bias"][::3] += .25
        out = shadow(policy, episode, dict(base=base, repeat=base, modified=modified))
        self.assertNotIn("repeat", out)
        self.assertAlmostEqual(out["base"]["selected_xy_m"], 0., places=5)
        self.assertAlmostEqual(out["modified"]["same_slot_xy_m"], .25, places=5)
        for k, x in policy.parameters_for_update().items():
            torch.testing.assert_close(x, base[k], rtol=0, atol=0)
