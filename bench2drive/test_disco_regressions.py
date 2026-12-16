"""Regression tests for the closed-loop changes. Run with the plan environment and disco_env.sh."""
from concurrent.futures import Future, ThreadPoolExecutor
import queue
import threading
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET

import numpy as np
import torch

import disco_runner
from disco_metrics import read_records, select_best, summarize
from disco_rl.value_fns import value_utils
from disco_multi_env_server import CentralDiscoWorld4ScorerServer, check_resume
from disco_runner import MANIFEST, REPO, prepare_epoch, validate_shards, validate_suite
from drivable import validate_rasters
from test_w4s_disco_pipeline import _make_dummy_step
from disco_w4s_learner import (
    CausalLookaheadRolloutBuffer, MultiEnvCausalBufferPool, bounded_q_bonus,
    compute_multi_skill_driving_reward,
)
from world4scorer_agent import previous_plan_ego, world_plan
from world4scorer_disco_agent import World4ScorerDiscoAgent


def dummy(i, blocked=False, distance=1.0):
    s = _make_dummy_step(i * distance, 0, np.zeros(64, dtype=np.float32), is_first_step=i == 0)
    s.update(progress_blocked=blocked, decision_frame=i)
    return s


class BufferTest(unittest.TestCase):
    def test_exact_coverage(self):
        for length in (1, 5, 15, 16, 17, 23, 24, 25, 31, 32, 33, 49, 64, 81):
            buf = CausalLookaheadRolloutBuffer(unroll_length=16)
            for t in range(length):
                buf.push_step(dummy(t))
            buf.finish_episode()
            valid = [s for seg in buf.segments for s in seg[:-1] if s["is_valid_transition"]]
            self.assertEqual([r["decision_frame"] for r in valid], list(range(length)))
            self.assertEqual([s["decision_frame"] for s in valid if s["is_terminal"]], [length-1])

    def test_progress_mask(self):
        for blocked, dist, expected in [(None, 1., True), (4, 1., False), (None, 0., False), (None, .5, False)]:
            buf = CausalLookaheadRolloutBuffer()
            for t in range(9):
                buf.push_step(dummy(t, t == blocked, dist))
            buf.finish_episode()
            batch = buf.sample_rollout_batch(1, torch.device("cpu"))
            self.assertEqual(batch["progress_valid"][0, 0].item(), expected)
            self.assertFalse(batch["progress_valid"][1:].any())
            self.assertNotIn("route_ref_traj", batch)

    def test_fresh_slot_and_no_duplicates(self):
        pool = MultiEnvCausalBufferPool(num_envs=2, unroll_length=4)
        for e in range(2):
            for i in range(10):
                pool.push_step(e, dummy(i))
            pool.finish_episode(e)
        for idx in (-2, -1):
            selected = pool.choose_segments(4, 1, idx)
            self.assertIs(selected[0], pool.get_env_buffer(1).segments[idx])
            self.assertEqual(len({id(s) for s in selected}), len(selected))

    def test_stale_worker_cannot_dominate_replay(self):
        pool = MultiEnvCausalBufferPool(num_envs=2, unroll_length=4)
        for e in range(2):
            for i in range(10):
                pool.push_step(e, dict(dummy(i), policy_version=e * 40))
            pool.finish_episode(e)
        selected = pool.choose_segments(4, 1, min_policy_version=16)
        self.assertEqual([s[0]["env_id"] for s in selected], [1, 1, 1])
        self.assertEqual(len(pool.choose_segments(4, 1, min_policy_version=50)), 1)

    def test_live_center_and_static_obstacles(self):
        import carla
        from b2d_metric_labels import label_candidates
        from world4scorer_disco_agent import CarlaDataProvider

        def prop(aid, x, y, z):
            return SimpleNamespace(id=aid, is_alive=True, type_id="static.prop.trafficwarning",
                bounding_box=carla.BoundingBox(carla.Location(x=.1, z=1.7), carla.Vector3D(1.45, 1.15, 1.8)),
                get_transform=lambda: carla.Transform(carla.Location(x=x, y=y, z=z), carla.Rotation(yaw=-90.)))

        actors = Mock()
        props = [prop(1, 3.9, 1.3, 0.), prop(2, 3., 0., -200.), prop(3, 3., 0., 10.)]
        actors.filter.side_effect = lambda pattern: props if pattern == "static.prop.*" else []
        agent = World4ScorerDiscoAgent.__new__(World4ScorerDiscoAgent)
        agent.hero_actor = SimpleNamespace(id=100, get_location=lambda: carla.Location())
        world = SimpleNamespace(get_actors=lambda: actors)
        with patch.object(CarlaDataProvider, "get_world", return_value=world):
            nearby = agent._query_world_actors(np.zeros(3))
        self.assertEqual([a["id"] for a in nearby], [1])
        np.testing.assert_allclose(nearby[0]["pose"], (3.9, -1.2, np.pi/2), atol=1e-5)
        self.assertTrue(nearby[0]["static"])
        boxes = torch.zeros(1,9,24,5)
        boxes[0,:,0] = torch.tensor([3.9, -1.2, np.pi/2, 1.45, 1.15])
        mask = torch.zeros(1,9,24,dtype=torch.bool)
        mask[:,:,0] = True
        paths = torch.zeros(1,2,8,3)
        paths[:,1,:,0] = 1.
        result = label_candidates(paths, boxes, mask, torch.zeros(1,8,3),
                                  torch.ones(1,120,100), center_offset=0.)
        self.assertEqual(result["no_at_fault_collisions"].tolist(), [[1., 0.]])

    def test_official_contact_charged_only_once(self):
        actor = dict(id=1, pose=np.array([2., 0., 0.]), hlen=1., hwid=.5, static=True)
        def contact(events):
            return compute_multi_skill_driving_reward(np.zeros(3), np.zeros(3), [actor],
                                                       [(0.,0.),(1.,0.)], [], official_events=events)
        self.assertEqual(contact({"collision":True}), (-10.05, True))
        self.assertEqual(contact({}), (-.05, False))
        self.assertEqual(contact(None), (-10.05, True))

    def test_single_flush_keeps_each_fresh_segment(self):
        buf = CausalLookaheadRolloutBuffer(unroll_length=16)
        for i in range(24):
            self.assertEqual(buf.push_step(dummy(i)), 0)
        count = buf.push_step(dummy(24))
        count += buf.finish_episode()
        self.assertEqual(count, 2)
        for idx in range(-count, 0):
            batch = buf.sample_rollout_batch(4, torch.device("cpu"), lead_index=idx)
            self.assertEqual(batch["valid_transition"].shape, (16, 2))
            self.assertEqual(batch["valid_transition"][:, 0].sum(), 16 if idx == -2 else 9)

    def test_retrace_uses_historical_q_only_for_sampled_actions(self):
        r = torch.tensor([[1.], [3.]])
        current_q = torch.tensor([[[4., 2.]], [[2., 6.]], [[0., 0.]]])
        v = current_q.mean(-1)
        actions = torch.zeros_like(r, dtype=torch.long)
        rho = torch.tensor([[1.], [.5]])
        discounts = torch.tensor([[1.], [0.]])
        args = (r, actions, discounts, rho, v, v, current_q, current_q)
        out = value_utils.estimate_q_values(
            *args, discount=1., lambda_=1., sampled_q=torch.tensor([[1.], [2.]]),
            target_sampled_q=torch.tensor([[1.], [7.]]))
        # At t=0: r + V_current + rho_next * (G_next - Q_target_recorded_next)
        torch.testing.assert_close(out.q_target, torch.tensor([[3.], [3.]]))
        torch.testing.assert_close(out.q_td, torch.tensor([[2.], [1.]]))
        torch.testing.assert_close(out.value, v)
        torch.testing.assert_close(out.target_value, v)
        with self.assertRaises(ValueError):
            value_utils.estimate_q_values(*args, sampled_q=r)

    def test_bounded_q(self):
        q = torch.tensor([[0., 0., 1., 30000.], [-1e-5, 0., 1e-5, 0.]], requires_grad=True)
        bonus = bounded_q_bonus(q)
        self.assertLessEqual(float(bonus.abs().max()), 1.0)
        bonus[1, 0].backward()
        self.assertEqual(q.grad.nonzero().tolist(), [[1, 0]])
        self.assertLessEqual(float(q.grad.abs().max()), 1.0)


class AgentTest(unittest.TestCase):
    def test_wait_reward_and_penalties(self):
        diag = {}
        def reward(stop, event=None, displacement=0.):
            return compute_multi_skill_driving_reward(
                prev_pose=np.zeros(3), cur_pose=np.array([displacement, 0., 0.]),
                actors=[], route_pts_ahead=[(0., 0.), (2., 0.)], sub_controls=[],
                official_events={event: True} if event else {}, stop_required=stop, diagnostics=diag,
            )[0]
        self.assertEqual(reward(False), -.05)
        self.assertFalse(diag["wait_waived"])
        self.assertEqual(reward(True), 0.)
        self.assertTrue(diag["wait_waived"])
        self.assertEqual(reward(True, "red_light"), -5.)
        self.assertEqual(reward(True, "stop_infraction"), -2.)
        self.assertEqual(reward(True, "collision"), -10.)
        self.assertEqual(reward(True, "timeout"), -5.)
        self.assertEqual(reward(False, displacement=1.), reward(True, displacement=1.))

    def test_waiting_for_signal(self):
        import carla
        a = World4ScorerDiscoAgent.__new__(World4ScorerDiscoAgent)
        a.hero_actor = Mock()
        a.hero_actor.is_at_traffic_light.return_value = True
        a.hero_actor.get_traffic_light_state.return_value = carla.TrafficLightState.Red
        self.assertTrue(a._progress_blocked())
        a.hero_actor.get_traffic_light_state.return_value = carla.TrafficLightState.Green
        self.assertFalse(a._progress_blocked())

    def test_greedy_overlap(self):
        p0 = np.array([45., -11., np.pi / 2])
        path = np.zeros((8, 3))
        path[:, 0] = np.arange(1, 9)
        greedy = world_plan(p0, path)
        overlap, valid = previous_plan_ego(greedy[1], greedy)
        self.assertTrue(valid)
        np.testing.assert_allclose(overlap, path[:7], atol=1e-5)
        self.assertFalse(previous_plan_ego(p0, None)[1])

    def test_live_terminal_snapshot(self):
        a = World4ScorerDiscoAgent.__new__(World4ScorerDiscoAgent)
        a.tick = a._ticks_since_replan = 0
        a._ep_step_idx = 1
        a.plan, a.mode = None, "train"
        a._accum_sub_controls = []
        a._prev_pose = np.zeros(3)
        a._blocked_since_replan = False
        a._progress_blocked = lambda: a.tick == 3
        a._pose = lambda: np.array([float(a.tick), 0., 0.])
        a._query_world_actors = Mock(side_effect=lambda pose: [int(pose[0])])
        a._route_ahead = Mock(side_effect=lambda pose, _: [(0., float(pose[0]))])
        a._replan = Mock(side_effect=lambda *args: setattr(a, "plan", True))
        a._track = lambda *args: SimpleNamespace(steer=0., throttle=0., brake=0.)
        a._read_official_criteria_delta = lambda: {"red_light": False, "stop_infraction": False}
        a.use_remote_server, a.env_id, a.episode_id = True, 0, "episode"
        a.rpc_client = Mock()
        a.rpc_client.recv.return_value = {"status": "ok"}
        for tick in range(6):
            a.run_step({}, tick / 20)
        with patch("world4scorer_disco_agent.compute_multi_skill_driving_reward", return_value=(0., False)) as reward:
            a.destroy()
        self.assertTrue(a.rpc_client.send.call_args.args[0]["prev_blocked"])
        self.assertEqual(a._query_world_actors.call_count, 6)
        self.assertEqual(a._route_ahead.call_count, 6)
        self.assertTrue(reward.call_args.kwargs["stop_required"])
        self.assertEqual(reward.call_args.kwargs["actors"], [5])
        self.assertEqual(reward.call_args.kwargs["route_pts_ahead"], [(0., 5.)])
        self.assertEqual(reward.call_args.kwargs["cur_pose"][0], 5.)

    def test_tick_limit_reward_once(self):
        a = World4ScorerDiscoAgent.__new__(World4ScorerDiscoAgent)
        a._ticks_since_replan = 10
        a._prev_pose = np.zeros(3)
        a._last_live_pose = np.array([3., 0., 0.])
        a._last_live_actors, a._accum_sub_controls = [], []
        a._last_live_raw_pts = [(0., 0.), (2., 0.)]
        a._blocked_since_replan = False
        a._read_official_criteria_delta = lambda: {"red_light": False, "stop_infraction": False}
        a.use_remote_server, a.env_id, a.episode_id = True, 0, "episode"
        a.rpc_client = Mock()
        a.rpc_client.recv.return_value = {"status": "ok"}
        a.on_tick_limit()
        for already_penalized, expected in ((False, -4.), (True, 1.)):
            a._timeout_penalized = already_penalized
            a._finish_training_episode()
            msg = a.rpc_client.send.call_args.args[0]
            self.assertFalse(msg["attribute_to_prev"])
            self.assertAlmostEqual(msg["final_reward"], expected)

    def test_spawn_lift_retries_exact_blueprint_only_for_staging(self):
        import carla
        from scenario_runner.srunner.scenariomanager.carla_data_provider import CarlaDataProvider as provider
        location = carla.Transform(carla.Location(x=3.0, y=4.0, z=1.1))
        attempts = []
        bp, vehicle = Mock(), Mock(id=17)
        def spawn(blueprint, point):
            attempts.append((blueprint, point.location.x, point.location.y, point.location.z))
            return vehicle if point.location.z > 2. else None
        with (patch.object(provider, "_world", Mock(try_spawn_actor=spawn)),
              patch.object(provider, "_carla_actor_pool", {}),
              patch.object(provider, "create_blueprint", return_value=bp) as pick,
              patch.object(provider, "register_actor"), patch("builtins.print")):
            self.assertIsNone(provider.request_new_actor("vehicle.*", location, tick=False))
            self.assertEqual(len(attempts), 1)
            actual = provider.request_new_actor("vehicle.*", location, tick=False, staging_lift=1.2)
            self.assertIs(actual, vehicle)
            self.assertEqual(pick.call_count, 2)
        self.assertEqual([a[:3] for a in attempts], [(bp, 3., 4.)]*3)
        np.testing.assert_allclose([a[-1] for a in attempts], [1.3,1.3,2.5])
        self.assertAlmostEqual(location.location.z, 1.1)

    def test_first_tick_and_boundary_attribution(self):
        a = World4ScorerDiscoAgent.__new__(World4ScorerDiscoAgent)
        a.use_remote_server = False
        a.buffer = CausalLookaheadRolloutBuffer()
        a._read_official_criteria_delta = lambda: {"red_light": True, "stop_infraction": False}
        a._ticks_since_replan = 1
        a._blocked_since_replan = False
        a._trigger_online_learner_updates = Mock()
        a._atomic_save_checkpoint = Mock()
        a._pending_step_record = dummy(0)
        a._finish_training_episode()
        self.assertEqual(len(a.buffer), 0)
        a._trigger_online_learner_updates.assert_not_called()
        a.buffer.push_step(dummy(0))
        a._pending_step_record = dummy(1)
        a._finish_training_episode()
        records = [s for s in a.buffer.segments[-1] if s["is_valid_transition"]]
        self.assertEqual(len(records), 1)
        self.assertTrue(records[0]["is_terminal"] and records[0]["progress_blocked"])
        self.assertEqual(records[0]["reward"], -4.)
        a._trigger_online_learner_updates.assert_called_once_with(-1)

    def test_explicit_scenario_ownership(self):
        a = World4ScorerDiscoAgent.__new__(World4ScorerDiscoAgent)
        old = SimpleNamespace(get_criteria=lambda: [])
        criterion = SimpleNamespace(name="RunningStopTest", _target_stop_sign=object(), _stop_completed=False)
        a.set_route_scenario(old)
        a.set_route_scenario(SimpleNamespace(get_criteria=lambda: [criterion]))
        a.hero_actor = Mock()
        a.hero_actor.is_at_traffic_light.return_value = False
        self.assertTrue(a._progress_blocked())
        criterion._stop_completed = True
        self.assertFalse(a._progress_blocked())
        self.assertIsNot(a._route_scenario_ref, old)


class ServerTest(unittest.TestCase):
    def test_resume_rejects_wrong_or_stale_learner(self):
        cfg = dict(resume=True, expected_train_sha256="train", completed_step=30)
        model = SimpleNamespace(checkpoint_train_sha256="smoke", _loaded_learner_state=None)
        with self.assertRaisesRegex(ValueError, "different training suite"):
            check_resume(cfg, model)
        model.checkpoint_train_sha256 = "train"
        with self.assertRaisesRegex(ValueError, "Missing learner state"):
            check_resume(cfg, model)
        model._loaded_learner_state = dict(step_count=28, opt_path_a={}, opt_path_b={}, target_w4s={})
        with self.assertRaisesRegex(ValueError, "older"):
            check_resume(cfg, model)
        model._loaded_learner_state["step_count"] = 30
        check_resume(cfg, model)

    def test_attention_backend_is_restored_before_inference(self):
        from disco_w4s_learner import ATTENTION_BACKEND_LOCK
        from torch.nn.attention import SDPBackend, sdpa_kernel
        ready = threading.Event()
        before = torch.backends.cuda.flash_sdp_enabled()
        def actor():
            ready.set()
            with ATTENTION_BACKEND_LOCK:
                return torch.backends.cuda.flash_sdp_enabled()
        with ThreadPoolExecutor(1) as pool:
            with ATTENTION_BACKEND_LOCK, sdpa_kernel([SDPBackend.MATH]):
                result = pool.submit(actor)
                self.assertTrue(ready.wait(2))
                self.assertFalse(result.done())
            self.assertEqual(result.result(timeout=2), before)

    def test_inference_can_proceed_during_backprop_and_save(self):
        # Use explicit interlocks instead of performance thresholds. Hold a
        # fake backward pass, then a disk write, while a second RPC runs.
        server = CentralDiscoWorld4ScorerServer.__new__(CentralDiscoWorld4ScorerServer)
        server.dev = torch.device("cpu")
        server.lock, server.stopping = threading.Lock(), threading.Event()
        server.training = threading.Event()
        server.failure = server.infer_stream = None
        server.num_envs, server.actor_version = 2, 0
        server.jobs, server.writer = queue.Queue(4), ThreadPoolExecutor(1)
        server.write_future = None
        server.cfg, server.temp_schedule = {}, [.45, .35]
        server.route_align_weight, server.inertial_weight = 1.5, .3
        server._preprocess_rgb = lambda rgb: torch.zeros(1)
        server.actor = Mock()
        server.actor.extract_visual_cache.return_value = (torch.zeros(1), torch.zeros(1))
        server.actor.forward_flat.return_value = dict(
            proposals=torch.zeros(1,64,8,3), logits=torch.arange(64.)[None], total_utility=torch.arange(64.)[None])
        request = dict(mode="eval", env_id=1, rgb_images=None, has_prev=False,
                       ego_status=np.zeros(13), route_pts=np.zeros((3,2)), route_mask=np.ones(3),
                       prev_plan_ego=np.zeros((7,3)))
        server.learner = SimpleNamespace(step_count=0)
        started, release, writing, written = [threading.Event() for _ in range(4)]
        def blocked_update(env_id, segments):
            started.set()
            if not release.wait(10):
                raise RuntimeError("Actor lock held during training")
            server.learner.step_count += 1
        def write():
            writing.set()
            if not written.wait(10):
                raise RuntimeError("Actor lock held during writing")
        def save():
            if server.write_future is None:
                server.write_future = server.writer.submit(write)
        server._run_updates = blocked_update
        server._schedule_save = save
        trainer = threading.Thread(target=server._train_loop, daemon=True)
        trainer.start()
        try:
            server.jobs.put((0, []))
            self.assertTrue(started.wait(3))
            self.assertEqual(server.handle_step(request)["selected_idx"], 63)
            release.set()
            barrier = Future()
            server.jobs.put(barrier)
            self.assertTrue(writing.wait(3))
            self.assertFalse(barrier.done())
            self.assertEqual(server.handle_step(request)["selected_idx"], 63)
            written.set()
            self.assertEqual(barrier.result(timeout=3)["step"], 1)
        finally:
            release.set()
            written.set()
            server.jobs.put(None)
            trainer.join(5)
            server.writer.shutdown()
        self.assertIsNone(server.failure)
        self.assertFalse(trainer.is_alive())


class SuiteTest(unittest.TestCase):
    def setUp(self):
        self.man = json.loads(MANIFEST.read_text())
        self.split = validate_suite(self.man)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)

    def test_shards_balanced_and_verified(self):
        validate_shards(self.man, self.man["num_envs"])
        for n in (1, 2, 3, 4, 5):
            a = prepare_epoch(self.man, self.split, self.tmp / "a", n, 1, 42, False)
            b = prepare_epoch(self.man, self.split, self.tmp / "b", n, 2, 42, False)
            c = prepare_epoch(self.man, self.split, self.tmp / "c", n, 1, 42, False)
            self.assertEqual(a["env_xmls"][0]["sha256"], c["env_xmls"][0]["sha256"])
            self.assertNotEqual(a["env_xmls"][0]["sha256"], b["env_xmls"][0]["sha256"])
            sizes = [s["num_routes"] for s in a["env_xmls"]]
            self.assertLessEqual(max(sizes)-min(sizes), 1)
            for family in range(4):
                freqs = [shard["families"].get(family, 0) for shard in a["env_xmls"]]
                self.assertLessEqual(max(freqs) - min(freqs), 1)
                self.assertGreater(min(freqs), 0)
            with self.assertRaises(ValueError):
                validate_shards(a, n + 1)
            Path(a["env_xmls"][0]["path"]).write_text("<routes/>")
            with self.assertRaises(ValueError):
                validate_shards(a, n)

    def test_fail_on_missing_raster(self):
        routes = self.tmp / "routes.xml"
        routes.write_text('<routes><route town="Town12"/></routes>')
        with self.assertRaisesRegex(RuntimeError, "Town12"):
            validate_rasters(self.tmp, [routes])
        np.savez(self.tmp / "Town12.npz", grid=np.zeros((2,2), np.uint8), x0=0., y0=0., res=.5)
        with self.assertRaisesRegex(RuntimeError, "Invalid drivable raster"):
            validate_rasters(self.tmp, [routes])

    def dev_fixture(self, score, incomplete=False):
        # Synthetic evaluator data for process/control flow tests only.
        rows = [dict(route_id=f"RouteScenario_{r.get('id')}_rep0", town_name=r.get("town"),
                     scenario_name=r.find("scenarios/scenario").get("name"),
                     scores=dict(score_composed=score, score_route=100.), status="Completed", infractions={})
                for r in self.split["dev"]]
        if incomplete:
            rows.pop()
        return dict(entry_status="Finished", _checkpoint=dict(progress=[len(rows), 20], records=rows,
                    global_record=dict(scores_mean=dict(score_composed=score))))

    def test_promote_complete_dev_only(self):
        routes = REPO / self.man["dev_xml"]
        result, checkpoint = self.tmp / "results.json", self.tmp / "last.ckpt"

        def evaluate(score, incomplete=False):
            checkpoint.write_text(str(score))
            result.write_text(json.dumps(self.dev_fixture(score, incomplete)))
            return select_best(self.tmp, checkpoint, result, routes, self.man, step=1, epoch=1)

        self.assertTrue(evaluate(30))
        self.assertFalse(evaluate(30))
        self.assertFalse(evaluate(29))
        with self.assertRaises(ValueError):
            evaluate(99, True)
        self.assertEqual((self.tmp / "best.ckpt").read_text(), "30")
        self.assertTrue(evaluate(31))
        self.assertEqual((self.tmp / "best.ckpt").read_text(), "31")

    def test_dev_failures_and_per_family_metrics(self):
        routes = REPO / self.man["dev_xml"]
        result = self.tmp / "dev.json"
        fixture = self.dev_fixture(50.)
        rows = fixture["_checkpoint"]["records"]
        rows[0]["infractions"] = {"min_speed_infractions": ["slow"] * 3}
        rows[1]["infractions"] = {"red_light": ["signal"]}
        rows[2]["status"] = "Failed - Agent got blocked"
        result.write_text(json.dumps(fixture))
        summary = summarize(read_records(result, routes))
        self.assertEqual(summary["driving_score"], 50.)
        self.assertEqual(summary["completion_rate"], 19 / 20)
        self.assertEqual(summary["success_rate"], 18 / 20)
        self.assertEqual(sum(g["routes"] for g in summary["by_family"].values()), 20)
        self.assertEqual(summary["infractions"], {"min_speed_infractions": 3, "red_light": 1})
        for key, value in (("status", "Failed - Simulation crashed"), ("scenario_name", "Wrong"),
                           ("town_name", "Wrong"), ("route_id", rows[1]["route_id"]),
                           ("scores", {"score_route": float("nan"), "score_composed": 50.})):
            data = self.dev_fixture(50.)
            data["_checkpoint"]["records"][0][key] = value
            result.write_text(json.dumps(data))
            with self.subTest(key=key), self.assertRaises(ValueError):
                read_records(result, routes)

    def test_bounded_centered_residual(self):
        from w4s_policy import policy_residual
        raw = torch.tensor([[1.0, 1.25, 2.0], [-8.0, 12.0, 0.0]], requires_grad=True)
        capped = policy_residual(raw, .25)
        self.assertLessEqual(float(capped.abs().max()), .25)
        torch.testing.assert_close(capped, policy_residual(raw + 4., .25))
        torch.testing.assert_close(raw, policy_residual(raw, 0.))
        grad = torch.autograd.grad(capped[0, 1], raw)[0]
        self.assertGreater(grad[0, 1], 0.)
        self.assertEqual(grad.count_nonzero(), 1)
        with self.assertRaises(ValueError):
            policy_residual(raw, float("nan"))

    def test_sparse_training_sensors_only(self):
        import datetime
        from leaderboard.leaderboard.autoagents import autonomous_agent as aa
        for stride in (1, 10):
            calls = []
            t0 = datetime.datetime.now()
            agent = SimpleNamespace(wallclock_t0=t0, sensor_interface=Mock(),
                                    run_step=lambda data, _t: calls.append(data) or SimpleNamespace())
            if stride > 1:
                agent.training_camera_stride = stride
            agent.sensor_interface.get_data.side_effect = lambda frame: {"frame": frame}
            with (patch.object(aa.GameTime, "get_frame", side_effect=lambda: 101 + agent.tick),
                  patch.object(aa.GameTime, "get_wallclocktime", return_value=t0), patch("builtins.print")):
                for i in range(31):
                    agent.tick = i
                    aa.AutonomousAgent.__call__(agent)
            self.assertEqual(len(calls), 31)
            self.assertEqual([d["frame"] for d in calls if d], list(range(101, 132, stride)))

    def test_native_crash_only_for_current_process(self):
        log = self.tmp / "worker.log"
        fault = b"Engine crash handling finished; re-raising signal 11"
        log.write_bytes(fault)
        old = log.stat().st_size
        self.assertTrue(disco_runner.native_crash(log, 0))
        with log.open("ab") as stream:
            stream.write(b"New simulation started")
        self.assertFalse(disco_runner.native_crash(log, old))

    def test_resume_keeps_driving_failures(self):
        routes = REPO / self.man["dev_xml"]
        result = self.tmp / "worker.json"
        data = self.dev_fixture(37.)
        records = data["_checkpoint"]["records"]
        records[0]["status"] = "Failed"
        records[1]["status"] = "Failed - TickRuntime"
        records[2]["status"] = "Failed - Simulation crashed"
        data["entry_status"] = "Crashed"
        data["_checkpoint"].update(records=records[:3], progress=[3, 20])
        result.write_text(json.dumps(data))
        self.assertEqual(disco_runner.resume_prefix(result, routes), 2)
        after = json.loads(result.read_text())
        self.assertEqual(after["_checkpoint"]["records"], records[:2])
        self.assertEqual(after["_checkpoint"]["progress"], [2, 20])
        self.assertTrue(list(self.tmp.glob("worker.fault-*.json")))
        data["_checkpoint"].update(records=records[:4], progress=[4, 20])
        result.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "discard"):
            disco_runner.resume_prefix(result, routes)

    def test_test220_shards_cover_all_skills_and_pin_input(self):
        xml = disco_runner.DATA / "bench2drive220.xml"
        shards = disco_runner.evaluation_shards(xml, 5, "test220")
        self.assertEqual([len(s) for s in shards], [44] * 5)
        for group in shards:
            self.assertEqual(len({r.find("scenarios/scenario").get("type") for r in group}), 44)
        self.assertEqual(sorted(r.get("id") for s in shards for r in s), sorted(disco_runner.route_ids(xml)))
        pin = self.tmp / "signature.json"
        for _ in range(2):
            disco_runner.pin_json(pin, {"ckpt": "one"})
        with self.assertRaisesRegex(ValueError, "mix"):
            disco_runner.pin_json(pin, {"ckpt": "two"})

    def test_unweighted_shards_are_not_averaged(self):
        from leaderboard.leaderboard.utils.statistics_manager import RouteRecord
        from disco_eval import suite_path, write_report
        routes = suite_path("dev20", self.man)
        self.assertEqual(len(disco_runner.route_ids(suite_path("test220", self.man))), 220)
        pairs = []
        for idx, part in enumerate((self.split["dev"][:1], self.split["dev"][1:])):
            xml, js = self.tmp / f"dev{idx}.xml", self.tmp / f"dev{idx}.json"
            disco_runner.write_routes(xml, part)
            rows, score = [], (0., 100.)[idx]
            for i, route in enumerate(part):
                rec = RouteRecord()
                rec.index = i
                rec.route_id = f"RouteScenario_{route.get('id')}_rep0"
                rec.scenario_name = route.find("scenarios/scenario").get("name")
                rec.town_name = route.get("town")
                rec.scores.update(score_route=score, score_composed=score, score_penalty=1.)
                rec.meta["route_length"] = 100.
                rec.status = "Completed" if score else "Failed - TickRuntime"
                rows.append(rec.to_json())
            js.write_text(json.dumps(dict(entry_status="Finished", sensors=["carla_camera"] * 4,
                _checkpoint=dict(records=rows, progress=[len(rows)]*2,
                    global_record=dict(scores_mean=dict(score_composed=score))))))
            pairs.append((js, xml))
        combined = self.tmp / "dev20.json"
        rows = disco_runner.merge_results(pairs[::-1], routes, combined)
        self.assertEqual(rows[0]["status"], "Failed - TickRuntime")
        summary = write_report(self.tmp, "dev20", routes, "dummy")
        self.assertEqual(summary["driving_score"], 95.)
        self.assertEqual(summary["success_rate"], .95)
        self.assertEqual(len((self.tmp / "routes.csv").read_text().splitlines()), 21)
        with self.assertRaises(ValueError):
            disco_runner.merge_results(pairs * 2, routes, combined)

    def test_supervisor_epochs_and_resume(self):
        # Keep the actual XML, JSONL, split, promotion and resume logic. Replace
        # processes, RPC, maps and checkpoints so no CARLA or weights are used.
        args = SimpleNamespace(num_envs=3, seed=42, gpu=0, port=2000, epochs=3,
                               checkpoint="-", tag="fixture")
        cfg = json.loads((disco_runner.AGENTS / "disco_config.json").read_text())
        cfg.update(ckpt=str(MANIFEST), vocab_npz=str(MANIFEST), disco_ckpt=str(MANIFEST))
        (self.tmp / "disco_config.json").write_text(json.dumps(cfg))
        (self.tmp / "VERSION").write_text("test")
        last = self.tmp / "fixture.ckpt"
        history = []
        server = Mock()
        server.wait.return_value = 0
        step = 0

        def rpc(address, cmd, *unused):
            nonlocal step
            if cmd == "flush":
                step += 2
                last.write_text(str(step))
            return {"step": step}

        def run_workers(args, server, address, cfg_path, info, folder, evaluate=False):
            epoch = info["epoch"]
            history.append((epoch, evaluate))
            if not evaluate:
                validate_shards(info, args.num_envs)
                return [dict(status="Completed", scores=dict(score_composed=10, score_route=100),
                             infractions={}, family=0)]
            self.assertEqual(int(last.read_text()), epoch * 2)
            self.assertEqual(json.loads(cfg_path.read_text())["ckpt"], str(last))
            path = folder / "dev.json"
            path.write_text(json.dumps(self.dev_fixture([0., 51., 49., 56., 55., 58.][epoch])))
            return read_records(path, REPO / info["dev_xml"])

        with (patch.dict(os.environ, {"CARLA_ROOT": str(self.tmp), "SAVE_CKPT": str(last)}, clear=True),
              patch.object(disco_runner, "AGENTS", self.tmp),
              patch.object(disco_runner, "validate_maps"),
              patch.object(disco_runner, "validate_rasters"),
              patch("carla.Client", return_value=Mock(get_client_version=lambda: "test")),
              patch.object(Path, "is_socket", return_value=True),
              patch.object(disco_runner, "spawn", return_value=server) as spawn,
              patch.object(disco_runner, "rpc", rpc),
              patch.object(disco_runner, "run_workers", run_workers)):
            disco_runner.run(args, self.tmp)
            self.assertEqual(history, [(n, ev) for n in range(1,4) for ev in (False, True)])
            self.assertEqual(spawn.call_count, 1)
            self.assertEqual((self.tmp / "best.ckpt").read_text(), "6")
            self.assertEqual(json.loads((self.tmp / "best.json").read_text())["epoch"], 3)
            rows = list(map(json.loads, (self.tmp / "metrics.jsonl").read_text().splitlines()))
            self.assertEqual([r["best"] for r in rows if r["kind"] == "dev"], [True, False, True])
            os.environ.update(TRAIN_RESUME="1", RESUME="1", EVAL_EVERY_EPOCHS="3")
            disco_runner.run(args, self.tmp)  # Already finished
            self.assertEqual(spawn.call_count, 1)
            args.epochs = 5
            disco_runner.run(args, self.tmp)
            self.assertEqual(history[6:], [(4, False), (5, False), (5, True)])
            self.assertEqual((self.tmp / "best.ckpt").read_text(), "10")
            self.assertEqual(json.loads((self.tmp / "completed.json").read_text())["epoch"], 5)
            args.seed += 1
            with self.assertRaisesRegex(ValueError, "seed"):
                disco_runner.run(args, self.tmp)


if __name__ == "__main__":
    unittest.main()
