"""Planner/replay invariants and the V5 training-only labels. No CARLA server required."""
from dataclasses import replace
import json
from pathlib import Path
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from discorl import checkpoint, v3
from discorl.check import sample_episode
from discorl.config import settings
from discorl.learner import kl_damping, Learner
from discorl.planner import build_planner
from discorl.policy import Policy


def config(*extra):
    return settings(["check", "planner=dinodrift", "discorl=v5_dinodrift", "mode=frozen", *extra])[1]


class V5Invariants(unittest.TestCase):
    def test_world4scorer_zero_regression(self):
        old = settings(["check", "discorl=v4"])[1]
        new = config()
        self.assertEqual(old.agent.world4scorer.obs_configs, new.agent.dinodrift.obs_configs)
        self.assertTrue(old.get("use_maneuvers", True))
        self.assertTrue(old.joint_execution and old.guided_exploration)
        self.assertFalse(old.get("cf_v5_lane_check", False))
        self.assertFalse(new.use_maneuvers or new.joint_execution or new.guided_exploration)
        self.assertEqual((kl_damping(1., 0.), kl_damping(.2, .35)), (1., 1.))
        self.assertAlmostEqual(kl_damping(.7, .35), .5)
        self.assertAlmostEqual(kl_damping(10., .35), .1)

    def test_cliv_boundary_and_winsorization(self):
        from agent.dino_drift_hr.discorl_adapter import CLIVFusionPrior, route_scale
        gate = CLIVFusionPrior()
        logp = torch.zeros(2, 20)
        logp[:, -1] = -9.21
        self.assertLessEqual(route_scale(logp).max().item(), .400001)
        self.assertGreater(route_scale(logp, False).min().item(), 1.5)
        x = torch.full_like(logp, .3)
        initial = gate(logp, x, x, x, x)
        self.assertTrue(torch.equal(initial, logp))
        initial.sum().backward()
        self.assertGreater(gate.w_q.grad.item(), 0.)
        for p in (gate.w_col, gate.w_off, gate.w_epist):
            self.assertLess(p.grad.item(), 0.)
        with torch.no_grad():
            gate.w_off.fill_(-1.)
            self.assertTrue(torch.equal(gate(logp, x, x, x, x), logp))

    @staticmethod
    def scene():
        means = torch.zeros(2, 8, 3)
        means[:, :, 0] = torch.arange(1., 9.) * 2.
        route = torch.zeros(32, 2)
        route[:, 0] = torch.arange(32)
        truth = dict(actors=np.empty((0, 9)), ego_ext=(2., 1.), v_legal=8.)
        mask = torch.ones(32, dtype=torch.bool)
        return means, route, mask, truth

    def test_v5_lane_check_penalizes_offroad(self):
        means, route, mask, truth = self.scene()
        # Both candidates end on the road. Only the middle knot of slot 1 leaves it.
        means[1, 2, 1] = 1.5
        before = v3.score_candidates_cf(means, route, mask, truth, .5)
        road = np.ones((12, 9), np.float32)
        road[:, 5:] = 0.
        truth["lane_grid"] = road
        after = v3.score_candidates_cf(means, route, mask, truth, .5)
        torch.testing.assert_close(after[0], before[0])
        self.assertLess(after[1], after[0] - 1.)
        self.assertLess(after[1], before[1] - 1.)
        # Knots beyond 2.5 s and outside the measured grid cannot supply negative labels.
        means[1, 2, 1] = 0.
        means[1, 6, 1] = 1.5
        scores = v3.score_candidates_cf(means, route, mask, truth, .5)
        torch.testing.assert_close(scores[0], scores[1])

    def test_yield_margin_only_for_crossings_and_walkers(self):
        means, route, mask, truth = self.scene()
        for ped, vy in ((0., 0.), (1., 0.), (0., -1.5)):
            truth["actors"] = np.array([[6., 2.45 - 2.0*vy, 0., vy, 1., 0., .3, .3, ped]])
            original = v3.score_candidates_cf(means, route, mask, truth, .5)
            cautious = v3.score_candidates_cf(means, route, mask, truth, .5, v5_yield_margin=True)
            if ped or vy:
                self.assertLess(cautious[0], original[0])
            else:
                torch.testing.assert_close(cautious, original)


@unittest.skipUnless(torch.cuda.is_available(), "Real Stage-2 GPU tests require CUDA")
class DinoDriftCUDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = config()
        if not Path(cfg.agent.dinodrift.kwargs.checkpoint).is_file():
            raise unittest.SkipTest("Stage-2 assets are absent")
        torch.manual_seed(1002)
        cls.planner = build_planner(cfg.agent.dinodrift, cfg.device)

    def setUp(self):
        self.planner.reset_episode()
        torch.manual_seed(1002)

    def policy(self, expanded=False):
        cfg = config("use_maneuvers=" + str(expanded).lower())
        return Policy(self.planner, cfg).to(cfg.device).eval(), cfg

    @torch.no_grad()
    def test_checkpoint_merge_and_zero_init_parity(self):
        p = self.planner
        self.assertEqual(p.load_report["core_missing"], 0)
        self.assertGreater(p.load_report["ema_keys"], 0)
        scene = torch.randn(4, 64, 256, device="cuda")
        status = torch.randn(4, 13, device="cuda")
        route = torch.zeros(4, 32, 2, device="cuda")
        route[..., 0] = torch.arange(32, device="cuda")
        cache, _ = p._cache(scene, status, route, route[..., 0] < 31)
        poses, feats, _, prior = p.model.planner(scene, status)
        torch.testing.assert_close(cache["reference"], poses, rtol=0., atol=1e-6)
        torch.testing.assert_close(cache["modes_feat"], feats, rtol=0., atol=1e-6)
        torch.testing.assert_close(cache["prior_poses"], prior, rtol=0., atol=0.)
        self.assertFalse(any(t.requires_grad for t in cache.values()))
        for expanded in (False, True):
            policy, _ = self.policy(expanded)
            c = p.example_cache(6)
            plans, out = policy(c)
            self.assertEqual(plans.prior.shape, (6, 23 if expanded else 20))
            torch.testing.assert_close(plans.means, plans.reference, rtol=0., atol=1e-6)
            self.assertTrue(torch.equal(out["logits"].argmax(-1), plans.prior.argmax(-1)))
            self.assertLess(int(plans.prior.argmax(-1).max()), 20)
            self.assertNotIn("lane_grid", c)
            self.assertNotIn("actors", c)

    def test_forward_determinism_and_check_policy(self):
        for expanded in (False, True):
            policy, _ = self.policy(expanded)
            policy.train()
            self.assertFalse(policy.planner.model.planner.prior.training)
            policy.eval()
            params = policy.parameters_for_update()
            cache = policy.planner.example_cache(6)
            episode = sample_episode(policy, params, cache, 0)
            plans, out = policy(cache)
            episode.check_policy(plans, out)
            self.planner._belief_state = {"sentinel": torch.ones(1)}
            other, out2 = policy(cache)
            torch.testing.assert_close(other.means, plans.means, rtol=0., atol=0.)
            torch.testing.assert_close(out2["logits"], out["logits"], rtol=0., atol=0.)
            self.assertIn("sentinel", self.planner._belief_state)

    def test_gradient_flow_native20_and_exp23(self):
        for expanded in (False, True):
            policy, cfg = self.policy(expanded)
            planner = policy.planner
            params = policy.parameters_for_update()
            self.assertTrue(all(not p.requires_grad and p.grad is None
                                for m in (planner.model.vision, planner.model.phys_scorer, planner.model.hr_teacher,
                                          planner.model.belief_adapter, planner.reference_final)
                                for p in m.parameters()))
            cache = planner.example_cache(12)
            plans, output = policy(cache)
            coeff = torch.randn_like(plans.prior)
            objective = (coeff * output["logits"]).sum()
            names = [k for k in params if k.startswith("planner.") or k in ("heads.delta.weight", "heads.calibration")]
            # The extended tensor is concatenated after scoring, so the Jacobian
            # is evaluated on the original coordinates passed to the scorer.
            native = planner(cache)
            jac, = torch.autograd.grad((coeff[:, :planner.modes] * native.prior).sum(), native.means)
            self.assertTrue(torch.isfinite(jac).all())
            self.assertGreater(jac[..., :2].norm().item(), 0.)
            self.assertEqual(jac[..., 2].norm().item(), 0.)
            grads = torch.autograd.grad(objective, [params[k] for k in names])
            for k, g in zip(names, grads):
                self.assertTrue(torch.isfinite(g).all(), k)
                self.assertGreater(g.norm().item(), 0., k)
            learner = Learner(policy, cfg)
            episode = sample_episode(policy, params, cache, 0)
            fast, _, _, metrics = learner.inner_update(params, learner.rule_state, learner.inner_state, episode)
            for prefix in ("planner.model.planner.generator.final_layer", "heads.delta", "heads.shared",
                           "heads.calibration", "heads.y", "heads.z", "heads.aux", "heads.q"):
                self.assertTrue(any(not torch.equal(fast[k], params[k]) for k in params if k.startswith(prefix)), prefix)
            self.assertLess(metrics["rho_error"], 1e-4)
            before = cache["reference"].clone()
            updated, _ = policy.run(fast, cache)
            torch.testing.assert_close(updated.reference[:, :20], before, rtol=0., atol=0.)

    def test_reward_and_cf_sign_flip_cosine(self):
        for expanded in (False, True):
            policy, cfg = self.policy(expanded)
            params = policy.parameters_for_update()
            learner = Learner(policy, cfg)
            ep = sample_episode(policy, params, self.planner.example_cache(25), 0)
            reverse = replace(ep, rewards=-ep.rewards, cf_scores=-ep.cf_scores)
            def update(batch):
                fast, _, _, _ = learner.inner_update(params, learner.rule_state, learner.inner_state, batch)
                return {k: (fast[k] - v).detach().flatten() for k, v in params.items()}
            pos, neg = update(ep), update(reverse)
            values = {}
            for prefix in ("heads.delta", "heads.calibration", "planner.model.planner.generator"):
                def flatten(delta):
                    return torch.cat([v for k, v in delta.items() if k.startswith(prefix)])
                values[prefix] = F.cosine_similarity(flatten(pos), flatten(neg), dim=0).item()
            print("post_adam_sign_flip", policy.modes, json.dumps(values), flush=True)
            for name, value in values.items():
                self.assertLess(value, -.5, name)

    @torch.no_grad()
    def test_episode_reset_clears_belief(self):
        p = self.planner
        self.policy(True)
        image = torch.randn(1, 4, 3, 672, 1148, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            orig = p.model.vision(image)
            scene, patches = p.model.vision(image, return_front=True)
        self.assertEqual(tuple(patches.shape), (1, 48, 82, 384))
        torch.testing.assert_close(orig, scene, rtol=0., atol=0.)
        status = torch.randn(1, 13, device="cuda")
        route = torch.zeros(1, 32, 2, device="cuda")
        args = (image, status, route, route[..., 0] == 0.)
        c0 = p.encode_inputs(*args, frame=100, time=5.)
        initial = p._belief_state
        controls = [[.3, -.1, .1]] * 5
        expected = status.new_tensor([.2, -.1]).expand(1, 5, 2)
        torch.testing.assert_close(p._actions(controls, status), expected)
        p.encode_inputs(*args, frame=105, time=5.5, prev_controls=controls)
        self.assertFalse(torch.equal(initial["deter"], p._belief_state["deter"]))
        c1 = p.encode_inputs(*args, frame=110, time=.5, prev_controls=controls)
        for k in c0:
            torch.testing.assert_close(c0[k], c1[k], rtol=0., atol=1e-6)
        p.encode_inputs(*args, frame=1, time=1., prev_controls=controls)
        torch.testing.assert_close(initial["deter"], p._belief_state["deter"], rtol=0., atol=1e-6)
        p.reset_episode()
        self.assertIsNone(p._belief_state)

    def test_checkpoint_identity_isolates_native_expanded_and_scope(self):
        a = checkpoint.identity(config())
        b = checkpoint.identity(config("use_maneuvers=true"))
        c = checkpoint.identity(config("agent.dinodrift.kwargs.tune_scope=last_block"))
        self.assertNotEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertIn("hr_ckpt_path", a["planner"]["assets_sha256"])
