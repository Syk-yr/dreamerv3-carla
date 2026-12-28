"""Unit tests for V3: multiplicative anti-stall reward, counterfactual scorer, and MetaAdapter."""
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from discorl import checkpoint, v3
from discorl.config import settings
from discorl.learner import Learner
from discorl.policy import Policy
from discorl.rollout import Episode
from discorl.tests.test_learning import SmallPlanner


class SmallV3Planner(SmallPlanner):
    modes, width, horizon, interval = 5, 16, 5, .5
    patch_width = 8

    def __init__(self):
        super().__init__()

    def example_cache(self, batch_size):
        cache = super().example_cache(batch_size)
        g = torch.Generator().manual_seed(17)
        route = torch.zeros(batch_size, 16, 2)
        route[..., 0] = torch.arange(16, dtype=torch.float32) * 2.0
        cache["route"] = route
        cache["mask"] = torch.ones(batch_size, 16, dtype=torch.bool)
        cache["patches"] = torch.randn(batch_size, 38, self.patch_width, generator=g)
        return cache

    def forward(self, cache):
        plans = super().forward(cache)
        n, k = plans.prior.shape
        # Construct distinct speeds and lateral positions so maneuvers.extend works cleanly
        t = torch.arange(1, self.horizon + 1, dtype=plans.means.dtype) * self.interval
        base = torch.zeros(n, k, self.horizon, 3)
        speeds = torch.tensor([0.5, 2.5, 4.0, 6.0, 5.0])
        lats = torch.tensor([0.0, 0.0, 0.0, 0.0, 2.0])
        base[..., 0] = speeds[None, :, None] * t[None, None, :]
        base[..., 1] = lats[None, :, None] * (t / t[-1])[None, None, :]
        means = base + 0.05 * (plans.means - plans.reference)
        ref = base.clone()
        plans.means = means
        plans.reference = ref
        plans.safety = torch.full((n, k), 0.9)
        plans.progress = (speeds / 8.0)[None].expand(n, k).clamp(0.0, 1.0)
        plans.alignment = torch.zeros(n, k)
        return plans

    @torch.no_grad()
    def lateral_quality(self, cache, plans, refresh=False):
        n = len(plans.prior)
        return torch.full((n, 2), 0.85), torch.full((n, 2), 0.85)

    def refine_lateral(self, cache, plans):
        return self.lateral_quality(cache, plans, refresh=True)


def make_v3_cfg(mode="meta", **extra):
    overrides = ["discorl=v3", f"mode={mode}", "device=cpu", "steps=6"] + [f"{k}={v}" for k, v in extra.items()]
    _, cfg = settings(["check", *overrides])
    cfg.agent[cfg.planner].kwargs.pop("checkpoint", None)
    return cfg


def make_v3_episode(policy, params, cache, ordinal, *, sign=1.0, flat=False):
    with torch.no_grad():
        plans, out = policy.run(params, cache)
        logits = out["logits"][:-1]
        means = plans.means[:-1]
        n, k = logits.shape
        actions = torch.arange(n) % k
        selected = means[torch.arange(n), actions].clone()
        rewards = torch.zeros(n) if flat else sign * torch.linspace(0.4, -0.5, n)
        cf = torch.zeros(n, k) if flat else sign * torch.linspace(-1.0, 1.2, k)[None].expand(n, k).clone()
        term = torch.zeros(n, dtype=torch.bool)
        term[-1] = True
        ep = Episode(
            cache, actions, selected, logits, means, rewards, term,
            torch.full((n,), 0.997 ** 5),
            dict(town="synthetic", route=ordinal, ticks=n * 5, decisions=n),
            used_knots=torch.full((n,), means.shape[-2], dtype=torch.long),
            safe_speed=torch.full((n,), 5.0),
            occupancy=torch.zeros(n, 38),
            cf_scores=cf,
        )
    return ep


class V3Tests(unittest.TestCase):
    def test_multiplicative_reward_ordering_and_antistall(self):
        clear_cruise = dict(v_long=6.0, v_des=8.0, v_light=8.0, v_stop=8.0,
                            reward_progress=0.75, reward_overspeed=0.0, reward_headway=0.0,
                            reward_outside_lane=0.0, reward_wrong_lane=0.0, reward_reverse=0.0,
                            reward_lateral=0.0, reward_jerk=0.0, reward_lat_acc=0.0,
                            reward_red_light=0.0, reward_stop_sign=0.0)
        r_go, _, _, _ = v3.multiplicative_tick_reward(clear_cruise, "running", 0.0, 0, 0)
        stall_dbg = dict(clear_cruise, v_long=0.0, reward_progress=0.0)
        r_stall, c1, _, _ = v3.multiplicative_tick_reward(stall_dbg, "running", 0.0, 20, 0)
        self.assertGreater(r_go, 0.8)
        self.assertLess(r_stall, -0.3)
        self.assertEqual(c1, 21)
        # Required red-light stop has NO stall penalty
        red_dbg = dict(stall_dbg, v_des=0.0, v_light=0.0)
        r_red_stop, c2, b2, _ = v3.multiplicative_tick_reward(red_dbg, "running", 0.0, 20, 20)
        self.assertAlmostEqual(r_red_stop, 0.0, places=5)
        self.assertEqual((c2, b2), (0, 0))
        # Terminal stuck penalty is close to collision severity
        r_stuck, _, _, _ = v3.multiplicative_tick_reward(stall_dbg, "stuck", -30.0, 50, 0)
        r_coll, _, _, _ = v3.multiplicative_tick_reward(clear_cruise, "collision", -85.0, 0, 0)
        self.assertLess(r_stuck, -70.0)
        self.assertLess(abs(r_stuck - r_coll), 15.0)

    def test_counterfactual_scorer_scene_ordering(self):
        interval = 0.5
        t = torch.arange(1, 6, dtype=torch.float32) * interval
        # 4 candidates: 0=hold, 1=straight cruise, 2=left detour (y=+2.5), 3=extreme offroad (y=+5.5)
        means = torch.zeros(4, 5, 3)
        means[1, :, 0] = 5.0 * t
        ramp = (t / 1.5).clamp(0.0, 1.0)
        s_curve = ramp * ramp * (3.0 - 2.0 * ramp)
        means[2, :, 0] = 4.5 * t
        means[2, :, 1] = 3.2 * s_curve
        means[3, :, 0] = 4.5 * t
        means[3, :, 1] = 5.5 * s_curve
        route = torch.zeros(20, 2)
        route[:, 0] = torch.arange(20, dtype=torch.float32) * 1.5
        mask = torch.ones(20, dtype=torch.bool)
        ego_ext = np.array([2.2, 0.95], dtype=np.float32)

        # Case 1: Open road -> straight > detour > hold > offroad
        u_open = v3.score_candidates_cf(means, route, mask, dict(actors=np.zeros((0, 9), np.float32), ego_ext=ego_ext, v_legal=8.0), interval)
        self.assertGreater(u_open[1].item(), u_open[2].item())
        self.assertGreater(u_open[2].item(), u_open[0].item())
        self.assertGreater(u_open[0].item(), u_open[3].item())

        # Case 2: Static obstacle directly ahead at x=10.5m, y=0 -> detour > hold > straight(crash)
        obs = np.array([[10.5, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.9, 0.0]], dtype=np.float32)
        u_block = v3.score_candidates_cf(means, route, mask, dict(actors=obs, ego_ext=ego_ext, v_legal=8.0), interval)
        self.assertGreater(u_block[2].item(), u_block[0].item())
        self.assertGreater(u_block[0].item(), u_block[1].item())

        # Case 3: Both lanes blocked (static ahead + oncoming car on left) -> hold wins
        obs2 = np.array([
            [10.5, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.9, 0.0],
            [14.0, 3.0, -3.0, 0.0, -1.0, 0.0, 2.0, 0.9, 0.0],
        ], dtype=np.float32)
        u_both = v3.score_candidates_cf(means, route, mask, dict(actors=obs2, ego_ext=ego_ext, v_legal=8.0), interval)
        self.assertEqual(int(u_both.argmax().item()), 0)

        # Case 4: Red light (v_legal=0) -> hold wins over straight cruise
        u_red = v3.score_candidates_cf(means, route, mask, dict(actors=np.zeros((0, 9), np.float32), ego_ext=ego_ext, v_legal=0.0), interval)
        self.assertGreater(u_red[0].item(), u_red[1].item() + 1.0)

    def test_v3_reward_sign_flip_and_meta_connectivity(self):
        cfg = make_v3_cfg("meta")
        torch.manual_seed(0)
        policy = Policy(SmallV3Planner(), cfg).eval()
        learner = Learner(policy, cfg)
        params = policy.parameters_for_update()
        cache = policy.planner.example_cache(6)

        ep_pos = make_v3_episode(policy, params, cache, 0, sign=+1.0)
        ep_neg = make_v3_episode(policy, params, cache, 0, sign=-1.0)
        ep_flat = make_v3_episode(policy, params, cache, 0, flat=True)

        f_pos, _, _, _ = learner.inner_update(params, learner.rule_state, learner.inner_state, ep_pos)
        f_neg, _, _, _ = learner.inner_update(params, learner.rule_state, learner.inner_state, ep_neg)
        f_flat, _, _, _ = learner.inner_update(params, learner.rule_state, learner.inner_state, ep_flat)

        # Sign flip must reverse selector/calibration direction
        d_pos = (f_pos["heads.calibration"] - params["heads.calibration"]).flatten()
        d_neg = (f_neg["heads.calibration"] - params["heads.calibration"]).flatten()
        cos = torch.nn.functional.cosine_similarity(d_pos, d_neg, dim=0).item()
        self.assertLess(cos, -0.5, f"Expected opposite post-Adam calibration update under sign flip, got cos={cos}")

        # Full cycle must update BOTH Disco103 meta_net AND MetaAdapter
        before_adapter = [p.detach().clone() for p in learner.rule.adapter.parameters()]
        before_disco = [p.detach().clone() for p in learner.rule.meta_net.parameters()]
        res = learner.cycle(lambda i, p: make_v3_episode(policy, p, policy.planner.example_cache(6), i))
        self.assertGreater(res["meta_grad"], 0.0)
        self.assertGreater(res["meta_update"], 0.0)
        adapter_diff = sum((p - b).norm().item() for p, b in zip(learner.rule.adapter.parameters(), before_adapter))
        disco_diff = sum((p - b).norm().item() for p, b in zip(learner.rule.meta_net.parameters(), before_disco))
        self.assertGreater(adapter_diff, 0.0)
        self.assertGreater(disco_diff, 0.0)

    def test_v3_checkpoint_save_resume_and_ac_isolation(self):
        # AC must not create or depend on MetaAdapter
        cfg_ac = make_v3_cfg("ac")
        p_ac = Policy(SmallV3Planner(), cfg_ac).eval()
        l_ac = Learner(p_ac, cfg_ac)
        res_ac = l_ac.cycle(lambda i, p: make_v3_episode(p_ac, p, p_ac.planner.example_cache(5), i))
        self.assertGreater(res_ac["planner_update"], 0.0)
        self.assertNotIn("meta_update", res_ac)

        # Meta save & resume reproduces exact next step
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_v3_cfg("meta", logdir=tmp)
            torch.manual_seed(42)
            p1 = Policy(SmallV3Planner(), cfg).eval()
            l1 = Learner(p1, cfg)
            spec = dict(identity=checkpoint.identity(cfg), training=checkpoint.training_spec(cfg))
            l1.cycle(lambda i, p: make_v3_episode(p1, p, p1.planner.example_cache(5), i))
            ckpt = Path(tmp) / "latest.pt"
            checkpoint.save(ckpt, l1, spec)

            torch.manual_seed(42)
            p2 = Policy(SmallV3Planner(), cfg).eval()
            l2 = Learner(p2, cfg)
            checkpoint.resume(ckpt, l2, spec)
            for a, b in zip(l1.rule.adapter.parameters(), l2.rule.adapter.parameters()):
                torch.testing.assert_close(a, b)


if __name__ == "__main__":
    unittest.main()
