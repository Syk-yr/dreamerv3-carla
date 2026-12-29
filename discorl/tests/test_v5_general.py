"""Unit & CUDA integration tests for DiscoRL-V5.1 general fine-tuning fixes."""
import unittest

import numpy as np
import torch

from discorl import checkpoint, credit, v3
from discorl.config import settings
from discorl.core import utils
from discorl.learner import Learner, trust_loss
from discorl.planner import build_planner
from discorl.policy import Policy
from discorl.rollout import Episode


def _synthetic_episode(policy, params, steps=8, sign=1.0):
    planner = policy.planner
    base_cache = planner.example_cache(steps + 1)
    with torch.no_grad():
        plans, out = policy.run(params, base_cache)
    logits = out["logits"][:-1].detach()
    actions = torch.arange(steps, device=logits.device) % policy.modes
    sampled = utils.batch_lookup(plans.means[:-1], actions).detach().clone()
    sampled[..., :2] += 0.03 * sign
    rewards = torch.full((steps,), 2.0 * sign, device=logits.device)
    discounts = torch.full((steps,), 0.95, device=logits.device)
    terminal = torch.zeros(steps, dtype=torch.bool, device=logits.device)
    terminal[-1] = True
    cf_scores = torch.linspace(-1.0, 1.0, policy.modes, device=logits.device)[None].expand(steps, -1) * sign
    occ = torch.zeros_like(out["occupancy"][:-1].detach()) if policy.expanded else None
    ep = Episode(
        cache=base_cache,
        actions=actions,
        sampled=sampled,
        behavior=logits,
        means=plans.means[:-1].detach(),
        rewards=rewards,
        terminal=terminal,
        discounts=discounts,
        stats=dict(town="Town12", route=101, decisions=steps, ticks=steps * 5,
                   outcome="completed", completion=1.0, family="none"),
        used_knots=torch.full((steps,), planner.horizon, dtype=torch.long, device=logits.device),
        occupancy=occ,
        cf_scores=cf_scores,
    )
    return ep


class TestV5GeneralInvariants(unittest.TestCase):
    def test_open_road_detour_neutralization_preserves_blocked_lane_check(self):
        means = torch.zeros(23, 8, 3)
        for k in range(20):
            means[k, :, 0] = torch.arange(1, 9, dtype=torch.float32) * 2.0
        means[21, :, 0] = torch.arange(1, 9, dtype=torch.float32) * 2.0
        means[21, :, 1] = 3.2
        means[22, :, 0] = torch.arange(1, 9, dtype=torch.float32) * 2.0
        means[22, :, 1] = -3.2
        route = torch.stack((torch.arange(32, dtype=torch.float32), torch.zeros(32)), -1)
        mask = torch.ones(32, dtype=torch.bool)
        road = np.ones((12, 9), dtype=np.float32)
        road[:, 0] = 0.0  # right edge off-road
        road[:, -1] = 0.0  # left edge off-road
        truth_open = dict(actors=np.zeros((0, 9), np.float32), ego_ext=np.array([2.2, 0.95], np.float32),
                          side_drivable=np.array([0.0, 0.0], np.float32), v_legal=8.0, lane_grid=road)
        u_open = v3.score_candidates_cf(means, route, mask, truth_open, 0.5,
                                        native_modes=20, v5_yield_margin=True, v5_general=True)
        # On open road, unused detour slots are neutralized to native_mean (no global negative bias)
        torch.testing.assert_close(u_open[21], u_open[:20].mean())
        torch.testing.assert_close(u_open[22], u_open[:20].mean())

        # When straight lane IS blocked, off-road detour is still penalized vs drivable detour
        road2 = np.ones((12, 9), dtype=np.float32)
        road2[:, :2] = 0.0  # right off-road, left drivable
        obs = np.array([[8.0, 0.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.9, 0.0]], dtype=np.float32)
        truth_blk = dict(actors=obs, ego_ext=np.array([2.2, 0.95], np.float32),
                         side_drivable=np.array([1.0, 0.0], np.float32), v_legal=8.0, lane_grid=road2)
        u_blk = v3.score_candidates_cf(means, route, mask, truth_blk, 0.5,
                                       native_modes=20, v5_yield_margin=True, v5_general=True)
        self.assertGreater(u_blk[21].item(), u_blk[22].item() + 0.5)

    def test_trust_loss_deadzone_frees_interior_and_bounds_exterior(self):
        ref = torch.zeros(4, 20, 8, 3)
        small = ref.clone()
        small[..., 0] = 0.08  # well inside 0.2..1.6m tube
        big = ref.clone()
        big[..., 0] = 2.5     # outside tube
        old_small, _ = trust_loss(small, ref, 0.5, v5_general=False)
        new_small, viol_s = trust_loss(small, ref, 0.5, v5_general=True)
        new_big, viol_b = trust_loss(big, ref, 0.5, v5_general=True)
        self.assertLess(new_small.item(), old_small.item() * 0.1)
        self.assertEqual(viol_s.item(), 0.0)
        self.assertGreater(viol_b.item(), 0.9)
        self.assertGreater(new_big.item(), new_small.item() * 100.0)

    def test_identity_isolates_v5_general_from_v5_0(self):
        _, c0 = settings(["train", "planner=dinodrift", "discorl=v5_dinodrift", "use_maneuvers=true"])
        _, c1 = settings(["train", "planner=dinodrift", "discorl=v5_general", "use_maneuvers=true"])
        self.assertNotEqual(checkpoint.identity(c0), checkpoint.identity(c1))
        self.assertTrue(checkpoint.identity(c1)["planner"].get("v5_general"))
        self.assertNotIn("v5_general", checkpoint.identity(c0)["planner"])


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for real DinoDrift-HR V5.1 tests")
class TestV5GeneralDinoDriftCUDA(unittest.TestCase):
    def test_unsaturation_zero_parity_and_disco_gain(self):
        for expanded, scope in ((False, "final_layer"), (True, "last_block")):
            _, cfg = settings([
                "train", "planner=dinodrift", "discorl=v5_general", "mode=frozen",
                f"use_maneuvers={str(expanded).lower()}",
                f"agent.dinodrift.kwargs.tune_scope={scope}",
            ])
            planner = build_planner(cfg.agent.dinodrift, cfg.device)
            policy = Policy(planner, cfg).to(cfg.device).eval()
            params = policy.parameters_for_update()
            self.assertEqual(policy.heads.calibration.shape, (credit.NUM_FEATURES, 2))
            self.assertIsNotNone(policy.heads.context_out)

            cache = planner.example_cache(4)
            with torch.no_grad():
                plans, out = policy.run(params, cache)
            # 1. Step-0 exact parity with base prior
            torch.testing.assert_close(plans.means[:, :20], plans.reference[:, :20])
            self.assertEqual(plans.world_features.shape, (4, policy.modes, 4))
            # 2. Un-saturated safety & world-model separation (safety invariant to low cliv_s_safe)
            cache_low_cliv = dict(cache, cliv_s_safe=torch.full_like(cache["cliv_s_safe"], 0.15))
            with torch.no_grad():
                plans_low, _ = policy.run(params, cache_low_cliv)
            torch.testing.assert_close(plans.safety[:, :20], plans_low.safety[:, :20])
            self.assertGreater(plans.safety[:, :20].mean().item(), 0.25)
            # Check caution_gate separates safe vs hazardous plans cleanly
            safe_plans = type(plans)(**{**plans.__dict__, "safety": torch.full_like(plans.safety, 0.92)})
            risk_plans = type(plans)(**{**plans.__dict__, "safety": torch.full_like(plans.safety, 0.55)})
            self.assertLess(credit.caution_gate(safe_plans, native_modes=20).mean().item(), 0.05)
            self.assertGreater(credit.caution_gate(risk_plans, native_modes=20).mean().item(), 0.95)

            # 3. Disco103 reward_gain is actually active (gain_std > 0) vs AC (gain == 1.0)
            ep = _synthetic_episode(policy, params, steps=6, sign=1.0)
            learner = Learner(policy, cfg)
            fast, _, _, m = learner.inner_update(params, learner.rule_state, learner.inner_state, ep)
            self.assertGreater(m["gain_std"], 1e-4, "Disco103 reward_gain must be active in V5.1 frozen mode")
            self.assertLess(m["rho_error"], 1e-4)
            # Verify context_out moved from zero
            self.assertGreater(fast["heads.context_out.weight"].norm().item(), 0.0)
            if scope == "last_block":
                blk_diff = sum((fast[k] - params[k]).norm().item()
                               for k in params if "blocks." in k)
                self.assertGreater(blk_diff, 0.0)

            # 4. AC control keeps gain == 1.0, gain_std == 0.0
            _, cfg_ac = settings([
                "train", "planner=dinodrift", "discorl=v5_general", "mode=ac",
                f"use_maneuvers={str(expanded).lower()}",
                f"agent.dinodrift.kwargs.tune_scope={scope}",
            ])
            learner_ac = Learner(policy, cfg_ac)
            _, _, _, m_ac = learner_ac.inner_update(params, learner_ac.rule_state, learner_ac.inner_state, ep)
            self.assertAlmostEqual(m_ac["gain"], 1.0, places=6)
            self.assertAlmostEqual(m_ac["gain_std"], 0.0, places=6)

    def test_sign_flip_cosine_v5_general(self):
        _, cfg = settings([
            "train", "planner=dinodrift", "discorl=v5_general", "mode=frozen",
            "use_maneuvers=true", "agent.dinodrift.kwargs.tune_scope=last_block",
        ])
        planner = build_planner(cfg.agent.dinodrift, cfg.device)
        policy = Policy(planner, cfg).to(cfg.device).eval()
        params = policy.parameters_for_update()
        ep_pos = _synthetic_episode(policy, params, steps=8, sign=1.0)
        ep_neg = Episode(
            cache=ep_pos.cache, actions=ep_pos.actions, sampled=ep_pos.sampled,
            behavior=ep_pos.behavior, means=ep_pos.means, rewards=-ep_pos.rewards,
            terminal=ep_pos.terminal, discounts=ep_pos.discounts,
            stats=ep_pos.stats, used_knots=ep_pos.used_knots,
            occupancy=ep_pos.occupancy, cf_scores=-ep_pos.cf_scores,
        )
        l_pos = Learner(policy, cfg)
        f_pos, _, _, _ = l_pos.inner_update(params, l_pos.rule_state, l_pos.inner_state, ep_pos)
        l_neg = Learner(policy, cfg)
        f_neg, _, _, _ = l_neg.inner_update(params, l_neg.rule_state, l_neg.inner_state, ep_neg)
        for prefix in ("heads.context_out", "heads.delta", "heads.calibration", "planner.model.planner.generator"):
            dp = torch.cat([(f_pos[k] - params[k]).flatten() for k in params if k.startswith(prefix)])
            dn = torch.cat([(f_neg[k] - params[k]).flatten() for k in params if k.startswith(prefix)])
            cos = torch.nn.functional.cosine_similarity(dp, dn, dim=0).item()
            print(f"v5_general sign_flip {prefix}: cos={cos:+.4f}", flush=True)
            self.assertLess(cos, -0.5, f"{prefix} failed sign-flip cosine: {cos}")


if __name__ == "__main__":
    unittest.main()
