"""Regression tests for the two-stage dense-replay experiment."""
import copy
import unittest
import numpy as np
import torch

import disco_dense as dense
from disco_w4s_learner import CausalLookaheadRolloutBuffer, MultiEnvCausalBufferPool
from test_w4s_disco_pipeline import _make_dummy_step
from w4s_policy import policy_residual


def step(i, version=0, **kwargs):
    r = _make_dummy_step(float(i), 0, np.zeros(64, dtype=np.float32), is_first_step=i == 0)
    return dict(r, policy_version=version, **kwargs)


def scene():
    # At t=2s the risky trajectory grazes the front of a parked car.
    # Slots 1..63 provide alternatives, some with forward motion.
    a = torch.zeros(1, 9, 24, 5)
    a[0, :, 0] = torch.tensor([8., 0., 0., 2., 1.])
    mask = a[..., 3] > 0.
    traj = torch.zeros(1, 64, 8, 3)
    traj[0, 0, :4, 0] = torch.tensor([1., 2., 3., 3.7])
    traj[0, 1, :4, 0] = torch.tensor([.8, 1.4, 2., 2.8])
    score = torch.linspace(1., -1., 64).reshape(1, -1)
    data = dict(reactive_boxes=a, reactive_bmask=mask,
                reactive_step_mask=torch.ones(1, 8, dtype=torch.bool),
                realized_ego_traj=traj[:, 1].clone(),
                drivable_patch=torch.ones((1, 120, 100), dtype=torch.uint8),
                **{k: torch.tensor([ok]) for k, ok in
                   (("event_ahead", False), ("valid_transition", True), ("stop_in_window", False),
                    ("progress_valid", True), ("drivable_valid", True))})
    return dict(proposals=traj.requires_grad_(), total_utility=score.requires_grad_(),
                j_phys=torch.zeros_like(score, requires_grad=True)), data


class DenseTest(unittest.TestCase):
    def test_events_do_not_leak_past_their_clock_or_the_route(self):
        buf = CausalLookaheadRolloutBuffer()
        for i in range(10):
            buf.push_step(step(i, safety_event=i == 5))
        buf.finish_episode()
        seg = buf.segments[0]
        self.assertEqual([i for i in range(10) if seg[i]["event_ahead"]], [2, 3, 4, 5])
        buf.push_step(step(0))
        buf.amend_last_step_terminal(-10., safety_event=True)
        buf.finish_episode()
        self.assertTrue(buf.segments[-1][0]["event_ahead"])
        self.assertFalse(buf.segments[-1][0]["moving"])
        self.assertTrue(dense.safety_event({"collision": True}))
        self.assertFalse(dense.safety_event({"route_completed": True, "timeout": True}))

    def test_no_doubled_or_stale_windows_and_weights(self):
        pool = MultiEnvCausalBufferPool(6, unroll_length=4)
        rng = np.random.default_rng(785)
        for e in range(6):
            for i in range(1 + e % 4):
                pool.push_step(e, step(i, version=0 if e == 4 else 30, safety_event=e == 2))
            pool.finish_episode(e)
        # e=4 is outside the replay horizon; e=5 is the fresh segment.
        counts = np.zeros(6)
        means = []
        for _ in range(3000):
            draw = dense.draw_recent(pool, 4, 5, -1, 10, rng=rng)
            ids = [s[0]["env_id"] for s in draw.segments]
            self.assertEqual(len(set(ids)), 4)
            self.assertEqual(ids[0], 5)
            self.assertNotIn(4, ids)
            counts[ids] += 1
            means.append(sum(c * i * dense.window_info(s)[0]
                             for i, c, s in zip(ids, draw.coefficients, draw.segments)))
        self.assertGreater(counts[2], counts[1])
        self.assertTrue((counts[[0, 1, 2, 3]] > 0).all())
        # Conditional importance correction targets uniform valid transitions.
        target = 5./4 + .75 * np.average([0, 1, 2, 3], weights=[1, 2, 3, 4])
        self.assertAlmostEqual(np.mean(means), target, delta=.035)
        only = dense.draw_recent(pool, 4, 5, -1, 99)
        self.assertEqual(len(only.segments), 1)
        self.assertEqual(only.coefficients, [.5])
        with self.assertRaises(ValueError):
            dense.draw_recent(pool, 4, 5, -1, None, mix=1.)

    def test_weights_mask_padding(self):
        values = torch.tensor([[2., 5.], [1.e3, 3.]], requires_grad=True)
        loss = dense.weighted_rl_loss(values, torch.tensor([[1., 1.], [0., 1.]]),
                                      torch.tensor([[.5, .25]]))
        self.assertEqual(float(loss), 3.)
        loss.backward()
        torch.testing.assert_close(values.grad, torch.tensor([[.5, .25], [0., .25]]))

    def test_rgb_layout(self):
        from world4scorer_agent import B2D_ORDER, rgb_stack
        rng = np.random.default_rng(5)
        data = {k: (0, rng.integers(0, 256, (15, 25, 4), dtype=np.uint8)) for k in B2D_ORDER}
        old = np.stack([data[k][1][:, :, [2, 1, 0]].copy() for k in B2D_ORDER])
        actual = rgb_stack(data)
        np.testing.assert_array_equal(old, actual)
        self.assertTrue(actual.flags.c_contiguous)

    def test_current_pool_selection_and_coordinates(self):
        out, data = scene()
        margin, flags = dense.selection_loss(out, data)
        self.assertTrue(flags["pair"].item())
        self.assertEqual(flags["pos"].item(), 1)
        self.assertEqual(flags["neg"].item(), 0)
        self.assertTrue(flags["close"].item())
        margin.backward()
        self.assertGreater(float(out["total_utility"].grad[0, 0]), 0.)
        self.assertLess(float(out["total_utility"].grad[0, 1]), 0.)
        self.assertGreater(float(out["j_phys"].grad[0, 0]), 0.)
        self.assertIsNone(out["proposals"].grad)
        ref = out["proposals"].detach().clone()
        loss, flags, stats = dense.generation_loss(out, data, ref)
        loss.backward()
        grad = out["proposals"].grad
        self.assertGreater(float(grad[0, 0, 3, 0]), 0.)
        self.assertEqual(grad[..., 2].count_nonzero(), 0)
        self.assertEqual(grad[:, 1:].count_nonzero(), 0)
        self.assertEqual(stats["generator_repair_points"], 1)
        keep = dense.suppress_unsafe(flags, torch.tensor([[0, 1]]), torch.tensor([[.6, .4]]))
        torch.testing.assert_close(keep, torch.tensor([[0., .4]]))
        # Identical slot IDs do not retain labels after the generator changes.
        out["proposals"] = out["proposals"].detach().roll(1, dims=1)
        self.assertEqual(dense.selection_loss(out, data)[1]["neg"].item(), 1)

    def test_ignore_regulated_stops_stalls_missing_future_and_no_alternative(self):
        for why in ("stop", "not_moving", "tail", "no_safe", "map", "bad_box", "padding"):
            out, frame = scene()
            if why == "stop":
                frame["stop_in_window"].fill_(True)
                frame["progress_valid"].fill_(False)
            if why == "not_moving":
                frame["realized_ego_traj"].zero_()
            if why == "tail":
                frame["reactive_step_mask"][:, 3:] = False
            if why == "no_safe":
                frame["drivable_patch"].zero_()
            if why == "map":
                frame["drivable_valid"].zero_()
            if why == "bad_box":
                frame["reactive_boxes"][..., 0] = float("nan")
            if why == "padding":
                frame["valid_transition"].zero_()
            margin, flags = dense.selection_loss(out, frame)
            self.assertFalse(flags["pair"].item(), why)
            self.assertEqual(float(margin), 0., why)
            if why != "no_safe":
                guard, _, _ = dense.generation_loss(out, frame, out["proposals"].detach())
                self.assertEqual(float(guard), 0., why)

    def test_archive_rechecks_and_roundtrip(self):
        bank = dense.InteractionBank(per_class=2)
        for event in (False, True):
            out, data = scene()
            data["event_ahead"].fill_(event)
            _, flags = dense.selection_loss(out, data)
            bank.observe(data, flags, "s1", "a", step=10)
            bank.observe(data, flags, "s1", "a", step=11)
        self.assertEqual(len(bank), 2)
        self.assertIsNone(bank.sample(8, 35, 24, "cpu"))
        other = dense.InteractionBank()
        other.load_state_dict(copy.deepcopy(bank.state_dict()))
        recovered = other.sample(8, 36, 24, "cpu")
        self.assertEqual(recovered["event_ahead"].sum(), 1)
        self.assertEqual(len(recovered["event_ahead"]), 2)
        self.assertNotIn("rewards", recovered)
        self.assertNotIn("behaviour_agent_out", recovered)

    def test_relative_prior_all_slots_temperatures_and_budgets(self):
        t = torch.tensor([[.35, .60], [.45, .5]])
        ref = torch.linspace(1., .75, 64).expand(2, 2, -1).clone()
        danger = torch.tensor([[False, True], [True, False]])
        valid = torch.tensor([[True, True], [False, True]])
        same, stats = dense.prior_target(torch.zeros_like(ref), ref, t, danger, valid, {})
        torch.testing.assert_close(same, ref / t[..., None])
        self.assertEqual(int(stats["target_critical"]), 1)
        self.assertEqual(int(stats["target_ordinary"]), 2)
        self.assertAlmostEqual(float(stats["target_prior_kl"]), 0., places=6)
        p = torch.zeros_like(ref)
        p[..., -1] = 40.
        p.requires_grad_()
        target, stats = dense.prior_target(p, ref, t, danger, valid, {})
        other, _ = dense.prior_target(p + 3., ref, t, danger, valid, {})
        self.assertFalse(target.requires_grad)
        torch.testing.assert_close(target, other)
        delta = (target * t[..., None] - ref).abs().amax(-1)
        self.assertTrue((delta[valid & ~danger] <= .08001).all())
        self.assertTrue((delta[valid & danger] <= .25001).all())
        self.assertEqual(target[0, 1].argmax().item(), 63)
        self.assertNotEqual(target[0, 0].argmax().item(), 63)
        self.assertTrue((target.softmax(-1) > 0.).all())
        with self.assertRaises(ValueError):
            dense.prior_target(p, ref, t, danger, valid, dict(ordinary_cap=.7))

    def test_unsafe_elite_outside_current_topk(self):
        out, data = scene()
        out["total_utility"] = -out["total_utility"]
        flags = dense.classify(out["proposals"], out["total_utility"], data)
        self.assertFalse(flags["pair"].item())
        idx = torch.tensor([[0, 1]])
        w = dense.suppress_unsafe(flags, idx, torch.tensor([[.5, .5]]))
        torch.testing.assert_close(w, torch.tensor([[0., .5]]))

    def test_joint_centred_residual(self):
        raw = torch.tensor([[.2, .25, .7, -1.]], dtype=torch.float64, requires_grad=True)
        fn = lambda x: policy_residual(x, .25, joint_gradient=True)
        self.assertTrue(torch.autograd.gradcheck(fn, raw))
        torch.testing.assert_close(fn(raw), policy_residual(raw, .25))
        fn(raw).sum().backward()
        self.assertAlmostEqual(float(raw.grad.sum()), 0.)
        raw.grad = None
        loss = dense.residual_loss(raw, .25, torch.tensor([True]))
        loss.backward()
        self.assertGreater(raw.grad[0, 2], 0.)
        self.assertLess(raw.grad[0, 3], 0.)


if __name__ == "__main__":
    unittest.main()
