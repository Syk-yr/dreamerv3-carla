"""An independent 5-mode planner exercises the same learner and checkpoint path."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from torch import nn

from discorl import checkpoint
from discorl.check import probe_meta_xy, sample_episode
from discorl.config import settings
from discorl.core import utils
from discorl.learner import Learner, query_objective
from discorl.planner import Planner, Plans
from discorl.policy import Policy, bounded_target


class SmallPlanner(Planner):
    modes, width, horizon, interval = 5, 12, 4, .4

    def __init__(self):
        super().__init__()
        self.generator = nn.Linear(self.width, 3 * self.horizon)
        self.base = deepcopy(self.generator).requires_grad_(False)

    def encode(self, frame):
        return {"features": frame["features"].detach()}

    def example_cache(self, n):
        return self.encode({"features": torch.randn(n, self.modes, self.width)})

    def forward(self, cache):
        x = cache["features"]
        means = self.generator(x).reshape(len(x), self.modes, self.horizon, 3)
        reference = self.base(x).reshape_as(means)
        prior = means[..., 0].mean(-1) - means[..., 1].square().mean(-1)
        return Plans(means, reference, prior, x.mean(1), x)


def fixture(mode="meta", source=None, planner_type=SmallPlanner):
    torch.manual_seed(392)
    _, cfg = settings(["device=cpu", f"mode={mode}"])
    cfg.agent[cfg.planner].kwargs.pop("checkpoint")
    cfg.rule_from = source
    policy = Policy(planner_type(), cfg)
    return Learner(policy, cfg)


def run_cycle(learner):
    def collect(i, params):
        policy = learner.policy
        return sample_episode(policy, params, policy.planner.example_cache(2 + i % 3), i, i % 2 == 0)
    return learner.cycle(collect)


class LearningTests(unittest.TestCase):
    def test_two_supports_and_independent_query(self):
        learner = fixture()
        learner.cfg.xy_cost = .05
        base = deepcopy(learner.policy.planner.base.state_dict())
        result = run_cycle(learner)
        self.assertGreater(result["planner_update"], 0)
        self.assertGreater(result["meta_update"], 0)
        self.assertEqual(result["meta_connected"], 42)
        self.assertGreater(result["mode_generator_grad"], 0.)
        self.assertGreater(result["xy_generator_grad"], 0.)
        self.assertLessEqual(abs(result["generator_grad_cosine"]), 1.)
        self.assertLess(result["rho_error"], 1e-4)
        self.assertEqual([e["decisions"] for e in result["episodes"]], [1, 2, 3])
        for k, v in learner.policy.planner.base.state_dict().items():
            torch.testing.assert_close(v, base[k], atol=0, rtol=0)

    def test_meta_path_through_xy_without_selector(self):
        learner = fixture()
        cache = learner.policy.planner.example_cache(5)
        self.assertGreater(probe_meta_xy(learner, cache), 0.)

    def test_disconnected_prior_is_detected(self):
        class DetachedPrior(SmallPlanner):
            def forward(self, cache):
                plans = super().forward(cache)
                plans.prior = plans.prior.detach()
                return plans

        with self.assertRaisesRegex(ValueError, "Disconnected planner"):
            run_cycle(fixture(planner_type=DetachedPrior))

    def test_actor_critic_is_independent_of_learned_targets(self):
        first, second = fixture("ac"), fixture("ac")
        for param in second.rule.meta_net.parameters():
            param.zero_()
        for learner in (first, second):
            torch.manual_seed(13)
            metrics = run_cycle(learner)
            self.assertIn("ac_policy", metrics)
            self.assertNotIn("pi_kl", metrics)
            self.assertNotIn("meta_update", metrics)
            self.assertGreater(metrics["planner_update"], 0.)
        for a, b in zip(first.policy.parameters(), second.policy.parameters()):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_transfer_uses_only_meta_network(self):
        class OtherPlanner(SmallPlanner):
            modes, width, horizon = 7, 16, 3

        source = fixture()
        run_cycle(source)
        with TemporaryDirectory() as d:
            path = Path(d) / "learned.pt"
            checkpoint.save(path, source, dict(identity={}, training={}))
            target = fixture("frozen", str(path), OtherPlanner)
            untouched = fixture("frozen", None, OtherPlanner)
            self.assertEqual(target.step, 0)
            self.assertEqual(target.inner_state.count, 0)
            for a, b in zip(source.rule.meta_net.parameters(), target.rule.meta_net.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            for a, b in zip(target.policy.parameters(), untouched.policy.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            self.assertGreater(run_cycle(target)["planner_update"], 0.)

    def test_disco_moves_generator_with_conditional_support_disabled(self):
        learner = fixture()
        self.assertEqual(learner.cfg.xy_cost, 0.)
        result = run_cycle(learner)
        self.assertEqual(result["xy_generator_grad"], 0.)
        self.assertGreater(result["mode_generator_grad"], 0.)
        self.assertGreater(result["planner_update"], 0.)
        self.assertGreater(result["meta_update"], 0.)

    def test_frozen_rule_data_and_inner_update_match(self):
        meta = fixture()
        frozen = fixture("frozen")
        weights = deepcopy(frozen.rule.meta_net.state_dict())
        torch.manual_seed(3)
        run_cycle(meta)
        torch.manual_seed(3)
        result = run_cycle(frozen)
        self.assertNotIn("meta_update", result)
        self.assertGreater(result["planner_update"], 0.)
        for k, p in frozen.rule.meta_net.state_dict().items():
            torch.testing.assert_close(p, weights[k], atol=0, rtol=0)
        for k, p in frozen.policy.state_dict().items():
            torch.testing.assert_close(p, meta.policy.state_dict()[k], atol=1e-7, rtol=1e-6)

    def test_resume_reproduces_next_update(self):
        learner = fixture()
        run_cycle(learner)
        spec = dict(identity=checkpoint.identity(learner.cfg), training=checkpoint.training_spec(learner.cfg))
        with TemporaryDirectory() as d:
            path = Path(d) / "latest.pt"
            checkpoint.save(path, learner, spec)
            continuous = run_cycle(learner)
            resumed = fixture()
            checkpoint.resume(path, resumed, spec)
            result = run_cycle(resumed)
            self.assertEqual(result, continuous)
            for a, b in zip(learner.rule.meta_net.parameters(), resumed.rule.meta_net.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            for a, b in zip(learner.policy.parameters(), resumed.policy.parameters()):
                torch.testing.assert_close(a, b, rtol=0, atol=0)
            with self.assertRaises(ValueError):
                checkpoint.read(path, dict(spec["identity"], mode="frozen"))
            with self.assertRaises(ValueError):
                checkpoint.resume(path, resumed, dict(spec, training={}))

    def test_disallow_stale_coordinates_and_behavior(self):
        learner = fixture()
        policy = learner.policy
        params = policy.parameters_for_update()
        ep = sample_episode(policy, params, policy.planner.example_cache(3), 0)
        plans, output = policy.run(params, ep.cache)
        ep.check_policy(plans, output)
        ep.means = ep.means + .1
        with self.assertRaisesRegex(AssertionError, "Proposal drift"):
            ep.check_policy(plans, output)
        ep.means = plans.means[:-1].detach()
        ep.behavior = ep.behavior * 3.
        with self.assertRaisesRegex(AssertionError, "Behavior distribution"):
            ep.check_policy(plans, output)
        ep.terminal[0] = True
        with self.assertRaisesRegex(ValueError, "single"):
            ep.validate()

    def test_overlap_does_not_commit_partial_cycle(self):
        learner = fixture()
        policy = learner.policy
        before = deepcopy(policy.state_dict())
        with self.assertRaisesRegex(ValueError, "overlap"):
            learner.cycle(lambda i, p: sample_episode(policy, p, policy.planner.example_cache(3), 1))
        self.assertEqual(learner.step, 0)
        self.assertEqual(learner.inner_state.count, 0)
        for k, p in policy.state_dict().items():
            torch.testing.assert_close(before[k], p, atol=0, rtol=0)

    def test_conditional_density_and_gradient(self):
        learner = fixture()
        policy = learner.policy
        means = torch.randn(3, 5, 4, 3, requires_grad=True)
        chosen = torch.tensor([0, 1, 2])
        target = utils.batch_lookup(means.detach(), chosen).clone()
        target[..., 0] += .1
        logp = policy.xy_log_prob(means, chosen, target)
        delta = target[..., :2] - utils.batch_lookup(means, chosen)[..., :2]
        diff = torch.diff(delta, dim=1, prepend=torch.zeros_like(delta[:, :1]))
        expected = torch.distributions.Normal(0., policy.std).log_prob(diff).sum((-1, -2))
        torch.testing.assert_close(logp, expected)
        grad, = torch.autograd.grad(logp.mean(), means)
        self.assertGreater(grad[0, 0].abs().sum(), 0.)
        self.assertEqual(grad[0, 1:].abs().sum(), 0.)
        self.assertEqual(grad[..., 2].abs().sum(), 0.)

    def test_query_depends_on_observed_return(self):
        learner = fixture()
        policy = learner.policy
        params = policy.parameters_for_update()
        ep = sample_episode(policy, params, policy.planner.example_cache(4), 0)
        plans, outputs = policy.run(params, ep.cache)
        ep.rewards.fill_(0.)
        ep.rewards[-1] = 1.
        _, adv = query_objective(policy, ep, plans, outputs)
        self.assertAlmostEqual(float(adv[0]), .997 ** 10, places=4)
        ep.rewards[-1] = -1.
        _, opposite = query_objective(policy, ep, plans, outputs)
        self.assertLess(float(opposite[0]), 0.)
        self.assertFalse(opposite.requires_grad)

    def test_bounded_preference_preserves_flat_prior(self):
        prior = torch.randn(6, 5)
        target = bounded_target(torch.zeros_like(prior), prior, .5, .25)
        torch.testing.assert_close(target, prior / .5)
        rule = torch.randn_like(prior, requires_grad=True)
        changed = bounded_target(rule, prior, .5, .25)
        self.assertLessEqual(float((changed * .5 - prior).abs().max()), .250001)
        shifted = bounded_target(rule + 3., prior, .5, .25)
        torch.testing.assert_close(shifted, changed)
        self.assertGreater(torch.autograd.grad(changed[:, 0].sum(), rule)[0].norm(), 0.)
