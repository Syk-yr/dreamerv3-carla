"""Regression tests for credit assignment on a second, small planner."""
from types import SimpleNamespace
import unittest

import torch

from discorl import checkpoint, credit
from discorl.check import probe_meta_xy, sample_episode
from discorl.config import settings
from discorl.core.value_fns.value_utils import paired_expectation, stable_parabolic
from discorl.learner import Learner
from discorl.policy import Policy
from discorl.tests.test_learning import SmallPlanner
from discorl.traffic import paired_order


def make(mode="meta"):
    torch.manual_seed(142)
    _, cfg = settings(["device=cpu", "discorl=credit", f"mode={mode}"])
    cfg.agent[cfg.planner].kwargs.pop("checkpoint")
    return Policy(SmallPlanner(), cfg), cfg


class TestCredit(unittest.TestCase):
    def test_guided_and_released_weights_use_separate_folders(self):
        _, train = settings(["discorl=guided"])
        _, check = settings(["eval", "discorl=guided"])
        _, release = settings(["eval", "discorl=release"])
        _, dense = settings(["eval", "discorl=guided", "traffic=dense"])
        self.assertEqual((train.steps, train.traffic, train.actor_beta1), (12, "mixed", .5))
        self.assertEqual((check.traffic, release.traffic, dense.traffic), ("standard", "standard", "dense"))
        self.assertEqual(train.logdir, check.logdir)
        self.assertNotEqual(release.logdir, check.logdir)
        self.assertIn("/s1002/meta", release.logdir)
        self.assertEqual(list(train.towns), ["Town12", "Town15"])
        self.assertEqual(list(release.towns), ["Town13"])
        with self.assertRaisesRegex(ValueError, "for evaluation"):
            settings(["discorl=release"])
        with self.assertRaisesRegex(ValueError, "mixed"):
            settings(["eval", "discorl=guided", "traffic=mixed"])

    def test_symmetric_critic_is_exactly_neutral(self):
        for n in (8, 601):
            support = torch.linspace(-300.,300.,n)
            logits = (-.5 * (support / 1.5).square()).clamp_min(-16.)
            q = paired_expectation(logits.expand(29, n),300.)
            self.assertEqual(q.abs().max(), 0.)
            logits = torch.randn(7,n)
            ref = (logits.double().softmax(-1) * torch.linspace(-300.,300.,n,dtype=torch.double)).sum(-1)
            torch.testing.assert_close(paired_expectation(logits,300.),ref.float(),atol=2e-5,rtol=1e-5)
        v = torch.tensor([-1e-6, -1e-8, 0., 1.e-8, 1e-6, .1, 10.],requires_grad=True)
        origin = stable_parabolic(v)
        self.assertTrue((origin.diff() > 0).all())
        slope, = torch.autograd.grad(origin.sum(),v)
        self.assertAlmostEqual(slope[2].item(),1./.501,places=5)
        back = origin / (torch.sqrt(1.+origin.abs())+1.) + .001 * origin
        torch.testing.assert_close(back,v,atol=1.e-12,rtol=1.e-6)

    def test_direction_and_meta_dependency(self):
        logits = torch.tensor([[1., -2., 3.], [-2., 2., 3.]], requires_grad=True)
        raw = torch.tensor([[.1, .3, -.2], [-.1, .1, .3]], requires_grad=True)
        actions = torch.tensor([1, 0])
        gain = credit.signed_gain(raw, logits, actions)
        self.assertTrue(((.5 < gain) & (gain < 1.5)).all())
        torch.testing.assert_close(gain, credit.signed_gain(raw + 3, logits, actions))
        self.assertFalse(credit.signed_gain(raw, logits, actions, unit=True).requires_grad)
        loss = credit.signed_actor(logits, actions, torch.tensor([1., -1.]), gain)
        grad, = torch.autograd.grad(loss.sum(), logits, create_graph=True)
        self.assertLess(grad[0, 1], 0.)
        self.assertGreater(grad[1, 0], 0.)
        outer, = torch.autograd.grad(grad.square().sum(), raw)
        self.assertGreater(outer.norm(), 0.)

    def test_controller_speed_and_braking_direction(self):
        times = torch.arange(1, 9) * .5
        path = torch.zeros(2, 2, 8, 3)
        path[:, 0, :, 0], path[:, 1, :, 0] = times * 2., times * 6.
        path[..., 5:, 0] = 500.  # Outside the HR preview at the first tick.
        torch.testing.assert_close(credit.tracking_speed(path, .5), torch.tensor([[2., 6.], [2., 6.]]))
        for target, sign in ((0., -1.), (8., 1.)):
            logits = torch.zeros(2, 2, requires_grad=True)
            ep = SimpleNamespace(safe_speed=torch.full((2,), target))
            cost = credit.speed_loss(ep, path.requires_grad_(), logits, .5)
            selector, generator = torch.autograd.grad(cost, (logits, path))
            self.assertGreater(sign * selector[0, 0], 0.)
            self.assertGreater(generator[..., :5, :2].norm(), 0.)
            self.assertEqual(generator[..., 5:, :].norm(), 0.)
            self.assertEqual(generator[..., 2].norm(), 0.)

    def test_paired_order_and_rare_family(self):
        names = ["Accident", "ParkedObstacle", "VehicleTurningRoute", "ConstructionObstacle",
                 "SignalizedJunctionLeftTurn", "HardBreakRoute"]
        tasks = [dict(route_id=i, scenario_type=n) for i, n in enumerate(names)]
        def pick(cycle, substep):
            return paired_order(tasks, ([0, 1, 2], [3, 4, 5]), 9, 2, cycle, substep)[0]
        query = [pick(c, 2) for c in range(3)]
        self.assertEqual(sorted(query), [3, 4, 5])
        for c, q in enumerate(query):
            supp = [pick(c, 0), pick(c, 1)]
            self.assertEqual(len(set(supp)), 2)
            self.assertTrue(set(supp) <= {0, 1, 2})
            if q == 3:
                self.assertEqual(set(supp), {0, 1})
            if q == 4:
                self.assertEqual(supp[0], 2)

    def test_identity_at_initialization_and_meta_gradient(self):
        policy, cfg = make()
        planner = policy.planner
        cache = planner.example_cache(8)
        plans, out = policy(cache)
        torch.testing.assert_close(out["logits"], plans.prior / cfg.temperature)
        self.assertGreater(out["q"].softmax(-1)[..., 296:305].sum(-1).min(), .98)
        learner = Learner(policy, cfg)
        self.assertGreater(probe_meta_xy(learner, cache), 0.)
        def episode(i, params):
            ep = sample_episode(policy, params, planner.example_cache(4), i)
            ep.safe_speed = torch.tensor([6., 3., 0.])
            return ep
        metrics = learner.cycle(episode)
        self.assertTrue(0 < metrics["episode_weight"] < 1.)
        self.assertGreater(metrics["calibration_norm"], 0)
        self.assertGreater(metrics["speed_loss"], 0)
        self.assertGreater(metrics["meta_update"], 0)
        self.assertLess(metrics["rho_error"], 1.e-4)

    def test_label_only_control_is_independent_of_reward(self):
        policy, cfg = make("aux")
        learner = Learner(policy, cfg)
        params = policy.parameters_for_update()
        ep = sample_episode(policy, params, policy.planner.example_cache(6), 0)
        def update():
            return learner.inner_update(params, learner.rule_state, learner.inner_state, ep)[0]
        pos = update()
        ep.rewards.neg_()
        neg = update()
        for k in pos:
            torch.testing.assert_close(pos[k], neg[k], atol=0., rtol=0.)
        self.assertGreater(pos["heads.calibration"].norm(), 0.)
        torch.testing.assert_close(pos["heads.q.weight"], params["heads.q.weight"])
        ep.safe_speed.zero_()
        self.assertFalse(torch.equal(pos["heads.calibration"], update()["heads.calibration"]))

    def test_actor_momentum_preserves_critic_state(self):
        from discorl.core import optimizers
        from discorl.learner import actor_step
        opt = SimpleNamespace(inner=optimizers.Adam(learning_rate=1.,b1=.9),
                              actor_opt=optimizers.Adam(learning_rate=1.,b1=.5))
        initial = dict(action=torch.zeros(3),critic=torch.zeros(3))
        state = opt.inner.init(initial)
        first = {k:v+1. for k,v in initial.items()}
        second = {k:v-1. for k,v in initial.items()}
        _,s1 = actor_step(["action"],opt,first,state)
        upd,s2 = actor_step(["action"],opt,second,s1)
        for key,optimizer in [("action",opt.actor_opt),("critic",opt.inner)]:
            _,a = optimizer.update(first,state)
            u,b = optimizer.update(second,a)
            torch.testing.assert_close(u[key],upd[key])
            torch.testing.assert_close(b.mu[key],s2.mu[key])
            torch.testing.assert_close(b.nu[key],s2.nu[key])
        self.assertGreater(upd["action"][0],upd["critic"][0])

    def test_different_checkpoint_identity(self):
        _, cfg = make()
        _, old = settings(["discorl=legacy", "device=cpu"])
        old.agent[old.planner].kwargs.pop("checkpoint")
        self.assertNotEqual(checkpoint.identity(cfg)["format"], checkpoint.identity(old)["format"])
        self.assertNotEqual(checkpoint.training_spec(cfg)["protocol"], checkpoint.training_spec(old)["protocol"])
        self.assertEqual(checkpoint.identity(old)["format"], "hr-discorl-v1")
