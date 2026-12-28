"""Action validity and observation/target separation for optional maneuver exploration."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from discorl.credit import reward_gain
from discorl.execution import Continuity, calibrated_cost, entry_log_prior
from discorl.maneuvers import POINTS, Maneuvers, contact, extend, occupied_cells, transforms
from discorl.planner import Plans


class TestManeuvers(unittest.TestCase):
    def test_rule_only_responds_to_reward_differences(self):
        raw = torch.tensor([[.1, -.1],[.1, -.1]], requires_grad=True)
        a = torch.tensor([0,1])
        logits = torch.zeros_like(raw)
        adv = torch.tensor([1., -1.])
        unit = reward_gain(raw - raw, logits, a, adv)
        torch.testing.assert_close(unit, torch.ones_like(unit))
        strong = reward_gain(raw, logits, a, adv)
        self.assertTrue((strong > 1.).all())
        torch.testing.assert_close(strong, reward_gain(raw + 2., logits, a, adv))
        torch.testing.assert_close(2.-strong, reward_gain(raw, logits, a, -adv))
        self.assertGreater(torch.autograd.grad(strong.sum(), raw)[0].norm(),0.)

    def test_side_options_and_native_progress(self):
        step = torch.arange(1,9)*.5
        ref = torch.zeros(1,4,8,3)
        ref[...,0] = torch.tensor([.5,1.,4.,7.])[:,None] * step
        route = torch.zeros(1,32,2)
        route[0,:,0] = torch.arange(32)
        mask = route[...,0] <= 30.
        idx, extra, valid = transforms(ref, torch.zeros(1,4),route,mask,.5)
        self.assertTrue(valid[0])
        self.assertEqual(idx.tolist(), [[0,2,2]])
        self.assertEqual(float(extra[0,0].norm()), 0.)
        torch.testing.assert_close(extra[0,1,:,0],ref[0,2,:,0])
        torch.testing.assert_close(extra[0,1,:,1:],-extra[0,2,:,1:])
        self.assertLess(abs(float(extra[0,1,0,1])), .4)
        self.assertAlmostEqual(float(extra[0,1,-1,1]), 2.75)
        self.assertFalse(transforms(ref, torch.zeros(1,4),route,mask & False,.5)[2][0])
        route[...,1] = -2.8
        _,continued,okay = transforms(ref, torch.zeros(1,4),route,mask,.5,torch.tensor([[1.,0.]]))
        self.assertEqual(okay.tolist(), [[True,False]])
        self.assertAlmostEqual(continued[0,1,-1,1].item(), .55, places=5)
        bad = transforms(ref, torch.zeros(1,4),route,mask & False,.5,torch.tensor([[1.,0.]]))[2]
        self.assertFalse(bad.any())

    def test_continuity_is_limited_by_time_and_distance(self):
        history = Continuity()
        x = torch.zeros(2)
        self.assertEqual(history.features(x).tolist(), [[0., 0.]])
        history.observe(65, 64, 1., .5)
        self.assertEqual(history.features(x).tolist(), [[1., 0.]])
        history.observe(65, 64, 31.8, .5)
        self.assertAlmostEqual(history.features(x)[0,0].item(), .2)
        history.observe(9, 64, 1.3, .5)
        self.assertEqual(history.features(x).tolist(), [[0., 0.]])
        history.observe(66, 64, 0., .5)
        self.assertEqual(history.features(x).tolist(), [[0., 1.]])
        history.observe(64, 64, 0., 7.5)
        self.assertEqual(history.features(x).tolist(), [[0., 0.]])

    def test_projection_uses_changed_paths_and_respects_cold_start(self):
        road = torch.tensor([[1., .25]])
        p = SimpleNamespace(means=torch.zeros(1, 5, 8, 3), prior=torch.tensor([[1., 0., .35, .05, .05]]),
                            execution=(torch.zeros_like(road), (road, torch.ones_like(road))))
        p.means[:,0,-1,0] = 12.
        p.means[:,1,0,0] = 12.
        occ = torch.full((1,len(POINTS)), -3.5)
        delta = calibrated_cost(p, occ, .5)
        self.assertTrue((delta[:,:2] == 0.).all())
        self.assertEqual((p.prior + delta).argmax(-1).item(), 0)
        self.assertGreater(delta[0,-2], delta[0,-1])
        occ[0,POINTS.index((13.,0.))] = 3.
        delta = calibrated_cost(p, occ, .5)
        self.assertGreater(delta[0,0], delta[0,1])
        self.assertLess(delta[0,0], 0.)

    def test_joint_offsets_keep_the_common_logit_shift_derivative(self):
        n,k,h,w = 2,4,8,5
        ref = torch.zeros(n,k,h,3)
        ref[...,0] = torch.arange(1,h+1)*2.
        common = torch.zeros(n,1,requires_grad=True)
        score = common + torch.arange(k).expand(n,-1)
        cache = dict(route=torch.zeros(n,32,2), mask=torch.ones(n,32,dtype=torch.bool),
                     continuity=torch.tensor([[0.,0.],[1.,0.]]), patches=torch.randn(n,len(POINTS),w))
        cache["route"][...,0] = torch.arange(32)
        plans = Plans(ref, ref, score, torch.randn(n,w), torch.randn(n,k,w),
                      torch.ones(n,k), torch.ones(n,k), torch.zeros(n,k))
        p = extend(plans, cache, .5, joint=True)
        p.execution = (cache["continuity"], (torch.ones(n,2),torch.ones(n,2)))
        head = Maneuvers(w, joint=True)
        delta, _, _ = head(p, .5)
        logits = p.prior + delta
        self.assertEqual(logits.argmax(-1).tolist(), [3,5])
        # Batched replay includes the same context as the real decisions.
        for i in range(n):
            q = extend(Plans(*(x[i:i+1] for x in (plans.means, plans.reference, plans.prior,
                       plans.scene, plans.candidates, plans.safety, plans.progress, plans.alignment))),
                       {k:v[i:i+1] for k,v in cache.items()}, .5, joint=True)
            q.execution = (cache["continuity"][i:i+1], (torch.ones(1,2),torch.ones(1,2)))
            torch.testing.assert_close((q.prior+head(q,.5)[0])[0],logits[i])
        grad = torch.autograd.grad(logits.log_softmax(-1)[:,-1].sum(), common)[0]
        torch.testing.assert_close(grad,torch.zeros_like(grad),atol=1e-6,rtol=0.)

    def test_near_tie_replay_keeps_the_executed_parent_and_gradient(self):
        # Two near-equal progressive proposals curve in opposite directions.
        v = torch.arange(1,9).float()
        ref = torch.zeros(2,3,8,3)
        ref[:,1:, :,0] = v * 1.875
        ref[:,1, :,1], ref[:,2, :,1] = v*.12, -v*.12
        score = torch.tensor([[0., 1., 1.-1e-5]]).expand(2,-1)
        route = torch.zeros(2,32,2)
        route[...,0] = torch.arange(32)
        cache = dict(route=route,mask=torch.ones(2,32,dtype=torch.bool),patches=torch.zeros(2,len(POINTS),2))
        x = torch.zeros(2,3,2)
        means = ref.clone().requires_grad_()
        def run(prior):
            native = Plans(means,ref,prior,x[:,0],x,score,score,score)
            return extend(native,cache,.5)
        acted = run(score)
        reordered = score[:,[0,2,1]]
        free = run(reordered)
        self.assertGreater((free.means-acted.means).abs().max(),.01)
        cache["source_slots"] = acted.source_slots.clone()
        cache["source_slots"][-1] = -1
        replay = run(reordered)
        torch.testing.assert_close(replay.means[0],acted.means[0])
        torch.testing.assert_close(replay.means[1],free.means[1])
        grad, = torch.autograd.grad(replay.means[0,-1,:,0].sum(),means)
        self.assertEqual(grad[0,1,:,0].sum(),8.)
        self.assertEqual(grad[0,2,:,0].sum(),0.)
        self.assertNotEqual(acted.prior[0,1],replay.prior[0,1])

    def test_closed_loop_option_entry_depends_on_benefit(self):
        road = torch.ones(3,2)
        clear = torch.tensor([[1.,1.],[1.,.1],[1.,1.]])
        past = torch.tensor([[0.,0.],[0.,0.],[1.,0.]])
        plans = SimpleNamespace(prior=torch.zeros(3,5),means=torch.zeros(3,5,8,3),
                                execution=(past, (road,clear)))
        plans.means[:,:2,:,0] = 8.
        occ = torch.full((3,len(POINTS)), -5.)
        occ[1,POINTS.index((9.,0.))] = 5.
        prior = entry_log_prior(plans,occ,.5,.5).exp()
        torch.testing.assert_close(prior[:,:-2],torch.ones(3,3))
        torch.testing.assert_close(prior[:,-2:],torch.tensor([[.02,.02],[2.,.02],[1.,.02]]))
        # A side path with the very same hazard offers no relief.
        plans.means[1,-2,:,0] = 8.
        self.assertAlmostEqual(entry_log_prior(plans,occ,.5,.5).exp()[1,-2].item(),.02)

    def test_occupancy_and_coordinates(self):
        # Ego faces world +Y. A point 3 m to the left lies at world +X.
        tf = SimpleNamespace(location=SimpleNamespace(x=1.,y=3.,z=0.),rotation=SimpleNamespace(yaw=90.))
        ego = SimpleNamespace(vehicle=SimpleNamespace(get_transform=lambda:tf))
        box = SimpleNamespace(location=SimpleNamespace(x=4.,y=12.,z=.5),
                              rotation=tf.rotation, extent=SimpleNamespace(x=.3,y=.3,z=.5))
        with patch("envs.carla_gym.utils.obstacles.obstacle_boxes",return_value=[("vehicle",box,None)]):
            cells = torch.tensor(occupied_cells(ego))[None]
        self.assertEqual(cells.sum(),1.)
        self.assertEqual(cells[0,POINTS.index((9.,3.))],1.)
        xy = torch.tensor([[[[8.,3.]], [[8.,-3.]]]])
        score = contact(xy, cells)
        self.assertGreater(score[0,0],.99)
        self.assertLess(score[0,1],.01)

    def test_initialization_and_detector_isolation(self):
        head = Maneuvers(12)
        p = SimpleNamespace(patches=torch.randn(4,len(POINTS),12),
                            means=torch.randn(4,8,6,3), prior=torch.randn(4,8),
                            safety=torch.tensor([.3, .7, .98, .99])[:,None].expand(4,8))
        delta, occ, caution = head(p,.5)
        torch.testing.assert_close(caution[:,0], torch.tensor([1., 1., 0., 0.]))
        self.assertEqual(delta.detach().abs().max(),0.)
        self.assertIsNone(torch.autograd.grad(delta.sum(),head.sensor.weight,allow_unused=True)[0])
        self.assertGreater(torch.autograd.grad(occ.sum(),head.sensor.weight)[0].norm(),0.)
