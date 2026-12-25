"""Numerical cross-check adapted from PyTorch DiscoRL's test_torch_migration."""
from pathlib import Path
import unittest

import numpy as np
import torch

from discorl.core import types, utils
from discorl.core.networks.action_models import LSTMState
from discorl.core.value_fns.value_utils import estimate_q_values
from discorl.rule import load_rule
from discorl.tests.numpy_reference import Reference

CHECKPOINT = Path(__file__).resolve().parents[1] / "core/checkpoint/disco_103.npz"


class RuleTests(unittest.TestCase):
    def test_original_checkpoint_matches_independent_numpy(self):
        rule = load_rule('cpu', meta=False)
        params, _ = rule.load_checkpoint(CHECKPOINT)
        self.assertEqual(len(params),42)
        self.assertEqual(sum(p.numel() for p in params.values()),754778)
        rng = np.random.default_rng(17)
        t,b,a,y = 5,3,7,600
        rand = lambda *shape: rng.normal(size=shape).astype(np.float32)*0.3
        current = dict(logits=rand(t+1,b,a),y=rand(t+1,b,y),z=rand(t+1,b,a,y))
        target = {k:rand(*v.shape) for k,v in current.items()}
        rollout = dict(observations=rand(t+1,b,2), actions=rng.integers(a,size=(t+1,b)),
            rewards=rand(t,b), is_terminal=rng.random((t,b)) < 0.3, agent_out=current,
            behaviour_agent_out={'logits':rand(t+1,b,a)},
            extra_from_rule=dict(target_out=target,v_scalar=rand(t+1,b),adv=rand(t,b),
                normalized_adv=rand(t,b),q=rand(t+1,b,a),qv_adv=rand(t+1,b,a),normalized_qv_adv=rand(t+1,b,a)))
        state = (rand(128),rand(128))
        reference = Reference(CHECKPOINT)
        tensor_rollout = types.UpdateRuleInputs(**utils.to_tensor(rollout))
        tensor_state = LSTMState(*utils.to_tensor(state))
        max_error = 0
        for _ in range(3):
            expected, state = reference.forward(rollout, state)
            actual, tensor_state = rule.meta_net(tensor_rollout,tensor_state)
            for k in expected:
                actual_np = actual[k].detach().numpy()
                np.testing.assert_allclose(actual_np,expected[k],rtol=3e-5,atol=5e-6)
                max_error=max(max_error,float(np.abs(actual_np-expected[k]).max()))
            for actual_s, expected_s in zip(tensor_state,state):
                np.testing.assert_allclose(actual_s.detach().numpy(),expected_s,rtol=3e-5,atol=5e-6)
        print(f'Checkpoint forward maximum absolute error: {max_error:.3g}')

    def test_retrace_next_action_and_timeout(self):
        r = torch.tensor([[1.], [2.]])
        actions = torch.tensor([[0], [1]])
        v = torch.tensor([[0.], [3.], [4.]])
        q = torch.tensor([[[1., 0.]], [[10., 5.]], [[0., 0.]]])
        rho = torch.tensor([[1.], [.5]])
        for last, expected in [(0., 2.), (.99**3, 2. + 4. * .99**3)]:
            d = torch.tensor([[.99**5], [last]])
            out = estimate_q_values(r, actions, d, rho, v, v, q, q, discount=1., lambda_=.8)
            self.assertAlmostEqual(float(out.q_target[1]), expected, places=5)
            self.assertAlmostEqual(float(out.q_target[0]), 1. + .99**5 * (3. + .4 * (expected - 5.)), places=5)
