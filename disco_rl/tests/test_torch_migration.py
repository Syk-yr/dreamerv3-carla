"""Run with: python -m unittest discover -s disco_rl/tests -v (from parent)."""
import importlib
import importlib.abc
import os
from pathlib import Path
import pkgutil
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import torch
from disco_rl import agent, types, utils, optimizers
from disco_rl.environments import catch, jittable_envs
from disco_rl.networks.action_models import LSTMCell, LSTMState
from disco_rl.train import collect_rollout, save_training_checkpoint, load_training_checkpoint
from disco_rl.update_rules.disco import DiscoUpdateRule
from disco_rl.value_fns import value_utils
from disco_rl.value_fns.value_fn import ValueFunction
from numpy_reference import Reference

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT/'checkpoint'/'disco_103.npz'
torch.set_num_threads(2)


def setup_agent(rule='disco'):
    env = jittable_envs.CatchTorchEnvironment(2, jittable_envs.get_config_catch())
    settings = agent.get_settings_disco() if rule == 'disco' else agent.get_settings_actor_critic()
    learner = agent.Agent(single_observation_spec=env.single_observation_spec(),
                          single_action_spec=env.single_action_spec(), agent_settings=settings)
    state = learner.initial_learner_state(19)
    params, _ = learner.update_rule.load_checkpoint() if rule == 'disco' else learner.update_rule.init_params(0)
    env_state, timestep = env.reset(3)
    rollout, _, _, _ = collect_rollout(learner, state.params, env, env_state, timestep, {}, 8, utils.make_generator(5))
    return learner, state, params, rollout


class MigrationTests(unittest.TestCase):
    def test_no_old_framework_can_import(self):
        script = '''
import sys, importlib, importlib.abc, pkgutil
blocked = {'jax','jaxlib','haiku','chex','optax','rlax','distrax','jmp'}
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in blocked:
            raise AssertionError('Forbidden dependency: '+fullname)
sys.meta_path.insert(0, Block())
import disco_rl
for item in pkgutil.walk_packages(disco_rl.__path__, disco_rl.__name__+'.'):
    importlib.import_module(item.name)
from disco_rl.train import main
main(['--steps','1','--batch-size','2','--unroll-length','4','--output',sys.argv[1]])
assert not blocked.intersection(sys.modules)
'''
        with tempfile.TemporaryDirectory() as directory:
            subprocess.run([sys.executable, '-c', script, directory+'/training.pt'], check=True, capture_output=True, text=True)

    def test_original_checkpoint_matches_independent_numpy(self):
        rule = DiscoUpdateRule(**agent.get_settings_disco().update_rule)
        params, _ = rule.load_checkpoint(CHECKPOINT)
        self.assertEqual(len(params),42)
        self.assertEqual(sum(p.numel() for p in params.values()),754778)
        rng = np.random.default_rng(17)
        t,b,a,y = 5,3,4,600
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

    def test_checkpoint_roundtrip_and_validation(self):
        rule = DiscoUpdateRule(**agent.get_settings_disco().update_rule)
        rule.load_checkpoint(CHECKPOINT)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/'disco.pt'
            rule.save_checkpoint(path)
            restored = DiscoUpdateRule(**agent.get_settings_disco().update_rule)
            restored.load_checkpoint(path)
            for k,v in rule.meta_net.state_dict().items():
                torch.testing.assert_close(v,restored.meta_net.state_dict()[k],rtol=0,atol=0)
            with np.load(CHECKPOINT) as f:
                weights = {k:f[k] for k in f.files}
            weights['lstm/linear/w']=weights['lstm/linear/w'][:-1]
            bad = Path(d)/'bad.npz'
            np.savez(bad,**weights)
            with self.assertRaisesRegex(ValueError,'Shape mismatch'):
                restored.load_checkpoint(bad)
            weights.pop('lstm/linear/w')
            np.savez(bad,**weights)
            with self.assertRaisesRegex(ValueError,'keys mismatch'):
                restored.load_checkpoint(bad)

    def test_regular_and_meta_inner_update_have_identical_values(self):
        learner,state,params,rollout=setup_agent()
        normal,_,_ = learner.learner_step(0,rollout,state,{},params,False)
        differentiable,_,_ = learner.learner_step(0,rollout,state,{},params,True)
        for key in normal.params:
            torch.testing.assert_close(normal.params[key],differentiable.params[key],rtol=0,atol=0)
        self.assertTrue(any(not torch.equal(v,normal.params[k]) for k,v in state.params.items()))
        self.assertTrue(all(p.is_leaf for p in normal.params.values()))

    def test_two_inner_steps_connect_all_meta_parameters(self):
        learner,state,params,rollout=setup_agent()
        for _ in range(2):
            state,_,logs=learner.learner_step(0,rollout,state,{},params,True)
            self.assertTrue(torch.isfinite(logs['total_loss']))
        outs,_=learner.unroll_net(state.params,{},rollout)
        loss=-(outs['logits'].log_softmax(-1)[...,0]).mean()
        grads=torch.autograd.grad(loss,tuple(params.values()))
        self.assertEqual(len(grads),42)
        for grad in grads:
            self.assertTrue(torch.isfinite(grad).all())
        # Some pretrained ReLU units are inactive on this tiny rollout; their
        # gradients may be zero, but every parameter must remain connected.
        for prefix in {name.split('.')[0] for name in params}:
            self.assertGreater(sum(float(g.abs().sum()) for name,g in zip(params,grads)
                                   if name.split('.')[0] == prefix),0)
        before={k:p.detach().clone() for k,p in params.items()}
        optimizer=torch.optim.Adam(params.values(),lr=1e-4)
        for p,g in zip(params.values(),grads):
            p.grad=g
        optimizer.step()
        for prefix in {name.split('.')[0] for name in params}:
            self.assertTrue(any(not torch.equal(p,before[k]) for k,p in params.items()
                                if k.split('.')[0] == prefix))

    def test_lstm_first_and_second_derivatives(self):
        torch.manual_seed(13)
        cell=LSTMCell(2,3).double()
        x=torch.randn(2,2,dtype=torch.float64,requires_grad=True)
        h=torch.randn(2,3,dtype=torch.float64,requires_grad=True)
        c=torch.randn(2,3,dtype=torch.float64,requires_grad=True)
        fn=lambda x,h,c: cell(x,LSTMState(h,c))[0]
        self.assertTrue(torch.autograd.gradcheck(fn,(x,h,c)))
        self.assertTrue(torch.autograd.gradgradcheck(fn,(x,h,c)))

    def test_save_restore_next_update(self):
        learner,state,params,rollout=setup_agent()
        state,_,_=learner.learner_step(0,rollout,state,{},params,False)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'training.pt'
            save_training_checkpoint(path,learner,state,step=7)
            new_learner,_,new_params,_=setup_agent()
            restored,step,_,_=load_training_checkpoint(path,new_learner)
            self.assertEqual(step,7)
            expected,_,log=learner.learner_step(0,rollout,state,{},params,False)
            actual,_,new_log=new_learner.learner_step(0,rollout,restored,{},new_params,False)
            torch.testing.assert_close(log['total_loss'],new_log['total_loss'],rtol=0,atol=0)
            for k in expected.params:
                torch.testing.assert_close(expected.params[k],actual.params[k],rtol=0,atol=0)

    def test_baseline_and_external_value_training(self):
        learner,state,params,rollout=setup_agent('actor_critic')
        new,_,log=learner.learner_step(0,rollout,state,{},params,False)
        self.assertTrue(torch.isfinite(log['total_loss']))
        config=types.ValueFnConfig('mlp',{'dense':(16,16)},3e-4,1.0,0.997,0.95,0.5)
        vf=ValueFunction(config)
        vs=vf.initial_state(0,learner._dummy_obs(1))
        vs,outs,logs=vf.update(vs,rollout,rollout.logits)
        self.assertTrue(torch.isfinite(logs['value_loss']))
        self.assertEqual(outs.adv.shape,rollout.rewards[1:].shape)
        from disco_rl.update_rules.policy_gradient import PolicyGradientUpdate
        rule=PolicyGradientUpdate()
        inputs=learner._inputs(rollout,rollout.agent_outs)
        inputs.value_out=outs
        meta,_=rule.unroll_meta_net({},state.params,{}, {},inputs,{},None,None)
        loss,_=rule.agent_loss(inputs,meta,{},False)
        self.assertTrue(torch.isfinite(loss).all())

    def test_categorical_value_and_retrace_targets(self):
        value=torch.tensor([-500.,-300.,-1.5,0.,1.5,300.,500.])
        probs=value_utils.scalar_to_categorical_value(601,value,300.)
        torch.testing.assert_close(probs.sum(-1),torch.ones_like(value))
        support=torch.linspace(-300,300,601)
        torch.testing.assert_close((probs*support).sum(-1),value.clamp(-300,300))
        r=torch.tensor([[1.],[2.],[3.]])
        actions=torch.zeros(3,1,dtype=torch.long)
        d=torch.tensor([[1.],[0.],[1.]])
        v=torch.tensor([[5.],[6.],[7.],[8.]])
        q=v.unsqueeze(-1).repeat(1,1,2)+2
        rho=torch.tensor([[0.1],[0.5],[2.]])
        out=value_utils.estimate_q_values(r,actions,d,rho,v,v,q,q,discount=0.9,lambda_=0.8)
        # t=2: 3+.9*8=10.2; t=1 terminates => 2;
        # t=0: 1+.9*(6+.8*.5*(2-8))=4.24.
        torch.testing.assert_close(out.q_target,torch.tensor([[4.24],[2.],[10.2]]))
        self.assertFalse(out.q_target.requires_grad)
        vtrace=value_utils.estimate_values(r,actions,d,rho,v,v,discount=0.9,lambda_=0.8)
        torch.testing.assert_close(vtrace.value_target,torch.tensor([[4.996],[4.],[10.2]]))
        torch.testing.assert_close(vtrace.adv,torch.tensor([[-.004],[-2.],[3.2]]),atol=1e-6,rtol=1e-5)

    def test_ema_and_functional_adam(self):
        ema=utils.MovingAverage(torch.zeros(()),decay=0.9)
        state=ema.update_state(torch.tensor([1.,3.]),ema.init_state())
        mean,var=ema._compute_moments(state)
        torch.testing.assert_close(mean,torch.tensor(2.))
        torch.testing.assert_close(var,torch.tensor(1.))
        param={'w':torch.tensor([2.,-1.],requires_grad=True)}
        opt=optimizers.Adam(0.1,1.0)
        update,_=opt.update({'w':torch.tensor([3.,-2.])},opt.init(param))
        torch.testing.assert_close(update['w'],torch.tensor([-.1,.1]))

    def test_both_environment_paths(self):
        for env in (catch.CatchEnvironment(2,catch.get_config()),
                    jittable_envs.CatchTorchEnvironment(2,jittable_envs.get_config_catch())):
            state,ts=env.reset(12)
            for i in range(7):
                state,ts=env.step(state,torch.ones(2,dtype=torch.long))
            self.assertTrue((ts.step_type==2).all())
            self.assertTrue((ts.reward.abs()==1).all())
            obs=utils.tree_leaves(ts.observation)[0]
            self.assertTrue(torch.equal(obs.flatten(1).sum(-1),torch.tensor([2.,2.])))
            state,ts=env.step(state,torch.ones(2,dtype=torch.long))
            self.assertTrue((ts.step_type==1).all())
            self.assertTrue((ts.reward==0).all())

if __name__=='__main__':
    unittest.main()
