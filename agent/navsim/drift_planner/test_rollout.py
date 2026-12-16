"""CPU regression checks: sign conventions, bounds, timing and safety scoring."""
from types import SimpleNamespace

import torch

from .rollout import comfort_score, evaluate_modes, kinematic_bridge, route_progress


def test_bridge():
    speed = torch.tensor([4., 4.])
    wheelbase = torch.tensor([2.8, 2.8])
    limit = torch.tensor([.6, .6])
    t = torch.arange(1, 9) * .5
    poses = torch.zeros(2, 20, 8, 3)
    poses[..., 0] = 4 * t
    angle = 4 * t / 12
    poses[:, 1, :, 0] = 12 * angle.sin()
    poses[:, 1, :, 1] = 12 * (1 - angle.cos())
    poses[:, 1, :, 2] = angle
    poses[:, 2] = poses[:, 1] * torch.tensor([1, -1, -1])
    poses[:, 3] = 0
    def bridge(steps):
        return kinematic_bridge(poses, speed, wheelbase, limit, steps, 3., 6., 6.)
    actions, xy, velocity, lateral = bridge(15)
    assert actions.shape == (2,20,15,2) and actions.abs().max() <= 1.000001
    torch.testing.assert_close(actions[:, 0], torch.zeros_like(actions[:, 0]), atol=1e-5, rtol=0)
    torch.testing.assert_close(xy[:, :, 4::5], poses[:, :, :3, :2], atol=1e-5, rtol=0)
    torch.testing.assert_close(bridge(10)[0], actions[:, :, :10])
    assert (actions[:, 1, :, 1] < 0).all()
    torch.testing.assert_close(actions[:, 1, :, 1], -actions[:, 2, :, 1])
    assert (actions[:, 3, :6, 0] < -.99).all() and velocity[:, 3, -1].max() < 1e-5
    assert torch.isfinite(comfort_score(actions, lateral, torch.zeros(2), 3., 6.)).all()
    route = torch.tensor([[[0., 0.], [5., 0.], [10., 0.]]]).expand(2,-1,-1)
    progress = route_progress(xy[:, :, -1], route, velocity.sum(-1)*.1, 9.)
    assert (progress[:, 0] > progress[:, 1]).all() and (progress[:, 3] == 0).all()


def test_rollout():
    # State increments distinguish post-action scoring from scoring the previous state.
    class Dynamics:
        def img_step(self, state, action, sample):
            assert not sample
            return {"pos": state["pos"] + action[:, :1]}
        def get_feat(self, state):
            return state["pos"]
    wm = SimpleNamespace(dynamics=Dynamics(), heads={
        "cont": lambda f: SimpleNamespace(mean=torch.ones_like(f)*.99),
        "reward": lambda f: SimpleNamespace(mode=lambda: torch.zeros_like(f)),
        "risk": lambda f: SimpleNamespace(mean=lambda: 20 - f)})
    actions = torch.zeros(2,20,15,2)
    actions[:, 1, :, 0] = 1
    post = {"pos": torch.tensor([[0.],[1.]])}
    ones = torch.ones(2,20)
    def score(start, a, p):
        return evaluate_modes(wm, start, a, p, p, 15, 2.)["score"]
    both = score(post, actions, ones)
    assert (both[:, 0] > both[:, 1]).all()
    torch.testing.assert_close(both[1:], score({"pos":post["pos"][1:]}, actions[1:], ones[1:]))
    torch.testing.assert_close(both.flip((1,)), score(post, actions.flip((1,)), ones))
    torch.testing.assert_close(post["pos"], torch.tensor([[0.],[1.]]))
