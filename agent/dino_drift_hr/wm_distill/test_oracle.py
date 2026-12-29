import torch

from agent.hr_v3.b2d_bev_agent import compute_wm_geometric_safety

from .oracle import Calibrator, densify, grid, risks


def test_coordinate_convention_and_wrap():
    assert torch.allclose(
        grid(torch.tensor([[0.0, 0.0]])), torch.tensor([[0.0, 79 / 127]])
    )
    p = torch.tensor([[[2.0, 0.0, -3.1]]])
    midpoint = densify(p, torch.tensor([[[0.0, 0.0, 3.1]]]))[0, 0]
    torch.testing.assert_close(midpoint, torch.tensor([1.0, 0.0, torch.pi]))


def test_shield_parity():
    torch.manual_seed(7)
    paths = torch.randn(3, 23, 8, 3)
    future = torch.randn(3, 24, 8, 3) * 4
    cur = torch.rand(3, 24, 11)
    mask = torch.rand(3, 24) > 0.8
    mask[0] = False
    bev = torch.zeros(3, 18, 128, 128)
    bev[:, 4, 92:100, 60:64] = 1
    x = risks(paths, future, cur, mask, bev)
    for i in range(3):
        ref = compute_wm_geometric_safety(
            paths[i],
            future[i],
            cur[i],
            mask[i],
            bev_road=bev[i, 0],
            bev_static=bev[i, 4],
        )
        torch.testing.assert_close(x[i, :, :2].amax(-1), ref["wm_coll"])
        torch.testing.assert_close(x[i, :, 2], ref["static_coll"])


def test_residual_identity_and_gradients():
    net = Calibrator()
    x = torch.randn(2, 40, 34)
    torch.testing.assert_close(net(x), x[..., :6])
    net(x).mean().backward()
    assert net.head[-1].weight.grad.abs().sum() > 0
