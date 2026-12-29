import numpy as np
import pytest
import torch

from .phase1 import auc, distill, history_indices
from .student import STBEVScorer, sample_timeline, utility


def test_window():
    prev = np.array([-1, 0, -1, 2, 3])
    val = np.array([False, False, True, True, True])
    np.testing.assert_array_equal(history_indices(prev, val)[4], [2, 2, 3, 4])
    with pytest.raises(ValueError):
        history_indices(np.array([-1, 0, 1, 2, 3]), val)


def test_linear_time():
    frames = torch.arange(5.0).view(1, 5, 1, 1, 1).expand(1, 5, 1, 16, 16)
    current, future = sample_timeline(frames, torch.zeros(1, 20, 8, 3))
    assert not current.any()
    torch.testing.assert_close(future[0, 0, :, 0], torch.arange(1, 9) * 0.5)


@pytest.mark.parametrize("m", [20, 23, 40])
def test_camera_only(m):
    torch.manual_seed(42)
    net = STBEVScorer().eval()
    history = torch.randn(2, 4, 64, 256)
    ego = torch.randn(2, 13)
    paths = torch.randn(2, m, 8, 3, requires_grad=True)
    out = net(history, ego, paths)
    assert "occ" not in out and "bev" not in out
    score = utility(out["phys"].sigmoid(), out["imit"], out["risk"].sigmoid())
    assert score.shape == (2, m)
    score.mean().backward()
    assert torch.isfinite(paths.grad).all()
    assert net.world.update.weight.grad.abs().sum() > 0
    other = net(history, ego, paths.flip(1))
    torch.testing.assert_close(other["phys"], out["phys"].flip(1))


def test_distill_empty_scene():
    b = {
        "base": torch.randn(2, 40, 6),
        "logits": torch.randn(2, 40, 6),
        "phys": torch.rand(2, 40, 5),
        "risk": torch.zeros(2, 40, 4),
        "stop": torch.rand(2, 1),
        "ade": torch.rand(2, 40),
        "bev": torch.randn(2, 192, 16, 16),
        "mask": torch.zeros(2, 24),
        "future": torch.zeros(2, 24, 8, 3),
        "cur": torch.zeros(2, 24, 11),
    }
    net = STBEVScorer()
    out = net(
        torch.randn(2, 4, 64, 256),
        torch.randn(2, 13),
        torch.randn(2, 40, 8, 3),
        aux=True,
    )
    loss = distill(out, b, 40)
    loss.backward()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()
    )


def test_auc_ties():
    assert auc(torch.ones(4), torch.tensor([True, False, False, True])) == 0.5
