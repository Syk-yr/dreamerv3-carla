"""Unit tests & strict zero-RGB audit for HR-v3 Pure-BEV World Model & Planner."""
from pathlib import Path
import sys

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.hr_v3.b2d_bev_agent import HRv3BEVAgent, compute_wm_geometric_safety  # noqa: E402
from agent.hr_v3.model import HRv3BEVWorldModelPlanner, HRv3Config, unpack_bev18_bits_torch  # noqa: E402


def test_strict_zero_rgb_audit():
    """Verify ZERO RGB camera sensors, ZERO DINOv2, ZERO JPEG decoding anywhere in agent/hr_v3."""
    hr_v3_dir = REPO_ROOT / "agent" / "hr_v3"
    forbidden = ("sensor.camera.rgb", "FourViewEncoder", "decode_jpeg", "dinov2", "rgb_front")
    for pyf in hr_v3_dir.glob("*.py"):
        txt = pyf.read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in txt, f"Forbidden RGB token {tok!r} found in {pyf.name}"

    # Verify agent sensors() requests ONLY speedometer and model has ZERO RGB/DINOv2 submodules.
    agent = object.__new__(HRv3BEVAgent)
    sensors = agent.sensors()
    assert len(sensors) == 1 and sensors[0]["type"] == "sensor.speedometer", f"Unexpected sensors: {sensors}"
    model = HRv3BEVWorldModelPlanner(HRv3Config())
    for name, mod in model.named_modules():
        cls_name = type(mod).__name__.lower()
        assert not any(k in cls_name for k in ("dinov2", "fourview", "vision", "rgb", "camera")), f"Unexpected RGB module {name}: {cls_name}"


def test_bev_bit_unpack_and_forward_backward():
    """Verify bit-packed BEV unpack, forward_train losses, and gradients on all HR-v3 heads."""
    B = 4
    bev_bin = (np.random.rand(B, 128, 128, 18) > 0.85).astype(np.uint8)
    bev_bits = np.packbits(bev_bin, axis=-1)  # (B, 128, 128, 3)
    unpacked = unpack_bev18_bits_torch(torch.from_numpy(bev_bits))  # (B, 18, 128, 128)
    assert unpacked.shape == (B, 18, 128, 128)
    assert torch.equal(unpacked.permute(0, 2, 3, 1).to(torch.uint8), torch.from_numpy(bev_bin))

    anchor = REPO_ROOT / "agent" / "dino_drift_hr" / "assets" / "anchor_traj_20_b2d.pt"
    cfg = HRv3Config(anchor_path=str(anchor) if anchor.is_file() else None)
    model = HRv3BEVWorldModelPlanner(cfg)

    agent_cur = torch.zeros(B, 24, 11)
    agent_cur[:, :5, 0] = torch.linspace(5.0, 25.0, 5)
    agent_cur[:, :5, 2] = 1.0  # cos(0)
    agent_cur[:, :5, 4] = 4.0  # vx
    agent_cur[:, :5, 6] = 2.2  # hl
    agent_cur[:, :5, 7] = 0.9  # hw
    agent_cur[:, :5, 8] = 1.0  # is_veh
    agent_cur[:, :5, 10] = 1.0 # is_mov
    agent_cur_mask = torch.zeros(B, 24, dtype=torch.bool)
    agent_cur_mask[:, :5] = True

    agent_fut = torch.zeros(B, 24, 8, 3)
    for k in range(8):
        agent_fut[:, :5, k, 0] = agent_cur[:, :5, 0] + 4.0 * 0.5 * (k + 1)
    agent_fut_mask = torch.zeros(B, 24, 8, dtype=torch.bool)
    agent_fut_mask[:, :5, :] = True

    boxes = torch.zeros(B, 9, 24, 5)
    boxes[:, :, :5, 0] = 15.0
    boxes[:, :, :5, 3] = 2.2
    boxes[:, :, :5, 4] = 0.9
    bmask = torch.zeros(B, 9, 24, dtype=torch.bool)
    bmask[:, :, :5] = True

    gt_traj = torch.zeros(B, 8, 3)
    gt_traj[:, :, 0] = torch.linspace(2.0, 16.0, 8)

    batch = {
        "bev_bits": torch.from_numpy(bev_bits),
        "ego_status": torch.randn(B, 13),
        "gt_trajectory": gt_traj,
        "boxes": boxes,
        "bmask": bmask,
        "drivable": torch.ones(B, 120, 100, dtype=torch.uint8),
        "agent_cur": agent_cur,
        "agent_cur_mask": agent_cur_mask,
        "agent_fut": agent_fut,
        "agent_fut_mask": agent_fut_mask,
    }
    loss, mets = model.forward_train(batch)
    assert torch.isfinite(loss), f"Non-finite loss: {loss}"
    loss.backward()

    for name, mod in (
        ("bev_encoder", model.bev_encoder),
        ("agent_encoder", model.agent_encoder),
        ("fusion", model.fusion),
        ("world_model_head", model.world_model_head),
        ("planner", model.planner),
        ("scorer", model.scorer),
    ):
        has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in mod.parameters())
        assert has_grad, f"Zero gradients on {name}"


def test_wm_geometric_safety_shield():
    """Verify exact OBB collision shield flags colliding modes and clears safe detour modes."""
    # Mode 0 drives straight into stationary vehicle at (10, 0); Mode 1 detours left at y=+4.0m.
    poses = torch.zeros(2, 8, 3)
    poses[0, :, 0] = torch.linspace(2.5, 20.0, 8)
    poses[1, :, 0] = torch.linspace(2.5, 20.0, 8)
    poses[1, :, 1] = 4.0

    pred_af = torch.zeros(24, 8, 3)
    pred_af[0, :, 0] = 10.0  # obstacle directly ahead at x=10, y=0
    agent_cur = torch.zeros(24, 11)
    agent_cur[0, 0] = 10.0
    agent_cur[0, 2] = 1.0
    agent_cur[0, 6] = 2.2
    agent_cur[0, 7] = 0.9
    agent_mask = torch.zeros(24, dtype=torch.bool)
    agent_mask[0] = True

    bev_road = torch.ones(128, 128)
    bev_static = torch.zeros(128, 128)
    res = compute_wm_geometric_safety(poses, pred_af, agent_cur, agent_mask, bev_road=bev_road, bev_static=bev_static)
    assert float(res["wm_coll"][0]) > 0.8, f"Expected collision on mode 0, got {res['wm_coll']}"
    assert float(res["wm_coll"][1]) == 0.0, f"Expected zero collision on detour mode 1, got {res['wm_coll']}"
    assert float(res["bev_road_frac"][1]) == 1.0
    assert float(res["static_coll"][1]) == 0.0


def test_hr_v3_v2_scorer_forward_backward():
    """Verify HR-v3 v2 path-aligned 16x16 BEV grid-sample + agent cross-attn scorer (with empty-agent edge case)."""
    B = 4
    bev_bin = (np.random.rand(B, 128, 128, 18) > 0.85).astype(np.uint8)
    bev_bits = np.packbits(bev_bin, axis=-1)
    anchor = REPO_ROOT / "agent" / "dino_drift_hr" / "assets" / "anchor_traj_20_b2d.pt"
    cfg = HRv3Config(
        anchor_path=str(anchor) if anchor.is_file() else None,
        scorer_v2=True,
        bev_dropout=0.12,
        fusion_dropout=0.15,
        label_smoothing=0.03,
    )
    model = HRv3BEVWorldModelPlanner(cfg)

    agent_cur = torch.zeros(B, 24, 11)
    agent_cur[:3, :4, 0] = torch.linspace(6.0, 24.0, 4)
    agent_cur[:3, :4, 2] = 1.0
    agent_cur[:3, :4, 6] = 2.2
    agent_cur[:3, :4, 7] = 0.9
    agent_cur_mask = torch.zeros(B, 24, dtype=torch.bool)
    agent_cur_mask[:3, :4] = True  # Row 3 has ZERO agents (tests empty-mask safety!)

    agent_fut = torch.zeros(B, 24, 8, 3)
    agent_fut_mask = torch.zeros(B, 24, 8, dtype=torch.bool)
    agent_fut_mask[:3, :4, :] = True

    boxes = torch.zeros(B, 9, 24, 5)
    boxes[:3, :, :4, 0] = 15.0
    boxes[:3, :, :4, 3] = 2.2
    boxes[:3, :, :4, 4] = 0.9
    bmask = torch.zeros(B, 9, 24, dtype=torch.bool)
    bmask[:3, :, :4] = True

    gt_traj = torch.zeros(B, 8, 3)
    gt_traj[:, :, 0] = torch.linspace(2.0, 16.0, 8)
    batch = {
        "bev_bits": torch.from_numpy(bev_bits),
        "ego_status": torch.randn(B, 13),
        "gt_trajectory": gt_traj,
        "boxes": boxes,
        "bmask": bmask,
        "drivable": torch.ones(B, 120, 100, dtype=torch.uint8),
        "agent_cur": agent_cur,
        "agent_cur_mask": agent_cur_mask,
        "agent_fut": agent_fut,
        "agent_fut_mask": agent_fut_mask,
    }
    loss, _ = model.forward_train(batch)
    assert torch.isfinite(loss), f"Non-finite HR-v3 v2 loss: {loss}"
    loss.backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.scorer.parameters())
    assert has_grad, "Zero gradients on HRv3ScorerHeadV2"


if __name__ == "__main__":
    test_strict_zero_rgb_audit()
    test_bev_bit_unpack_and_forward_backward()
    test_hr_v3_v2_scorer_forward_backward()
    test_wm_geometric_safety_shield()
    print("ALL HR-v3 UNIT TESTS PASSED!")
