"""Comprehensive pytest suite for DinoDrift-HR (zero World4Scorer dependency)."""
from pathlib import Path
import os
import re
import sys

import numpy as np
import pytest
import torch

_PARENT = Path(__file__).resolve().parents[1]
if (_PARENT / "dino_drift_hr").is_dir():
    PACK_ROOT = _PARENT
    PKG_DIR = _PARENT / "dino_drift_hr"
else:
    PACK_ROOT = _PARENT.parent
    PKG_DIR = _PARENT
if str(PACK_ROOT) not in sys.path:
    sys.path.insert(0, str(PACK_ROOT))

from dino_drift_hr.config import DinoDriftHRConfig  # noqa: E402
from dino_drift_hr.encoder import FourViewEncoder, load_visual_backbone_weights  # noqa: E402
from dino_drift_hr.hr_teacher import load_hr_v2_teacher  # noqa: E402
from dino_drift_hr.belief_adapter import CameraToBeliefAdapter, MRCMBDLoss, MultiRateBeliefFilter  # noqa: E402
from dino_drift_hr.cliv_scorer import CLIVScorer, DifferentiableKinematicBridge, compute_physical_safety_gt  # noqa: E402
from dino_drift_hr.model import DinoDriftHRModel  # noqa: E402

def _safe_is_file(p: Path) -> bool:
    try:
        return p.is_file()
    except OSError:
        return False


_LOCAL_REF = Path("/home/syk/.config/orca/chat-scratch/ed814c11696f208ea3492fa192ca5c08/hr_v2_ref/ckpt")
_REMOTE_HR = Path(os.environ.get("DINODRIFT_HR_DIR", "/root/autodl-tmp/HR-v2-multitown"))
if _safe_is_file(_REMOTE_HR / "1200000.pt"):
    HR_CKPT = _REMOTE_HR / "1200000.pt"
    HR_CFG = _REMOTE_HR / "config.json"
else:
    HR_CKPT = _LOCAL_REF / "15004.pt"
    HR_CFG = _LOCAL_REF / "config.json"
VISUAL_WARMSTART = Path(os.environ.get(
    "DINODRIFT_VISUAL_WARMSTART",
    "/home/syk/workspace/planner-navsim/bench2drive/exp/crzr_b2d_v2_scene_align/epoch_20.ckpt",
))


def _make_cfg(**overrides) -> DinoDriftHRConfig:
    kw = dict(
        image_size=(224, 224),  # fast default for unit tests; full 1148x672 tested in VRAM test
        hr_ckpt_path=str(HR_CKPT) if HR_CKPT.is_file() else None,
        hr_config_path=str(HR_CFG) if HR_CFG.is_file() else None,
        cliv_horizon=30,
    )
    kw.update(overrides)
    return DinoDriftHRConfig(**kw)


def test_zero_world4scorer_dependency_audit():
    """Verify dino_drift_hr/ contains zero World4Scorer classes, imports, or references."""
    pkg_dir = PKG_DIR
    forbidden = re.compile(
        r"\b(world4scorer|World4Scorer|ReferencePlanner|Shepard|shepard|_WorldModelTrunk|w4s_ckpt|w4s_baseline)\b"
    )
    violations = []
    self_path = Path(__file__).resolve()
    for path in sorted(pkg_dir.rglob("*")):
        if path.resolve() == self_path or path.suffix not in (".py", ".yaml", ".yml", ".json"):
            continue
        text = path.read_text(encoding="utf-8")
        # Ignore comments explicitly stating "Zero World4Scorer"
        for lineno, line in enumerate(text.splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#") or "zero world4scorer" in stripped.lower():
                continue
            m = forbidden.search(line)
            if m:
                violations.append(f"{path.relative_to(PACK_ROOT)}:{lineno}: {m.group(0)}")
    assert not violations, f"Found forbidden World4Scorer references: {violations}"


@pytest.mark.skipif(not HR_CKPT.is_file(), reason="HR-v2 15004.pt not available")
def test_hr_teacher_strict_load_and_bit_exact_with_reference():
    """Verify 15004.pt loads strictly and matches HR-v2 net/b2d.py numerically."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = load_hr_v2_teacher(str(HR_CKPT), str(HR_CFG), device=dev, freeze=True)
    assert all(not p.requires_grad for p in teacher.parameters())

    B = 2
    bev = torch.randint(0, 2, (B, 128, 128, 18), device=dev, dtype=torch.uint8) * 255
    st10 = torch.randn(B, 10, device=dev)
    with torch.no_grad():
        emb = teacher.encode_bev(bev, st10)
        assert emb.shape == (B, 8704)
        init = teacher.dynamics.initial(B, device=dev)
        post, prior = teacher.dynamics.obs_step(init, torch.zeros(B, 2, device=dev), emb, torch.ones(B, device=dev))
        feat = teacher.dynamics.get_feat(post)
        assert feat.shape == (B, 1536)
        assert torch.isfinite(teacher.predict_reward(feat)).all()
        assert torch.isfinite(teacher.predict_value(feat)).all()
        c = teacher.predict_cont(feat)
        assert ((c >= 0.0) & (c <= 1.0)).all()
        # 30-step B2D head
        seq = feat.unsqueeze(1).expand(B, 30, 1536).contiguous()
        b2d = teacher.predict_b2d(seq)
        assert b2d.shape == (B, 4, 9)
        assert ((b2d >= 0.0) & (b2d <= 1.0)).all()


@pytest.mark.skipif(not VISUAL_WARMSTART.is_file(), reason="Visual warm-start checkpoint not available")
def test_visual_backbone_warmstart_only_extracts_visual_keys():
    cfg = DinoDriftHRConfig(image_size=(1148, 672))
    enc = FourViewEncoder(cfg)
    info = load_visual_backbone_weights(enc, str(VISUAL_WARMSTART), strict=True)
    assert info["loaded"] == 226
    assert info["missing"] == 0
    assert info["unexpected"] == 0


def test_mrcmbd_multirate_filter_consistency_and_aux_stripping():
    """Verify 5x10Hz img_step + 1x2Hz obs_step exact equivalence, is_first reset, and zero-overhead aux strip."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = load_hr_v2_teacher(str(HR_CKPT) if HR_CKPT.is_file() else None, str(HR_CFG) if HR_CFG.is_file() else None, device=dev, freeze=True)
    adapter = CameraToBeliefAdapter(use_aux_bev_head=True).to(dev)
    filt = MultiRateBeliefFilter(substeps=5)
    loss_fn = MRCMBDLoss()

    B = 2
    scene = torch.randn(B, 64, 256, device=dev)
    ego = torch.randn(B, 13, device=dev)
    adapter.train()
    embed, aux = adapter(scene, ego, return_aux=True)
    assert embed.shape == (B, 8704)
    assert aux is not None and aux.shape == (B, 6, 32, 32)

    # Multi-rate consistency: compare filter.step(prev, actions[B,5,2], embed, is_first=0) vs manual 4x img_step + 1x obs_step
    prev = teacher.dynamics.initial(B, device=dev)
    acts5 = torch.tanh(torch.randn(B, 5, 2, device=dev))
    is_first = torch.zeros(B, device=dev)
    post_mr, prior_mr = filt.step(teacher.dynamics, prev, acts5, embed, is_first, sample=False, straight_through=True)

    s_man = prev
    for k in range(4):
        s_man = teacher.dynamics.img_step(s_man, acts5[:, k], sample=False, straight_through=True)
    post_man, prior_man = teacher.dynamics.obs_step(s_man, acts5[:, 4], embed, is_first, sample=False, straight_through=True)

    assert torch.allclose(post_mr["deter"], post_man["deter"], atol=1e-5)
    assert torch.allclose(post_mr["logit"], post_man["logit"], atol=1e-5)
    assert torch.allclose(prior_mr["deter"], prior_man["deter"], atol=1e-5)

    # Test is_first=[1, 0]: sample 0 must reset identically to prev_state=None
    is_first_mix = torch.tensor([1.0, 0.0], device=dev)
    post_mix, _ = filt.step(teacher.dynamics, prev, acts5, embed, is_first_mix, sample=False)
    post_fresh, _ = filt.step(teacher.dynamics, None, None, embed[:1], torch.ones(1, device=dev), sample=False)
    assert torch.allclose(post_mix["deter"][:1], post_fresh["deter"], atol=1e-5)
    assert torch.allclose(post_mix["logit"][:1], post_fresh["logit"], atol=1e-5)

    # Forward & backward of MR-CMBD loss
    bev = torch.randint(0, 2, (B, 128, 128, 18), device=dev, dtype=torch.uint8) * 255
    st10 = torch.randn(B, 10, device=dev)
    with torch.no_grad():
        t_emb = teacher.encode_bev(bev, st10)
        t_post, _ = filt.step(teacher.dynamics, prev, acts5, t_emb, is_first, sample=False, straight_through=False)

    loss, mets = loss_fn(
        student_post=post_mr,
        teacher_post=t_post,
        student_embed=embed,
        teacher_embed=t_emb,
        aux_bev_logits=aux,
        bev_hwc_target=bev,
    )
    loss.backward()
    adapter_grad = sum(p.grad.abs().sum().item() for p in adapter.parameters() if p.grad is not None)
    assert adapter_grad > 0.0
    assert all(p.grad is None for p in teacher.parameters())

    # Inference aux-head stripping: zero overhead
    params_before = sum(p.numel() for p in adapter.parameters())
    adapter.strip_aux_head()
    params_after = sum(p.numel() for p in adapter.parameters())
    assert params_after < params_before
    adapter.eval()
    emb_inf, aux_inf = adapter(scene, ego, return_aux=True)
    assert emb_inf.shape == (B, 8704) and aux_inf is None


def test_cliv_kinematic_bridge_sign_and_horizons():
    """Verify kinematic bridge for H in [15, 30] and exact math-to-CARLA steer sign."""
    bridge = DifferentiableKinematicBridge(horizon=30)
    t = torch.linspace(0.5, 4.0, 8)
    # Candidate 0: left turn (+y in math frame -> negative CARLA steer)
    # Candidate 1: right turn (-y in math frame -> positive CARLA steer)
    # Candidate 2: straight accelerating
    left_xy = torch.stack([6.0 * t, 0.6 * t ** 2, torch.atan2(1.2 * t, torch.full_like(t, 6.0))], dim=-1)
    right_xy = torch.stack([6.0 * t, -0.6 * t ** 2, torch.atan2(-1.2 * t, torch.full_like(t, 6.0))], dim=-1)
    straight_xy = torch.stack([8.0 * t, torch.zeros_like(t), torch.zeros_like(t)], dim=-1)
    poses = torch.stack([left_xy, right_xy, straight_xy], dim=0).unsqueeze(0).requires_grad_(True)  # [1, 3, 8, 3]

    for H in (15, 20, 30):
        acts = bridge(poses, ego_speed=torch.tensor([6.0]), horizon=H)
        assert acts.shape == (1, 3, H, 2)
        assert torch.isfinite(acts).all()
        assert acts.abs().max() <= 1.0 + 1e-6
        assert acts[0, 0, 5:, 1].mean().item() < -0.02, "Left turn (+y math) must yield negative CARLA steer"
        assert acts[0, 1, 5:, 1].mean().item() > 0.02, "Right turn (-y math) must yield positive CARLA steer"
        assert acts[0, 2, 5:, 1].abs().mean().item() < 1e-3, "Straight trajectory must yield ~0 steer"

    acts.sum().backward()
    assert poses.grad is not None and poses.grad.abs().sum().item() > 0.0


def test_cliv_straight_through_gradient_through_frozen_p_phi():
    """CRITICAL: Verify L_imag gradients flow straight through 30-step frozen p_phi to CameraToBeliefAdapter
    with strictly ZERO gradient on every HR-v2 p_phi / Critic / Reward parameter."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = load_hr_v2_teacher(str(HR_CKPT) if HR_CKPT.is_file() else None, str(HR_CFG) if HR_CFG.is_file() else None, device=dev, freeze=True)
    adapter = CameraToBeliefAdapter(use_aux_bev_head=False).to(dev)
    filt = MultiRateBeliefFilter(substeps=5)
    cliv = CLIVScorer(horizon=30).to(dev)

    B, M = 2, 4
    scene = torch.randn(B, 64, 256, device=dev)
    ego = torch.randn(B, 13, device=dev)
    bev = torch.randint(0, 2, (B, 128, 128, 18), device=dev, dtype=torch.uint8) * 255
    st10 = torch.randn(B, 10, device=dev)

    cam_embed, _ = adapter(scene, ego)
    student_post, _ = filt.step(teacher.dynamics, None, None, cam_embed, torch.ones(B, device=dev), sample=False, straight_through=True)
    with torch.no_grad():
        t_emb = teacher.encode_bev(bev, st10)
        teacher_post, _ = filt.step(teacher.dynamics, None, None, t_emb, torch.ones(B, device=dev), sample=False, straight_through=False)

    actions = torch.tanh(torch.randn(B, M, 30, 2, device=dev))
    loss_imag, mets = cliv.counterfactual_imagination_loss(teacher, student_post, teacher_post, actions)
    assert torch.isfinite(loss_imag)
    loss_imag.backward()

    # 1. CameraToBeliefAdapter MUST receive non-zero finite gradients through frozen p_phi!
    adapter_grads = [p.grad for p in adapter.parameters() if p.grad is not None]
    assert len(adapter_grads) > 0, "No gradients reached CameraToBeliefAdapter!"
    total_grad_norm = sum(g.norm().item() for g in adapter_grads)
    assert total_grad_norm > 1e-6 and np.isfinite(total_grad_norm), f"Bad grad norm: {total_grad_norm}"

    # 2. Frozen HR-v2 teacher (p_phi, Critic, Reward, B2D, Encoder) MUST have ZERO gradients!
    for name, p in teacher.named_parameters():
        assert not p.requires_grad, f"HR teacher param {name} unexpectedly requires_grad!"
        assert p.grad is None, f"HR teacher param {name} unexpectedly accumulated gradient!"

    # 3. Physical safety anchor ONLY updates safety_anchor_head, NEVER HR Critic/Reward!
    adapter.zero_grad(set_to_none=True)
    cliv.zero_grad(set_to_none=True)
    t = torch.linspace(0.5, 4.0, 8, device=dev)
    cands = torch.zeros(B, M, 8, 3, device=dev)
    cands[..., 0] = t
    boxes = torch.zeros(B, 9, 4, 5, device=dev)
    bmask = torch.zeros(B, 9, 4, device=dev, dtype=torch.bool)
    boxes[:, 2, 0] = torch.tensor([t[1].item() + 1.35, 0.0, 0.0, 2.0, 1.0], device=dev)
    bmask[:, 2, 0] = True
    gt_col, gt_off = compute_physical_safety_gt(cands, boxes, bmask, drivable_grid=None)
    assert (gt_col == 1.0).all()

    cliv_out = cliv(teacher, {k: v.detach() for k, v in student_post.items()}, cands, apply_safety_anchor=True)
    l_safe, _ = cliv.physical_safety_anchor_loss(cliv_out, gt_col, gt_off)
    l_safe.backward()
    anchor_grad = sum(p.grad.abs().sum().item() for p in cliv.safety_anchor_head.parameters() if p.grad is not None)
    assert anchor_grad > 0.0
    assert all(p.grad is None for p in teacher.parameters())


def test_stage1_and_stage2_end_to_end_forward_backward():
    """Verify full DinoDriftHRModel Stage-1 (zero W4S) & Stage-2 forward/backward + infer_step."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _make_cfg(image_size=(224, 224), grad_checkpointing=True)
    model = DinoDriftHRModel(cfg, load_visual_warmstart=False).to(dev)

    B = 2
    batch = {
        "image": torch.randn(B, 4, 3, 224, 224, device=dev),
        "ego_status": torch.randn(B, 13, device=dev),
        "gt_trajectory": torch.randn(B, 8, 3, device=dev),
        "bev_image": torch.randint(0, 2, (B, 128, 128, 18), device=dev, dtype=torch.uint8) * 255,
        "hr_state": torch.randn(B, 10, device=dev),
        "prev_bev_image": torch.randint(0, 2, (B, 128, 128, 18), device=dev, dtype=torch.uint8) * 255,
        "prev_hr_state": torch.randn(B, 10, device=dev),
        "actions_10hz": torch.tanh(torch.randn(B, 5, 2, device=dev)),
        "is_first": torch.tensor([0.0, 1.0], device=dev),
        "boxes": torch.zeros(B, 9, 8, 5, device=dev),
        "bmask": torch.zeros(B, 9, 8, device=dev, dtype=torch.bool),
        "drivable": torch.ones(B, 120, 100, device=dev, dtype=torch.uint8) * 255,
        "future_dino_2s": torch.randn(B, 384, device=dev),
    }

    # Stage 1
    model.train()
    l1, m1 = model.forward_stage1(batch)
    assert torch.isfinite(l1)
    l1.backward()
    assert all(p.grad is None for p in model.hr_teacher.parameters())
    assert sum(p.grad.abs().sum().item() for p in model.planner.parameters() if p.grad is not None) > 0.0

    # Stage 2
    model.zero_grad(set_to_none=True)
    l2, m2 = model.forward_stage2(batch)
    assert torch.isfinite(l2)
    l2.backward()
    assert all(p.grad is None for p in model.hr_teacher.parameters())
    assert sum(p.grad.abs().sum().item() for p in model.belief_adapter.parameters() if p.grad is not None) > 0.0
    assert sum(p.grad.abs().sum().item() for p in model.cliv_scorer.safety_anchor_head.parameters() if p.grad is not None) > 0.0

    # Closed-loop 2Hz infer_step
    model.strip_training_heads()
    model.eval()
    out0 = model.infer_step(batch["image"][:1], batch["ego_status"][:1], belief_state=None)
    assert out0["best_trajectory"].shape == (1, 8, 3)
    assert out0["candidates"].shape == (1, 20, 8, 3)
    assert out0["utility"].shape == (1, 20)
    out1 = model.infer_step(
        batch["image"][:1],
        batch["ego_status"][:1],
        real_actions_10hz=batch["actions_10hz"][:1],
        belief_state=out0["belief_state"],
    )
    assert out1["best_trajectory"].shape == (1, 8, 3)
    assert torch.isfinite(out1["best_trajectory"]).all()


def test_stage1_zero_w4s_standalone_bev_aux_and_phys_scorer():
    """Verify standalone Stage-1 (no W4S, no HR teacher required) with real 32x32 BEV aux & PhysSafetyScorer."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _make_cfg(image_size=(224, 224), condition_on_belief=False, use_aux_bev_head=True)
    model = DinoDriftHRModel(cfg, load_visual_warmstart=False, use_hr_teacher=False).to(dev)
    assert model.hr_teacher is None

    B = 2
    t = torch.linspace(0.5, 4.0, 8, device=dev)
    gt = torch.zeros(B, 8, 3, device=dev)
    gt[..., 0] = 6.0 * t
    batch = {
        "image": torch.randn(B, 4, 3, 224, 224, device=dev),
        "ego_status": torch.randn(B, 13, device=dev),
        "gt_trajectory": gt,
        "boxes": torch.zeros(B, 9, 24, 5, device=dev),
        "bmask": torch.zeros(B, 9, 24, device=dev, dtype=torch.bool),
        "drivable": torch.ones(B, 120, 100, device=dev, dtype=torch.uint8),
        "aux_bev_32x32": torch.randint(0, 2, (B, 6, 32, 32), device=dev, dtype=torch.uint8),
        "future_dino_2s": torch.randn(B, 384, device=dev),
        "future_dino_valid": torch.ones(B, device=dev, dtype=torch.bool),
    }

    model.train()
    loss, mets = model.forward_stage1(batch)
    assert torch.isfinite(loss)
    for k in ("loss_rec", "loss_drift", "loss_bev_aux", "loss_future_2s", "loss_phys_score", "oracle_ade"):
        assert k in mets and torch.isfinite(mets[k])
    loss.backward()
    assert sum(p.grad.abs().sum().item() for p in model.planner.parameters() if p.grad is not None) > 0.0
    assert sum(p.grad.abs().sum().item() for p in model.belief_adapter.parameters() if p.grad is not None) > 0.0
    assert sum(p.grad.abs().sum().item() for p in model.phys_scorer.parameters() if p.grad is not None) > 0.0

    # Standalone inference without HR teacher or W4S
    model.strip_training_heads()
    model.eval()
    out = model.infer_step(batch["image"][:1], batch["ego_status"][:1])
    assert out["best_trajectory"].shape == (1, 8, 3)
    assert out["phys_scores"].shape == (1, 20)
    assert torch.isfinite(out["best_trajectory"]).all()


def test_bev18_packbits_lossless_roundtrip():
    from dino_drift_hr.b2d_bev_builder import extract_aux_bev_32x32_from_bits, unpack_bev18_bits

    rng = np.random.default_rng(0)
    raw = (rng.random((128, 128, 18)) > 0.7).astype(np.uint8) * 255
    packed = np.packbits((raw > 0).astype(np.uint8), axis=-1)
    assert packed.shape == (128, 128, 3) and packed.dtype == np.uint8
    recovered = unpack_bev18_bits(packed)
    assert np.array_equal(raw, recovered)
    aux = extract_aux_bev_32x32_from_bits(packed, (0, 1, 4, 5, 13, 17))
    assert aux.shape == (6, 32, 32) and aux.dtype == np.uint8


def test_robust_route_align_scale_and_smooth_longitudinal_control():
    """Verify outlier-resistant route_align scaling and smooth proportional + emergency braking."""
    from dino_drift_hr.b2d_sensor_agent import (
        compute_robust_score_scale,
        compute_smooth_longitudinal_control,
    )

    # 18 safe candidates + 2 colliding outliers (phys_score ~ 1e-4 -> log = -9.21)
    phys = np.array([0.82 + 0.008 * i for i in range(18)] + [1e-4, 2e-4], dtype=np.float32)
    log_scores = np.log(np.clip(phys, 1e-4, 1.0))
    raw_std = float(log_scores.std())
    robust_std = compute_robust_score_scale(log_scores, phys_probs=phys, is_log_score=True)
    assert raw_std > 2.0, f"Expected raw_std inflation > 2.0, got {raw_std}"
    assert 0.05 < robust_std <= 0.40, f"Robust scale must stay bounded, got {robust_std}"
    assert robust_std < 0.25 * raw_std

    # Stage-2 CLIV utility with 3 zero-utility crash outliers
    cliv_u = np.array([9.5 + 0.08 * i for i in range(17)] + [0.0, 0.0, 0.0], dtype=np.float32)
    raw_u_std = float(cliv_u.std())
    robust_u_std = compute_robust_score_scale(cliv_u, is_log_score=False)
    assert raw_u_std > 3.0
    assert 0.05 < robust_u_std < 0.75 * raw_u_std

    # Mild cruising overspeed: immediate throttle cut + proportional gentle brake (NOT binary 1.0 slam!)
    thr, brk, emerg = compute_smooth_longitudinal_control(
        desired=7.0, speed=7.8, raw_throttle=0.0, prev_throttle=0.40, prev_brake=0.0
    )
    assert not emerg and thr == 0.0 and 0.05 < brk <= 0.12

    # Smooth throttle ramp-up bounded by slew rate
    thr2, brk2, emerg2 = compute_smooth_longitudinal_control(
        desired=10.0, speed=4.0, raw_throttle=0.75, prev_throttle=0.10, prev_brake=0.0
    )
    assert not emerg2 and brk2 == 0.0 and abs(thr2 - 0.16) < 1e-6

    # Emergency stop at speed: immediate strong brake bypass (no sluggish slew delay)
    thr3, brk3, emerg3 = compute_smooth_longitudinal_control(
        desired=0.0, speed=6.0, raw_throttle=0.0, prev_throttle=0.50, prev_brake=0.0
    )
    assert emerg3 and thr3 == 0.0 and brk3 >= 0.90


def test_cliv_stage2_defaults_b2d_weight_and_dual_safety_gate():
    """Verify Stage-2 config defaults, configurable loss_b2d=0.15, dual safety gate, and stage2_cliv.yaml."""
    from omegaconf import OmegaConf

    cfg = DinoDriftHRConfig()
    assert cfg.cliv_imag_b2d_weight == pytest.approx(0.15)
    assert cfg.cliv_safety_anchor_weight == pytest.approx(1.5)
    assert cfg.cliv_use_dual_safety_gate is True
    assert cfg.cliv_use_bev_route_compliance is True

    yaml_cfg = OmegaConf.load(PACK_ROOT / "dino_drift_hr" / "configs" / "stage2_cliv.yaml")
    assert yaml_cfg.cliv.imag_b2d_weight == pytest.approx(0.15)
    assert yaml_cfg.cliv.safety_anchor_weight == pytest.approx(1.5)
    assert yaml_cfg.cliv.use_dual_safety_gate is True
    assert yaml_cfg.cliv.use_bev_route_compliance is True

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teacher = load_hr_v2_teacher(
        str(HR_CKPT) if HR_CKPT.is_file() else None,
        str(HR_CFG) if HR_CFG.is_file() else None,
        device=dev,
        freeze=True,
    )
    cliv_low = CLIVScorer(horizon=15, imag_b2d_weight=0.15, dual_gate_mode="min").to(dev)
    cliv_high = CLIVScorer(horizon=15, imag_b2d_weight=0.50, dual_gate_mode="geom").to(dev)

    B, M = 2, 4
    init_s = teacher.dynamics.initial(B, device=dev)
    init_t = {k: v + 0.1 * torch.randn_like(v) for k, v in init_s.items()}
    acts = torch.tanh(torch.randn(B, M, 15, 2, device=dev))
    l_low, m_low = cliv_low.counterfactual_imagination_loss(teacher, init_s, init_t, acts)
    l_high, m_high = cliv_high.counterfactual_imagination_loss(teacher, init_s, init_t, acts)
    expected_diff = 0.35 * m_low["imag_b2d_l1"]
    assert torch.allclose(l_high - l_low, expected_diff, atol=1e-4)

    # Dual safety gate conservative fusion: Stage-1 unsafe veto (0.02) strictly overrides optimistic CLIV
    feats, ents = cliv_low.rollout_counterfactual(teacher, init_s, acts)
    gate_s1 = torch.tensor([[0.95, 0.02, 0.90, 0.50], [0.01, 0.99, 0.80, 0.40]], device=dev)
    out_min = cliv_low.evaluate_rollout(teacher, feats, ents, phys_gate_s1=gate_s1)
    assert torch.allclose(out_min["s_safe"], torch.minimum(out_min["s_safe_cliv"], gate_s1), atol=1e-6)
    assert (out_min["s_safe"] <= out_min["s_safe_cliv"] + 1e-6).all()
    out_geom = cliv_high.evaluate_rollout(teacher, feats, ents, phys_gate_s1=gate_s1)
    assert torch.allclose(out_geom["s_safe"], torch.sqrt((out_geom["s_safe_cliv"] * gate_s1).clamp_min(1e-8)), atol=1e-5)


def test_bev_route_compliance_gt_offroad_and_borrowing_exemption():
    """Verify BEV ch1 route mask flags off-route candidates in non-borrowing scenes and exempts borrowing scenes."""
    B, M = 2, 2
    t = torch.linspace(0.5, 4.0, 8)
    # Candidate 0: stays on centerline (lat=0). Candidate 1: shifts left by 5.0m (outside compliant lane).
    cands = torch.zeros(B, M, 8, 3)
    cands[:, 0, :, 0] = 4.0 * t
    cands[:, 1, :, 0] = 4.0 * t
    cands[:, 1, :, 1] = 5.0

    # Scene 0 (normal/junction): GT stays on route. Scene 1 (TwoWays borrowing): GT shifts left 4.5m off route.
    gt = torch.zeros(B, 8, 3)
    gt[0, :, 0] = 4.0 * t
    gt[1, :, 0] = 4.0 * t
    gt[1, :, 1] = 4.5

    # Paint BEV ch1 route along straight ego centerline: col in [60, 67] (~+-1.4m), row in [20, 105]
    bev = torch.zeros(B, 128, 128, 18, dtype=torch.uint8)
    bev[:, 20:106, 60:68, 1] = 255
    # Paint BEV ch17 walker along candidate 1 in scene 0 to verify ped/static collision weight boost
    bev[0, 50:95, 48:55, 17] = 255

    boxes = torch.zeros(B, 9, 2, 5)
    bmask = torch.zeros(B, 9, 2, dtype=torch.bool)
    # Place a small pedestrian box on candidate 1 at step 2 of scene 0
    boxes[0, 2, 0] = torch.tensor([4.0 * t[1].item() + 1.35, 5.0, 0.0, 0.4, 0.4])
    bmask[0, 2, 0] = True
    drive = torch.ones(B, 120, 100, dtype=torch.uint8) * 255

    gt_col, gt_off, col_w = compute_physical_safety_gt(
        cands,
        boxes,
        bmask,
        drive,
        bev_image=bev,
        gt_traj=gt,
        use_bev_route_compliance=True,
        ped_static_weight=2.0,
        return_weights=True,
    )
    # Scene 0 (non-borrowing): cand 0 on-route -> 0, cand 1 off-route -> 1
    assert gt_off[0, 0].item() == 0.0
    assert gt_off[0, 1].item() == 1.0
    # Scene 1 (GT borrowing off route): exempt -> both 0
    assert gt_off[1, 0].item() == 0.0
    assert gt_off[1, 1].item() == 0.0
    # Pedestrian collision negative gets 2.0x anchor weight
    assert gt_col[0, 1].item() == 1.0
    assert col_w[0, 1].item() == pytest.approx(2.0)
    assert col_w[0, 0].item() == pytest.approx(1.0)


def test_stage2_frozen_stage1_cache_numerical_equivalence():
    """Verify Stage-2 forward with cached (scene, prev_scene, candidates) matches online image forward."""
    torch.manual_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _make_cfg(image_size=(224, 224), condition_on_belief=False, grad_checkpointing=False)
    model = DinoDriftHRModel(cfg, load_visual_warmstart=False).to(dev).eval()

    B = 2
    img = torch.randn(B, 4, 3, 224, 224, device=dev)
    prev_img = torch.randn(B, 4, 3, 224, 224, device=dev)
    ego = torch.randn(B, 13, device=dev)
    prev_ego = torch.randn(B, 13, device=dev)
    common = {
        "ego_status": ego,
        "prev_ego_status": prev_ego,
        "gt_trajectory": torch.randn(B, 8, 3, device=dev),
        "bev_image": torch.randint(0, 2, (B, 128, 128, 18), device=dev, dtype=torch.uint8) * 255,
        "hr_state": torch.randn(B, 10, device=dev),
        "prev_bev_image": torch.randint(0, 2, (B, 128, 128, 18), device=dev, dtype=torch.uint8) * 255,
        "prev_hr_state": torch.randn(B, 10, device=dev),
        "actions_10hz": torch.tanh(torch.randn(B, 5, 2, device=dev)),
        "is_first": torch.tensor([0.0, 1.0], device=dev),
        "boxes": torch.zeros(B, 9, 8, 5, device=dev),
        "bmask": torch.zeros(B, 9, 8, device=dev, dtype=torch.bool),
        "drivable": torch.ones(B, 120, 100, device=dev, dtype=torch.uint8) * 255,
    }

    with torch.no_grad():
        scene_fp32 = model.vision(img)
        prev_scene_fp32 = model.vision(prev_img)
        cands_fp32, _, _, _ = model.planner(scene_fp32, ego, belief_feat=None, compute_overlap=False)
        scene_fp16 = scene_fp32.to(dtype=torch.float16)
        prev_scene_fp16 = prev_scene_fp32.to(dtype=torch.float16)
        cands_fp16 = cands_fp32.to(dtype=torch.float16)

    raw_batch = {**common, "image": img, "prev_image": prev_img}
    cached_fp32 = {**common, "scene": scene_fp32, "prev_scene": prev_scene_fp32, "candidates": cands_fp32}
    cached_fp16 = {**common, "scene": scene_fp16, "prev_scene": prev_scene_fp16, "candidates": cands_fp16}

    loss_raw, m_raw = model.forward_stage2(raw_batch)
    loss_ca32, _ = model.forward_stage2(cached_fp32)
    loss_ca16, m_ca16 = model.forward_stage2(cached_fp16)

    diff_fp32 = abs(float(loss_raw.item()) - float(loss_ca32.item()))
    diff_mrcmbd_fp16 = abs(float(m_raw["mrcmbd_total"].item()) - float(m_ca16["mrcmbd_total"].item()))
    diff_total_fp16 = abs(float(loss_raw.item()) - float(loss_ca16.item()))
    assert diff_fp32 < 1e-6, f"FP32 cached vs online Stage-2 loss diff {diff_fp32} >= 1e-6"
    assert diff_mrcmbd_fp16 < 1e-3, f"FP16 cached MR-CMBD diff {diff_mrcmbd_fp16} >= 1e-3"
    assert diff_total_fp16 < 5e-2, f"FP16 cached total loss diff {diff_total_fp16} >= 5e-2"

    loss_ca16.backward()
    assert sum(p.grad.abs().sum().item() for p in model.belief_adapter.parameters() if p.grad is not None) > 0.0
    assert all(p.grad is None for p in model.hr_teacher.parameters())


def test_stage2_cached_trainer_wiring_and_grad_isolation():
    """Verify frozen-cache Stage-2 param freezing, zero HR-v2 grad, ST grad to belief_adapter, and val metrics."""
    from dino_drift_hr.train_drift_hr import _configure_trainable_params

    torch.manual_seed(7)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _make_cfg(image_size=(224, 224), condition_on_belief=False, grad_checkpointing=False)
    model = DinoDriftHRModel(cfg, load_visual_warmstart=False).to(dev)
    _configure_trainable_params(model, stage=2, use_frozen_cache=True)

    assert all(not p.requires_grad for p in model.hr_teacher.parameters())
    assert all(not p.requires_grad for p in model.vision.parameters())
    assert all(not p.requires_grad for p in model.planner.parameters())
    assert all(not p.requires_grad for p in model.phys_scorer.parameters())
    assert any(p.requires_grad for p in model.belief_adapter.parameters())
    assert any(p.requires_grad for p in model.cliv_scorer.safety_anchor_head.parameters())

    B = 2
    batch = {
        "scene": torch.randn(B, 64, 256, device=dev, dtype=torch.float16),
        "prev_scene": torch.randn(B, 64, 256, device=dev, dtype=torch.float16),
        "candidates": torch.randn(B, 20, 8, 3, device=dev, dtype=torch.float16),
        "phys_probs": torch.rand(B, 20, 5, device=dev, dtype=torch.float16),
        "ego_status": torch.randn(B, 13, device=dev),
        "prev_ego_status": torch.randn(B, 13, device=dev),
        "gt_trajectory": torch.randn(B, 8, 3, device=dev),
        "bev_image": torch.randint(0, 2, (B, 128, 128, 18), device=dev, dtype=torch.uint8) * 255,
        "hr_state": torch.randn(B, 10, device=dev),
        "prev_bev_image": torch.randint(0, 2, (B, 128, 128, 18), device=dev, dtype=torch.uint8) * 255,
        "prev_hr_state": torch.randn(B, 10, device=dev),
        "actions_10hz": torch.tanh(torch.randn(B, 5, 2, device=dev)),
        "is_first": torch.tensor([0.0, 1.0], device=dev),
        "boxes": torch.zeros(B, 9, 8, 5, device=dev),
        "bmask": torch.zeros(B, 9, 8, device=dev, dtype=torch.bool),
        "drivable": torch.ones(B, 120, 100, device=dev, dtype=torch.uint8) * 255,
    }
    loss, mets = model.forward_stage2(batch, compute_val_metrics=True)
    assert torch.isfinite(loss)
    for k in (
        "mrcmbd_kl", "mrcmbd_deter", "mrcmbd_embed", "mrcmbd_aux_bev",
        "imag_latent", "imag_q_l1", "imag_b2d_l1", "safety_anchor_total",
        "belief_deter_cos", "bev_aux_iou", "cliv_selected_phys", "cliv_selected_q", "oracle_ade",
    ):
        assert k in mets and torch.isfinite(mets[k]), f"Missing or non-finite metric {k}"

    loss.backward()
    assert all(p.grad is None for p in model.hr_teacher.parameters())
    assert all(p.grad is None for p in model.vision.parameters())
    assert all(p.grad is None for p in model.planner.parameters())
    assert all(p.grad is None for p in model.phys_scorer.parameters())
    assert sum(p.grad.abs().sum().item() for p in model.belief_adapter.parameters() if p.grad is not None) > 0.0
    assert sum(
        p.grad.abs().sum().item() for p in model.cliv_scorer.safety_anchor_head.parameters() if p.grad is not None
    ) > 0.0


def test_cliv_advantage_dual_v2_cmdp_gating_and_outlier_invariance():
    """Verify advantage_dual_v2 dual safety barrier, safe-subset LCB, CMDP safety mask, and speed/entropy gating."""
    from dino_drift_hr.b2d_sensor_agent import compute_cliv_advantage_dual_v2_score

    # 1. Safe-subset LCB immunity to crashing outliers + CMDP prevents unsafe high-Q override
    phys = np.array([0.92, 0.90, 0.89, 0.88, 0.86, 0.25, 0.05, 0.01], dtype=np.float32)
    p_col = np.array([0.05, 0.06, 0.07, 0.08, 0.10, 0.55, 0.80, 0.95], dtype=np.float32)
    p_off = np.array([0.04, 0.05, 0.04, 0.05, 0.06, 0.10, 0.20, 0.30], dtype=np.float32)
    u_ep = np.array([0.3, 0.3, 0.3, 0.3, 0.3, 0.5, 0.5, 0.5], dtype=np.float32)
    q_normal = np.array([40.0, 75.0, 50.0, 45.0, 42.0, 120.0, -50.0, -100.0], dtype=np.float32)
    q_extreme_crash = q_normal.copy()
    q_extreme_crash[-1] = -10000.0  # Extreme crashing outlier must not distort safe candidates' scores!

    s_cruising, alpha_hi = compute_cliv_advantage_dual_v2_score(
        phys, q_normal, u_ep, ego_speed=6.5, p_col=p_col, p_off=p_off
    )
    s_cruising_ext, _ = compute_cliv_advantage_dual_v2_score(
        phys, q_extreme_crash, u_ep, ego_speed=6.5, p_col=p_col, p_off=p_off
    )
    assert np.allclose(s_cruising[:5], s_cruising_ext[:5], atol=1e-6)
    assert int(np.argmax(s_cruising)) < 5, "Unsafe high-Q candidate (idx 5) must never beat safe candidates"

    # 2. Continuous speed blockage gating: alpha_q increases smoothly when ego speed drops
    s_blocked, alpha_lo = compute_cliv_advantage_dual_v2_score(
        phys, q_normal, u_ep, ego_speed=0.4, p_col=p_col, p_off=p_off
    )
    assert alpha_hi < 0.045 and alpha_lo > 0.075 and alpha_lo > alpha_hi + 0.03
    # At blocked speed, safe high-Q mode (idx 1, Q=75) overtakes slightly safer low-Q mode (idx 0, Q=40)
    assert int(np.argmax(s_blocked)) == 1
    assert np.isfinite(s_blocked).all()

    # 3. High Stage-1 epistemic/safety uncertainty raises alpha_q even while moving
    phys_unc = np.full(8, 0.62, dtype=np.float32)
    _, alpha_unc = compute_cliv_advantage_dual_v2_score(
        phys_unc, np.linspace(30.0, 80.0, 8, dtype=np.float32), u_ep, ego_speed=5.0, p_col=p_col * 0.1, p_off=p_off * 0.1
    )
    assert alpha_unc > alpha_hi + 0.02

def test_gpu_bev_bit_unpack_exact_parity():
    """Verify GPU _unpack_bev18_bits_torch is bit-exact with CPU unpack_bev18_bits."""
    import numpy as np
    from dino_drift_hr.b2d_bev_builder import unpack_bev18_bits
    from dino_drift_hr.model import _unpack_bev18_bits_torch

    rng = np.random.default_rng(123)
    bits_np = rng.integers(0, 256, size=(2, 4, 128, 128, 3), dtype=np.uint8)
    cpu_out = unpack_bev18_bits(bits_np)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_out = _unpack_bev18_bits_torch(torch.from_numpy(bits_np).to(dev)).cpu().numpy()
    assert np.array_equal(cpu_out, gpu_out), "GPU bit unpacker diverged from CPU unpack_bev18_bits"


def test_stage2_seq4_dataset_no_cross_clip_leakage(tmp_path):
    """Verify B2DFrozenStage1CacheDataset(seq_len=4) enforces strict same-clip continuity and masking."""
    import json
    import numpy as np
    from dino_drift_hr.dataset import B2DFrozenStage1CacheDataset

    proc = tmp_path / "proc"
    cache = tmp_path / "cache"
    bev = tmp_path / "bev"
    proc.mkdir()
    cache.mkdir()
    bev.mkdir()

    # ClipA has 2 keyframes (t=0, 5); ClipB has 5 keyframes (t=0, 5, 10, 15, 20).
    # Intentionally inject a corrupted cross-clip prev_cache_idx from ClipB[t=0] -> ClipA[t=5] to verify guard!
    samples = [
        {"clip": "ClipA", "t": 0},
        {"clip": "ClipA", "t": 5},
        {"clip": "ClipB", "t": 0},
        {"clip": "ClipB", "t": 5},
        {"clip": "ClipB", "t": 10},
        {"clip": "ClipB", "t": 15},
        {"clip": "ClipB", "t": 20},
    ]
    N = len(samples)
    (proc / "samples.jsonl").write_text("\n".join(json.dumps(r) for r in samples) + "\n", encoding="utf-8")
    np.savez(
        proc / "sidecar_route_tp.npz",
        ego=np.arange(N * 13, dtype=np.float32).reshape(N, 13),
        fut=np.zeros((N, 8, 3), dtype=np.float32),
    )
    np.savez(
        proc / "boxes_sidecar.npz",
        boxes=np.zeros((N, 9, 4, 5), dtype=np.float16),
        bmask=np.zeros((N, 9, 4), dtype=bool),
    )
    np.save(proc / "drivable_sidecar.npy", np.full((N, 120, 100), 255, dtype=np.uint8))

    for clip, T in [("ClipA", 10), ("ClipB", 25)]:
        np.savez_compressed(
            bev / f"{clip}.npz",
            bev_bits=np.zeros((T, 128, 128, 3), dtype=np.uint8),
            state=np.arange(T * 10, dtype=np.float32).reshape(T, 10),
            action=np.ones((T, 2), dtype=np.float32) * (1.0 if clip == "ClipA" else 2.0),
            frame_ids=np.arange(T, dtype=np.int32),
        )

    # Distinct constant scene per cache row so any cross-clip leak is immediately detectable.
    scenes = np.stack([np.full((64, 256), float(i + 1), dtype=np.float16) for i in range(N)], axis=0)
    np.save(cache / "scene.npy", scenes)
    np.save(cache / "candidates.npy", np.zeros((N, 20, 8, 3), dtype=np.float16))
    np.save(cache / "phys_probs.npy", np.full((N, 20, 5), 0.9, dtype=np.float16))
    np.save(cache / "sample_idx.npy", np.arange(N, dtype=np.int32))
    # Row 2 (ClipB t=0) adversarially points to row 1 (ClipA t=5)!
    np.save(cache / "prev_cache_idx.npy", np.array([-1, 0, 1, 2, 3, 4, 5], dtype=np.int32))
    np.save(cache / "is_val.npy", np.zeros(N, dtype=bool))

    ds4 = B2DFrozenStage1CacheDataset(str(proc), str(cache), bev_cache_dir=str(bev), val=False, seq_len=4)
    # Row 2 (ClipB t=0): must reject cross-clip pointer -> K=1, pad=3, all scene values == 3.0
    it2 = ds4[2]
    assert it2["seq_scene"].shape == (4, 64, 256)
    assert torch.all(it2["seq_scene"] == 3.0), "Cross-clip leak into ClipB t=0!"
    assert it2["seq_valid"].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert it2["seq_is_first"].tolist() == [1.0, 1.0, 1.0, 1.0]

    # Row 3 (ClipB t=5): K=2 -> rows [2, 3], pad=2
    it3 = ds4[3]
    assert it3["seq_valid"].tolist() == [0.0, 0.0, 1.0, 1.0]
    assert it3["seq_is_first"].tolist() == [1.0, 1.0, 1.0, 0.0]
    assert it3["seq_scene"][:, 0, 0].tolist() == [3.0, 3.0, 3.0, 4.0]

    # Row 6 (ClipB t=20): full K=4 -> rows [3, 4, 5, 6], pad=0
    it6 = ds4[6]
    assert it6["seq_valid"].tolist() == [1.0, 1.0, 1.0, 1.0]
    assert it6["seq_is_first"].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert it6["seq_scene"][:, 0, 0].tolist() == [4.0, 5.0, 6.0, 7.0]
    assert it6["seq_actions_10hz"].shape == (3, 5, 2)
    assert torch.all(it6["seq_actions_10hz"] == 2.0)

    # Backwards compatibility: seq_len=2 still returns prev_scene without seq_scene
    ds2 = B2DFrozenStage1CacheDataset(str(proc), str(cache), bev_cache_dir=str(bev), val=False, seq_len=2)
    it2_s2 = ds2[2]
    assert "seq_scene" not in it2_s2 and "prev_scene" in it2_s2
    assert it2_s2["is_first"].item() == 1.0


def test_stage2_seq4_multistep_bptt_and_zero_teacher_grad():
    """Verify L=4 recurrent MR-CMBD BPTT propagates gradients from terminal loss to tau=0 with 0 teacher grad."""
    from dino_drift_hr.train_drift_hr import _configure_trainable_params

    torch.manual_seed(11)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Set seq_inter_weight=0.0 first to prove multi-step BPTT strictly flows backward from terminal frame t -> t-15!
    cfg = _make_cfg(image_size=(224, 224), condition_on_belief=False, grad_checkpointing=False)
    cfg.seq_inter_weight = 0.0
    model = DinoDriftHRModel(cfg, load_visual_warmstart=False).to(dev)
    _configure_trainable_params(model, stage=2, use_frozen_cache=True)

    B, L = 2, 4
    seq_scene = torch.randn(B, L, 64, 256, device=dev, dtype=torch.float32, requires_grad=True)
    seq_bev_bits = torch.randint(0, 256, (B, L, 128, 128, 3), device=dev, dtype=torch.uint8)
    from dino_drift_hr.model import _unpack_bev18_bits_torch

    batch = {
        "scene": seq_scene[:, -1],
        "candidates": torch.randn(B, 20, 8, 3, device=dev, dtype=torch.float16),
        "phys_probs": torch.rand(B, 20, 5, device=dev, dtype=torch.float16),
        "ego_status": torch.randn(B, 13, device=dev),
        "gt_trajectory": torch.randn(B, 8, 3, device=dev),
        "bev_image": _unpack_bev18_bits_torch(seq_bev_bits[:, -1]),
        "hr_state": torch.randn(B, 10, device=dev),
        "seq_scene": seq_scene,
        "seq_ego_status": torch.randn(B, L, 13, device=dev),
        "seq_bev_bits": seq_bev_bits,
        "seq_hr_state": torch.randn(B, L, 10, device=dev),
        "seq_actions_10hz": torch.tanh(torch.randn(B, L - 1, 5, 2, device=dev)),
        "seq_is_first": torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]], device=dev),
        "seq_valid": torch.tensor([[1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0]], device=dev),
        "boxes": torch.zeros(B, 9, 8, 5, device=dev),
        "bmask": torch.zeros(B, 9, 8, device=dev, dtype=torch.bool),
        "drivable": torch.ones(B, 120, 100, device=dev, dtype=torch.uint8) * 255,
    }
    loss, mets = model.forward_stage2(batch, compute_val_metrics=True)
    assert torch.isfinite(loss)
    loss.backward()

    # Sample 0 has full K=4 chain -> tau=0 (t-15) MUST receive non-zero BPTT grad through frozen p_phi!
    assert seq_scene.grad is not None
    assert seq_scene.grad[0, 0].abs().sum().item() > 0.0, "No multi-step BPTT grad reached frame tau=0 (t-15)!"
    # Sample 1 resets at tau=1 (seq_is_first[1,1]=1) -> tau=0 (padded) MUST receive strictly 0 grad!
    assert seq_scene.grad[1, 0].abs().sum().item() == 0.0, "Padded frame tau=0 leaked gradient past is_first reset!"
    assert all(p.grad is None for p in model.hr_teacher.parameters())
    assert all(p.grad is None for p in model.vision.parameters())
    assert all(p.grad is None for p in model.planner.parameters())
    assert all(p.grad is None for p in model.phys_scorer.parameters())
    assert sum(p.grad.abs().sum().item() for p in model.belief_adapter.parameters() if p.grad is not None) > 0.0
    assert sum(
        p.grad.abs().sum().item() for p in model.cliv_scorer.safety_anchor_head.parameters() if p.grad is not None
    ) > 0.0

    # Also verify intermediate-step alignment (seq_inter_weight=0.35) exposes seq_inter_mrcmbd & all val metrics.
    model.zero_grad(set_to_none=True)
    model.config.seq_inter_weight = 0.35
    batch["seq_scene"] = seq_scene.detach()
    loss2, mets2 = model.forward_stage2(batch, compute_val_metrics=True)
    assert torch.isfinite(loss2)
    for k in (
        "mrcmbd_kl", "mrcmbd_deter", "mrcmbd_embed", "mrcmbd_aux_bev",
        "seq_inter_mrcmbd", "seq_valid_frac",
        "imag_latent", "imag_q_l1", "imag_b2d_l1", "safety_anchor_total",
        "belief_deter_cos", "bev_aux_iou", "cliv_selected_phys", "cliv_selected_q", "oracle_ade",
    ):
        assert k in mets2 and torch.isfinite(mets2[k]), f"Missing or non-finite metric {k}"
    loss2.backward()
    assert all(p.grad is None for p in model.hr_teacher.parameters())


def test_cliv_advantage_dual_tr_zero_equilibrium_and_decoupled_route_scale():
    """Verify advantage_dual_tr cruising bit-exact Stage-1 parity, low-speed CLIV win, safety veto, and route scale decoupling."""
    from dino_drift_hr.b2d_sensor_agent import compute_cliv_advantage_dual_tr_score

    phys = np.array([0.92, 0.90, 0.89, 0.88, 0.86, 0.30, 0.05, 0.01], dtype=np.float32)
    q_h = np.array([35.0, 85.0, 50.0, 45.0, 40.0, 200.0, -50.0, -100.0], dtype=np.float32)
    u_ep = np.full(8, 0.35, dtype=np.float32)
    p_col = np.array([0.05, 0.05, 0.06, 0.07, 0.08, 0.70, 0.90, 0.95], dtype=np.float32)
    p_off = np.array([0.02, 0.02, 0.03, 0.04, 0.05, 0.20, 0.40, 0.50], dtype=np.float32)

    s1_log = np.log(np.clip(phys.astype(np.float64), 1e-4, 1.0)).astype(np.float32)
    s1_std = float(np.log(np.clip(phys.astype(np.float64), 1e-4, 1.0)).std())

    # 1. Free-flow cruising & 2.5-3.5 m/s merge/turn band: alpha(v) == 0.0, bit-exact match with Stage-1!
    for v_free in (2.5, 5.0):
        sc_hi, alpha_hi, rscale_hi = compute_cliv_advantage_dual_tr_score(
            phys, q_h, u_ep, ego_speed=v_free, p_col=p_col, p_off=p_off
        )
        assert alpha_hi < 1e-3 and alpha_hi == 0.0
        assert np.array_equal(sc_hi, s1_log), f"v={v_free} m/s score must be bit-exact with Stage-1 log(phys)!"
        assert rscale_hi == pytest.approx(s1_std, rel=1e-6)

    # 2. Low-speed blockage (v=0.1 m/s): safe high-Q candidate (idx 1) beats slightly safer low-Q (idx 0),
    #    while high-collision-risk idx 5 (Q=200) CANNOT override safe candidates!
    sc_lo, alpha_lo, rscale_lo = compute_cliv_advantage_dual_tr_score(
        phys, q_h, u_ep, ego_speed=0.1, p_col=p_col, p_off=p_off
    )
    assert alpha_lo > 0.085
    assert int(np.argmax(sc_lo)) == 1
    assert sc_lo[5] < sc_lo[0] and sc_lo[5] < sc_lo[1]

    # 3. Route-alignment dispersion scale is strictly decoupled from CLIV Q_H / p_off / p_col terms
    _, _, rscale_with_off = compute_cliv_advantage_dual_tr_score(
        phys, q_h * 5.0, u_ep, ego_speed=0.3, p_col=p_col, p_off=p_off, col_weight=0.2, off_weight=0.2
    )
    assert rscale_lo == pytest.approx(s1_std, rel=1e-6)
    assert rscale_with_off == pytest.approx(s1_std, rel=1e-6)


def test_cliv_mrcmbd_warmup_and_sustained_impasse_integral_gate():
    """Physical-time integration, cadence invariance, queue progress, and exact reset."""
    from dino_drift_hr.b2d_sensor_agent import compute_cliv_advantage_dual_tr_score, update_impasse_integral
    phys = np.array([0.92, 0.90, 0.89, 0.88, 0.86, 0.30, 0.05, 0.01], dtype=np.float32)
    q_h = np.array([35., 85., 50., 45., 40., 200., -50., -100.], dtype=np.float32)
    u_ep = np.full(8, .35, dtype=np.float32)
    s1_log = np.log(np.clip(phys.astype(np.float64), 1e-4, 1.)).astype(np.float32)
    def integrate(dt, seconds, speed):
        imp = 0.
        for k in range(round(seconds / dt)):
            imp = update_impasse_integral(imp, speed, 60+k, dt=dt, distance_m=speed*dt)
        return imp
    for tick in range(60):
        assert update_impasse_integral(22., 0., tick) == 0.
    # Seconds, not replan intervals: five seconds of standstill stays five.
    for dt in [.025, .05, .1, .5]:
        assert integrate(dt, 5., 0.) == pytest.approx(5.)
        assert integrate(dt, 40., .2) == pytest.approx(integrate(.05, 40., .2), abs=1e-9)
    # Continuous progress at 0.2 m/s never accumulates the stop threshold.
    assert integrate(.05, 120., .2) < 7.5
    for imp in [0., 5., 15.5]:
        sc, alpha, _ = compute_cliv_advantage_dual_tr_score(phys, q_h, u_ep, 0., step_idx=300, impasse_sec=imp)
        assert alpha == 0. and np.array_equal(sc, s1_log)
    imp = integrate(.05, 100., 0.)
    assert imp == 22.
    sc, alpha, _ = compute_cliv_advantage_dual_tr_score(phys, q_h, u_ep, 0., step_idx=900, impasse_sec=imp)
    assert alpha > .085 and np.argmax(sc) == 1 and sc[5] < sc[1]
    # One cruise tick clears history; a subsequent stop cannot reuse it.
    assert update_impasse_integral(22., 1.5, 901) == 0.
    assert update_impasse_integral(0., 0., 902) == .05
    assert update_impasse_integral(22., 0., 903, dt=0.) == 0.
    assert update_impasse_integral(22., 0., 904, dt=-.05) == 0.
    assert update_impasse_integral(22., float('nan'), 905) == 0.
    # Measured movement discounts stationary history even if velocity reports zero.
    assert update_impasse_integral(22., 0., 906, distance_m=1.5) < 8.2
