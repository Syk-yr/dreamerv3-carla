"""Unit tests for HR-v3 distilled TemporalBEVScorer, DINOv2 pooled patches, and SensorAgent hook."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[3]
AGENT_ROOT = REPO_ROOT / "agent"
for _p in (str(REPO_ROOT), str(AGENT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent.dino_drift_hr.config import DinoDriftHRConfig
from agent.dino_drift_hr.distilled_scorer.extract_patch_cache import build_rel_poses_3f
from agent.dino_drift_hr.distilled_scorer.model import (
    DistilledScorerConfig,
    TemporalBEVScorer,
    compose_se2,
    load_distilled_scorer,
    relative_pose_2d,
    warp_bev_to_current,
    xy_to_bev_grid,
)
from agent.dino_drift_hr.distilled_scorer.train import (
    build_history_indices,
    build_occ_targets,
    compute_distill_loss,
)
from agent.dino_drift_hr.encoder.four_view_dinov2 import FourViewEncoder
from agent.dino_drift_hr.model import DinoDriftHRModel
from agent.dino_drift_hr import b2d_sensor_agent as sensor_mod


def test_four_view_encoder_patch_pool_parity():
    torch.manual_seed(0)
    cfg = DinoDriftHRConfig(image_size=(224, 140), use_lora=True, lora_rank=8)
    enc = FourViewEncoder(cfg, official_pretrained=False).eval()
    imgs = torch.randn(2, 4, 3, 140, 224)

    with torch.no_grad():
        scene_only = enc(imgs)
        scene_p, patches = enc(imgs, patch_pool_size=(6, 10))
        scene_fp, front, patches_fp = enc(imgs, return_front=True, patch_pool_size=(6, 10))

    assert scene_only.shape == (2, 64, 256)
    assert patches.shape == (2, 240, 384)
    assert torch.allclose(scene_only, scene_p, atol=1e-6)
    assert torch.allclose(scene_only, scene_fp, atol=1e-6)
    assert torch.allclose(patches, patches_fp, atol=1e-6)

    # View 0 (F0) pooled tokens must match adaptive_avg_pool2d(front, (6, 10))
    front_pooled = F.adaptive_avg_pool2d(front.permute(0, 3, 1, 2), (6, 10)).flatten(2).transpose(1, 2)
    assert torch.allclose(patches[:, :60, :], front_pooled, atol=1e-5)


def test_se2_relative_pose_and_bev_warp_geometry():
    # 1. Exact SE(2) chaining parity against world-pose difference
    p0 = np.array([10.0, -3.5, 0.4], dtype=np.float64)
    p1 = np.array([14.2, -1.1, 0.95], dtype=np.float64)
    p2 = np.array([16.8, 3.7, 1.72], dtype=np.float64)
    t01 = relative_pose_2d(p0, p1)
    t12 = relative_pose_2d(p1, p2)
    t02_direct = relative_pose_2d(p0, p2)
    t02_chain = compose_se2(t01, t12)
    np.testing.assert_allclose(t02_chain, t02_direct, atol=1e-5)

    # 2. Verify warp_bev_to_current on synthetic Gaussian obstacles on a 64x64 metric grid
    G = 64
    gy_1d = torch.linspace(-1.0, 1.0, G)
    gx_1d = torch.linspace(-1.0, 1.0, G)
    gy_g, gx_g = torch.meshgrid(gy_1d, gx_1d, indexing="ij")
    x_grid = ((127.0 - 24.0) - 0.5 * (gy_g + 1.0) * 127.0) / 2.5
    y_grid = (0.5 * 127.0 - 0.5 * (gx_g + 1.0) * 127.0) / 2.5

    def make_blob(x0: float, y0: float) -> torch.Tensor:
        return torch.exp(-((x_grid - x0) ** 2 + (y_grid - y0) ** 2) / (2.0 * 1.2 ** 2))[None, None]

    def peak_xy(bev_map: torch.Tensor):
        idx = int(bev_map.flatten().argmax().item())
        r, c = divmod(idx, G)
        return float(x_grid[r, c].item()), float(y_grid[r, c].item())

    # Case A: ego drives forward +6.0m -> static obstacle at (20, 0) moves to (14, 0)
    b_prev = make_blob(20.0, 0.0)
    warped = warp_bev_to_current(b_prev, torch.tensor([[6.0, 0.0, 0.0]]))
    px, py = peak_xy(warped)
    assert abs(px - 14.0) < 0.6 and abs(py - 0.0) < 0.6

    # Case B: ego rotates +90 deg CCW in place -> obstacle on left (0, +12) moves ahead (+12, 0)
    b_prev = make_blob(0.0, 12.0)
    warped = warp_bev_to_current(b_prev, torch.tensor([[0.0, 0.0, math.pi / 2.0]]))
    px, py = peak_xy(warped)
    assert abs(px - 12.0) < 0.6 and abs(py - 0.0) < 0.6

    # Case C: combined translation + rotation
    rel = np.array([4.0, -1.5, 0.35], dtype=np.float32)
    # Static point in cur frame at (15.0, 3.0) -> compute its prev-frame position analytically
    c, s = math.cos(float(rel[2])), math.sin(float(rel[2]))
    x_p = float(rel[0]) + c * 15.0 - s * 3.0
    y_p = float(rel[1]) + s * 15.0 + c * 3.0
    warped = warp_bev_to_current(make_blob(x_p, y_p), torch.from_numpy(rel).unsqueeze(0))
    px, py = peak_xy(warped)
    assert abs(px - 15.0) < 0.6 and abs(py - 3.0) < 0.6


def test_temporal_bev_scorer_step0_parity_online_equivalence_and_ckpt_roundtrip(tmp_path: Path):
    torch.manual_seed(7)
    cfg = DistilledScorerConfig(
        patch_pool_size=(6, 10),
        bev_dim=64,
        hidden_dim=96,
        horizon_dim=32,
        num_frames=3,
        num_bev_horizons=4,
        use_scene_tokens=True,
        use_bev_self_attn=True,
        safety_only_residual=True,
        delta_bound=2.5,
    )
    # Match load_distilled_scorer's frozen inference kernels even with odd CPU thread counts.
    scorer = TemporalBEVScorer(cfg).eval().requires_grad_(False)

    B, T, M = 2, 3, 20
    patches_hist = torch.randn(B, T, 240, 384)
    scene_hist = torch.randn(B, T, 64, 256)
    ego_hist = torch.randn(B, T, 13)
    rel_poses = torch.tensor(
        [
            [[6.0, 0.4, 0.08], [3.0, 0.1, 0.04], [0.0, 0.0, 0.0]],
            [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        ],
        dtype=torch.float32,
    )
    cands = torch.randn(B, M, 8, 3) * 5.0
    base_logits = torch.randn(B, M, 5)

    # 1. Step-0 exact Stage-1 parity (zero-init residual head)
    with torch.no_grad():
        out0 = scorer(
            patches_hist, ego_hist, rel_poses, cands, base_logits, scene_hist=scene_hist, return_aux=False
        )
    assert "pred_bev_f16" not in out0 and "pred_occ" not in out0
    assert torch.allclose(out0["delta_logits"], torch.zeros_like(base_logits), atol=1e-7)
    assert torch.allclose(out0["phys_logits"], base_logits, atol=1e-7)

    # 2. Perturb final layer and verify:
    #    - EP (ch3) & Comfort (ch4) remain strictly locked to Stage-1 (zero residual)
    #    - Safety deltas (NC, DAC, TTC) stay strictly within [-delta_bound, +delta_bound]
    #    - Online per-frame encode_frame(..., scene=...) == batched forward
    with torch.no_grad():
        scorer.score_head[-1].weight.normal_(0.0, 5.0)
        scorer.score_head[-1].bias.normal_(0.0, 5.0)
        batched = scorer(
            patches_hist, ego_hist, rel_poses, cands, base_logits, scene_hist=scene_hist, return_aux=False
        )
        assert torch.allclose(batched["delta_logits"][..., 3:], torch.zeros(B, M, 2), atol=0.0)
        assert torch.allclose(batched["phys_logits"][..., 3:], base_logits[..., 3:], atol=0.0)
        assert float(batched["delta_logits"][..., :3].abs().max().item()) <= cfg.delta_bound + 1e-6

        bev_frames = [
            scorer.encode_frame(patches_hist[:, t], ego_hist[:, t], scene=scene_hist[:, t])
            for t in range(T)
        ]
        online = scorer.score_from_bev_history(
            torch.stack(bev_frames, dim=1), rel_poses, cands, base_logits, return_aux=False
        )
    assert torch.allclose(batched["phys_logits"], online["phys_logits"], atol=1e-5)

    # 3. Checkpoint save/load strict EMA round-trip with all aux heads stripped
    ckpt = tmp_path / "scorer.pt"
    ema_sd = {k: v.clone() for k, v in scorer.state_dict().items()}
    torch.save({"scorer_config": cfg.to_dict(), "state_dict": scorer.state_dict(), "ema_state_dict": ema_sd}, ckpt)
    loaded, _ = load_distilled_scorer(str(ckpt), device="cpu", use_ema=True)
    for name, value in loaded.state_dict().items():
        assert torch.equal(value, ema_sd[name])
    assert (
        loaded.aux_bev_f16 is None
        and loaded.aux_occ is None
        and loaded.aux_occ_cur is None
        and loaded.aux_occ_fut is None
    )
    with torch.no_grad():
        out_loaded = loaded(
            patches_hist, ego_hist, rel_poses, cands, base_logits, scene_hist=scene_hist, return_aux=False
        )
    assert torch.allclose(batched["phys_logits"], out_loaded["phys_logits"], atol=1e-6)


def test_legacy_v1_config_backward_compatibility(tmp_path: Path):
    # Legacy Exp1 scorer_config dict (no version / use_scene_tokens / num_bev_horizons keys)
    legacy_dict = {
        "patch_pool_size": [6, 10],
        "num_views": 4,
        "patch_dim": 384,
        "ego_dim": 13,
        "bev_dim": 32,
        "bev_grid_size": 16,
        "num_frames": 3,
        "num_heads": 4,
        "hidden_dim": 48,
        "occ_horizons": 3,
    }
    cfg = DistilledScorerConfig.from_dict(legacy_dict)
    assert cfg.version == 1
    assert cfg.use_scene_tokens is False
    assert cfg.use_bev_self_attn is False
    assert cfg.num_bev_horizons == 1
    assert cfg.safety_only_residual is False
    assert cfg.delta_bound == 0.0

    scorer = TemporalBEVScorer(cfg).eval()
    ckpt = tmp_path / "legacy.pt"
    torch.save({"scorer_config": legacy_dict, "state_dict": scorer.state_dict()}, ckpt)
    loaded, _ = load_distilled_scorer(str(ckpt), device="cpu", use_ema=False)
    out = loaded(
        torch.randn(1, 3, 240, 384),
        torch.randn(1, 3, 13),
        torch.zeros(1, 3, 3),
        torch.randn(1, 20, 8, 3),
        torch.randn(1, 20, 5),
    )
    assert out["phys_logits"].shape == (1, 20, 5)


def test_distill_loss_hygiene_5h_occ_ablation_and_grad_flow():
    torch.manual_seed(11)
    cfg = DistilledScorerConfig(
        patch_pool_size=(6, 10),
        bev_dim=64,
        hidden_dim=96,
        horizon_dim=32,
        num_frames=3,
        num_bev_horizons=4,
        use_scene_tokens=True,
        use_bev_self_attn=True,
        safety_only_residual=True,
        delta_bound=2.5,
        occ_horizons=5,
    )
    scorer = TemporalBEVScorer(cfg).train()

    B, T, M = 2, 3, 20
    patches_hist = torch.randn(B, T, 240, 384)
    scene_hist = torch.randn(B, T, 64, 256)
    ego_hist = torch.randn(B, T, 13)
    rel_poses = torch.zeros(B, T, 3)
    cands = torch.randn(B, M, 8, 3) * 4.0
    base_logits = torch.randn(B, M, 5)
    gt_orig_5 = torch.rand(B, M, 5)
    gt_orig_5[..., 0] = (gt_orig_5[..., 0] > 0.3).float()
    t_logits_a = torch.randn(B, M, 5)
    t_logits_b = t_logits_a.clone()
    t_logits_a[..., 1] = -10.0  # extreme HR-v3 DAC_rc logit
    t_logits_b[..., 1] = +10.0
    t_logits_a[..., 3] = -10.0  # extreme HR-v3 EP logit
    t_logits_b[..., 3] = +10.0
    t_logits_a[..., 4] = -10.0  # extreme HR-v3 Comfort noise logit
    t_logits_b[..., 4] = +10.0
    t_bev = torch.randn(B, 192, 16, 16)

    # 5-horizon occupancy targets: t=0s, +1s, +2s, +3s, +4s
    agent_cur = torch.zeros(B, 24, 11)
    agent_fut = torch.zeros(B, 24, 8, 3)
    agent_mask = torch.zeros(B, 24)
    agent_cur[:, 0, 0] = 15.0
    agent_cur[:, 0, 8] = 1.0  # vehicle at t=0
    agent_mask[:, 0] = 1.0
    agent_cur[:, 1, 9] = 1.0  # walker at t=+1s and t=+4s
    agent_fut[:, 1, 1, 0] = 10.0
    agent_fut[:, 1, 1, 1] = 5.0
    agent_fut[:, 1, 7, 0] = 12.0
    agent_fut[:, 1, 7, 1] = -4.0
    agent_mask[:, 1] = 1.0
    occ_tgt = build_occ_targets(agent_cur, agent_fut, agent_mask, horizons=(-1, 1, 3, 5, 7))
    assert occ_tgt.shape == (B, 5, 2, 32, 32)
    assert occ_tgt[0, 0, 0].max().item() == 1.0  # vehicle at t=0s
    assert occ_tgt[0, 1, 1].max().item() == 1.0  # walker at t=+1s
    assert occ_tgt[0, 4, 1].max().item() == 1.0  # walker at t=+4s

    out = scorer(
        patches_hist, ego_hist, rel_poses, cands, base_logits, scene_hist=scene_hist, return_aux=True
    )
    assert out["pred_occ"].shape == (B, 5, 2, 32, 32)
    loss_a, mets_a = compute_distill_loss(
        out,
        gt_orig_5=gt_orig_5,
        teacher_logits_5=t_logits_a,
        teacher_bev_f16=t_bev,
        occ_targets=occ_tgt,
        hr_v3_mix=0.6,
        rank_weight=0.0,
        safety_only=True,
    )
    loss_b, mets_b = compute_distill_loss(
        out,
        gt_orig_5=gt_orig_5,
        teacher_logits_5=t_logits_b,
        teacher_bev_f16=t_bev,
        occ_targets=occ_tgt,
        hr_v3_mix=0.6,
        rank_weight=0.0,
        safety_only=True,
    )
    # DAC (ch1), EP (ch3), Comfort (ch4) must be 100% invariant to HR-v3 logits; loss_rank must be 0
    assert mets_a["loss_rank"].item() == 0.0
    assert torch.allclose(loss_a, loss_b, atol=0.0, rtol=0.0)
    assert torch.allclose(mets_a["loss_phys"], mets_b["loss_phys"], atol=0.0, rtol=0.0)

    # gt_only ablation (hr_v3_mix=0, bev_f16_weight=0) must be 100% invariant to all HR-v3 teacher tensors
    loss_gt1, _ = compute_distill_loss(
        out,
        gt_orig_5=gt_orig_5,
        teacher_logits_5=t_logits_a,
        teacher_bev_f16=t_bev,
        occ_targets=occ_tgt,
        hr_v3_mix=0.0,
        bev_f16_weight=0.0,
        rank_weight=0.0,
        safety_only=True,
    )
    loss_gt2, _ = compute_distill_loss(
        out,
        gt_orig_5=gt_orig_5,
        teacher_logits_5=-t_logits_a,
        teacher_bev_f16=-t_bev,
        occ_targets=occ_tgt,
        hr_v3_mix=0.0,
        bev_f16_weight=0.0,
        rank_weight=0.0,
        safety_only=True,
    )
    assert torch.allclose(loss_gt1, loss_gt2, atol=0.0, rtol=0.0)

    # Channel 0 (NC) MUST respond to HR-v3 NC logit when hr_v3_mix > 0
    t_logits_c = t_logits_a.clone()
    t_logits_c[..., 0] = -t_logits_c[..., 0]
    loss_c, _ = compute_distill_loss(
        out,
        gt_orig_5=gt_orig_5,
        teacher_logits_5=t_logits_c,
        teacher_bev_f16=t_bev,
        occ_targets=occ_tgt,
        hr_v3_mix=0.6,
        rank_weight=0.0,
        safety_only=True,
    )
    assert not torch.allclose(loss_a, loss_c)

    # Backward gradient flow to all scorer parameters (including bev_sa, horizon_bev_proj, scene_proj)
    loss_a.backward()
    for name, p in scorer.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {name}"


def test_history_indices_and_rel_poses_3f_no_leakage():
    prev = np.array([-1, 0, 1, -1, 3], dtype=np.int32)
    is_val = np.array([False, False, False, True, True], dtype=bool)
    sidx = np.arange(5, dtype=np.int32)
    fut = np.zeros((5, 8, 3), dtype=np.float32)
    fut[0, 0] = [3.0, 0.0, 0.2]
    fut[1, 0] = [4.0, 0.5, -0.1]
    fut[3, 0] = [2.0, -0.3, 0.0]

    hist = build_history_indices(prev, is_val, num_frames=3)
    np.testing.assert_array_equal(hist[0], [0, 0, 0])
    np.testing.assert_array_equal(hist[1], [0, 0, 1])
    np.testing.assert_array_equal(hist[2], [0, 1, 2])
    np.testing.assert_array_equal(hist[3], [3, 3, 3])
    np.testing.assert_array_equal(hist[4], [3, 3, 4])

    rel = build_rel_poses_3f(prev, sidx, is_val, fut, num_frames=3)
    np.testing.assert_allclose(rel[0], np.zeros((3, 3)), atol=1e-6)
    np.testing.assert_allclose(rel[1, 0], fut[0, 0], atol=1e-6)
    np.testing.assert_allclose(rel[1, 1], fut[0, 0], atol=1e-6)
    np.testing.assert_allclose(rel[2, 1], fut[1, 0], atol=1e-6)
    np.testing.assert_allclose(rel[2, 0], compose_se2(fut[0, 0], fut[1, 0]), atol=1e-5)

    # Crossing train/val boundary must raise
    bad_prev = np.array([-1, 0, 1, 2, 3], dtype=np.int32)
    with pytest.raises(ValueError):
        build_history_indices(bad_prev, is_val, num_frames=3)
    with pytest.raises(ValueError):
        build_rel_poses_3f(bad_prev, sidx, is_val, fut, num_frames=3)


def test_sensor_agent_distilled_scorer_integration(tmp_path: Path):
    torch.manual_seed(3)
    img_size = (112, 112)
    mcfg = DinoDriftHRConfig(
        image_size=img_size,
        use_lora=True,
        lora_rank=8,
        condition_on_belief=False,
        use_aux_bev_head=False,
    )
    base_model = DinoDriftHRModel(mcfg, use_hr_teacher=False).eval()
    s1_ckpt = tmp_path / "stage1.ckpt"
    torch.save({"state_dict": base_model.state_dict()}, s1_ckpt)

    sc_cfg = DistilledScorerConfig(patch_pool_size=(4, 4), bev_dim=32, hidden_dim=48, num_frames=3)
    scorer = TemporalBEVScorer(sc_cfg).eval()
    sc_ckpt = tmp_path / "scorer.pt"
    torch.save({"scorer_config": sc_cfg.to_dict(), "state_dict": scorer.state_dict()}, sc_ckpt)

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "weights": str(s1_ckpt),
                "distilled_scorer_ckpt": str(sc_ckpt),
                "image_size": list(img_size),
                "lora_rank": 8,
                "device": "cpu",
                "amp": False,
                "use_ema": False,
                "route_align": 0.0,
                "smooth_control": False,
            }
        ),
        encoding="utf-8",
    )
    sensor_mod.load_policy.cache_clear()
    loaded_model, _ = sensor_mod.load_policy(str(manifest))
    assert loaded_model.hr_teacher is None
    assert loaded_model.distilled_scorer is not None

    # Mock minimal agent state and run 4 replans verifying 3-frame FIFO + step-0 Stage-1 parity
    agent = sensor_mod.DinoDriftHRSensorAgent.__new__(sensor_mod.DinoDriftHRSensorAgent)
    agent.model = loaded_model
    agent.spec = json.loads(manifest.read_text())
    agent.distilled_scorer = loaded_model.distilled_scorer
    agent._scorer_bev_hist = sensor_mod.deque(maxlen=3)
    agent.scorer_top1_rewrites = 0
    agent.disco = None
    agent.device = torch.device("cpu")
    agent.use_amp = False
    agent.amp_dtype = torch.float32
    agent.route_align = 0.0
    agent.route_align_max_scale = None
    agent.use_robust_route_scale = True
    agent.tick = 0
    agent.replan_count = 0
    agent.step_latencies_ms = []
    agent.belief_state = None
    agent.action_buf_10hz = []
    agent.plan = None
    agent.plan_t0 = 0.0

    img_t = torch.randn(1, 4, 3, 112, 112)
    ego_t = torch.zeros(1, 13)
    agent._images_tensor = lambda _data: img_t
    agent._build_ego_13d = lambda _pose: ego_t

    poses = [
        np.array([0.0, 0.0, 0.0]),
        np.array([3.0, 0.1, 0.05]),
        np.array([6.2, 0.4, 0.12]),
        np.array([9.5, 0.9, 0.20]),
    ]
    for k, p in enumerate(poses):
        agent._replan({}, float(k) * 0.5, p)
        assert len(agent._scorer_bev_hist) == 3

    assert agent.replan_count == 4
    # Because scorer head is zero-initialized, distilled top-1 must match Stage-1 with 0 rewrites!
    assert agent.scorer_top1_rewrites == 0

    with torch.no_grad():
        s1_out = loaded_model.infer_stage1(img_t, ego_t)
    expected_last_world = poses[-1][:2] + np.array(
        [[math.cos(poses[-1][2]), -math.sin(poses[-1][2])], [math.sin(poses[-1][2]), math.cos(poses[-1][2])]]
    ) @ s1_out["best_trajectory"][0, -1, :2].numpy()
    np.testing.assert_allclose(agent.plan[-1, :2], expected_last_world, atol=1e-4)
    sensor_mod.load_policy.cache_clear()


def test_geo_stbev_hd_geometry_parity_loss_hygiene_and_sensor_agent(tmp_path: Path):
    from agent.dino_drift_hr.distilled_scorer.geo_bev import (
        GeoBEVPillarProjector,
        GeoSTBEVConfig,
        GeoSTBEVHDScorer,
        build_vis_lr_perm,
        warp_ext_bev_to_current,
    )
    from agent.dino_drift_hr.distilled_scorer.train_hd import compute_geo_distill_loss

    torch.manual_seed(17)
    # 1. Exact L-R mirror equivariance of GeoBEVPillarProjector + vis_lr_perm
    proj = GeoBEVPillarProjector(bev_hw=(28, 18))
    feat = torch.randn(2, 4, 48, 82, 16)
    feat_flip = feat[:, [0, 1, 3, 2], :, :, :].flip(3)
    b0 = proj.scatter_to_2d(proj(feat.reshape(8, 48, 82, 16)))
    b1 = proj.scatter_to_2d(proj(feat_flip.reshape(8, 48, 82, 16)))
    assert torch.allclose(b0.flip(-1), b1, atol=1e-5)

    perm = build_vis_lr_perm(proj.vis_mask)
    assert torch.equal(perm[perm], torch.arange(len(perm)))
    v0 = proj(feat.reshape(8, 48, 82, 16))
    assert torch.allclose(proj.scatter_to_2d(v0[:, perm, :]), b0.flip(-1), atol=1e-6)

    # 2. Exact SE(2) warping on extended 28x18 metric BEV
    Hg, Wg = 28, 18
    dx_c, dy_c = (42.0 - (-36.0)) / Hg, 48.0 / Wg
    xs = torch.linspace(42.0 - 0.5 * dx_c, -36.0 + 0.5 * dx_c, Hg)
    ys = torch.linspace(24.0 - 0.5 * dy_c, -24.0 + 0.5 * dy_c, Wg)
    xg, yg = torch.meshgrid(xs, ys, indexing="ij")
    bev_prev = torch.stack([xg, yg], dim=0).unsqueeze(0)
    rp = torch.tensor([[3.5, -1.8, 0.25]])
    warped = warp_ext_bev_to_current(bev_prev, rp)
    c, s = math.cos(0.25), math.sin(0.25)
    assert abs(warped[0, 0, 10, 9].item() - (3.5 + c * xg[10, 9].item() - s * yg[10, 9].item())) < 1e-4
    assert abs(warped[0, 1, 10, 9].item() - (-1.8 + s * xg[10, 9].item() + c * yg[10, 9].item())) < 1e-4

    # 3. FourViewEncoder single-pass geo_bev_projector parity
    ecfg = DinoDriftHRConfig(image_size=(224, 140), use_lora=True, lora_rank=8)
    enc = FourViewEncoder(ecfg, official_pretrained=False).eval()
    imgs = torch.randn(2, 4, 3, 140, 224)
    with torch.no_grad():
        s_ref, p_ref = enc(imgs, patch_pool_size=(6, 10))
        s_hd, p_hd, geo_vis = enc(imgs, patch_pool_size=(6, 10), geo_bev_projector=proj)
    assert torch.allclose(s_ref, s_hd, atol=1e-6)
    assert torch.allclose(p_ref, p_hd, atol=1e-6)
    assert geo_vis.shape == (2, proj.num_vis, 384)

    # 4. Online 3-frame FIFO equivalence & strict ckpt roundtrip (aux heads stripped)
    cfg = GeoSTBEVConfig(bev_dim=64, horizon_dim=24, use_coarse_patches=True, use_cross_attn_refine=True)
    scorer = GeoSTBEVHDScorer(cfg).eval()
    B, T, M = 2, 3, 20
    geo_hist = torch.randn(B, T, scorer.num_vis, 384)
    p_hist = torch.randn(B, T, 240, 384)
    ego_hist = torch.randn(B, T, 13)
    rel_poses = torch.tensor([[[4.0, 0.2, 0.05], [2.0, 0.1, 0.02], [0.0, 0.0, 0.0]], [[0.0]*3]*3], dtype=torch.float32)
    cands = torch.randn(B, M, 8, 3) * 4.0
    base_logits = torch.randn(B, M, 5)
    with torch.no_grad():
        batched = scorer(geo_hist, ego_hist, rel_poses, cands, base_logits, patches_hist=p_hist, return_aux=False)
        bev_frames = [scorer.encode_frame(geo_hist[:, t], ego_hist[:, t], patches=p_hist[:, t]) for t in range(T)]
        online = scorer.score_from_bev_history(torch.stack(bev_frames, dim=1), rel_poses, cands, base_logits, return_aux=False)
    assert torch.allclose(batched["phys_logits"], online["phys_logits"], atol=1e-5)
    assert torch.allclose(batched["phys_logits"][..., 3:], base_logits[..., 3:], atol=0.0)

    ckpt = tmp_path / "geo_hd.ckpt"
    torch.save({"scorer_config": cfg.to_dict(), "state_dict": scorer.state_dict(), "ema_state_dict": scorer.state_dict()}, ckpt)
    loaded, _ = load_distilled_scorer(str(ckpt), device="cpu", use_ema=True)
    assert isinstance(loaded, GeoSTBEVHDScorer)
    assert loaded.aux_bev_f16 is None and loaded.aux_occ_cur is None and loaded.aux_vel is None and loaded.aux_drivable is None
    with torch.no_grad():
        out_l = loaded(geo_hist, ego_hist, rel_poses, cands, base_logits, patches_hist=p_hist, return_aux=False)
    assert torch.allclose(batched["phys_logits"], out_l["phys_logits"], atol=1e-6)

    independent_ckpt = tmp_path / "independent.ckpt"
    torch.save({"scorer_config": dict(cfg.to_dict(), fusion_mode="independent"),
                "state_dict": scorer.state_dict()}, independent_ckpt)
    independent, _ = load_distilled_scorer(str(independent_ckpt), device="cpu")
    assert independent.independent_scoring
    with torch.no_grad():
        pred = independent(geo_hist, ego_hist, rel_poses, cands, patches_hist=p_hist)
        fifo = torch.stack(bev_frames, dim=1)
        online_ind = independent.score_from_bev_history(fifo, rel_poses, cands, ego=ego_hist[:, -1])
        torch.testing.assert_close(pred["phys_probs"], online_ind["phys_probs"], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(pred["phys_probs"][..., :3], batched["safety_logits"].sigmoid())
        with pytest.raises(ValueError, match="base_logits"):
            independent.score_from_bev_history(fifo, rel_poses, cands, base_logits, ego=ego_hist[:, -1])
        with pytest.raises(ValueError, match="current ego"):
            independent.score_from_bev_history(fifo, rel_poses, cands)
        safety_cfg = GeoSTBEVConfig.from_dict(dict(cfg.to_dict(), fusion_mode="independent_safety"))
        safety = GeoSTBEVHDScorer(safety_cfg).eval()
        safety.load_state_dict(scorer.state_dict())
        scores = safety.score_from_bev_history(fifo, rel_poses, cands)["phys_probs"]
        assert safety.independent_scoring
        torch.testing.assert_close(scores[..., :3], online_ind["phys_probs"][..., :3])
        assert (scores[..., 3:] == 1).all()
        with pytest.raises(ValueError, match="base_logits"):
            safety.score_from_bev_history(fifo, rel_poses, cands, base_logits)

    # 5. Asymmetric distillation loss hygiene:
    #    - GT=0 confirmed collisions MUST be 100% invariant to HR-v3 false negatives
    #    - DAC (ch1) MUST be 100% invariant to HR-v3 DAC_rc
    #    - gt_only mode (hr_v3_mix=0, bev_f16_weight=0) MUST be 100% invariant to all HR-v3 tensors
    scorer_tr = GeoSTBEVHDScorer(cfg).train()
    out_tr = scorer_tr(geo_hist, ego_hist, rel_poses, cands, patches_hist=p_hist, return_aux=True)
    gt5 = torch.ones(B, M, 5)
    gt5[:, :5, 0] = 0.0  # confirmed NC collisions
    gt5[:, :5, 2] = 0.0  # confirmed TTC collisions
    t_a = torch.randn(B, M, 5)
    t_b = t_a.clone()
    t_b[:, :5, 0] = +10.0  # extreme HR-v3 false negative on confirmed GT=0 collision!
    t_b[:, :5, 2] = +10.0
    t_b[:, :, 1] = -10.0   # extreme HR-v3 DAC_rc
    hit_nc = torch.zeros(B, M, 8); hit_nc[:, :5, 2] = 1.0
    hit_ttc = hit_nc.clone()
    step_drv = torch.ones(B, M, 8)
    t_bev = torch.randn(B, 192, 16, 16)
    occ_t = torch.zeros(B, 9, 56, 36); vel_t = torch.zeros(B, 2, 56, 36); vel_m = torch.ones(B, 56, 36)
    drv_t = torch.ones(B, 56, 36); drv_v = torch.ones(56, 36)
    loss_a, _ = compute_geo_distill_loss(out_tr, gt_orig_5=gt5, teacher_logits_5=t_a, hit_nc=hit_nc, hit_ttc=hit_ttc, step_drv=step_drv, teacher_bev_f16=t_bev, occ_tgt=occ_t, vel_tgt=vel_t, vel_mask=vel_m, drv_tgt=drv_t, drv_valid=drv_v, hr_v3_mix=0.5, bev_f16_weight=0.3)
    loss_b, _ = compute_geo_distill_loss(out_tr, gt_orig_5=gt5, teacher_logits_5=t_b, hit_nc=hit_nc, hit_ttc=hit_ttc, step_drv=step_drv, teacher_bev_f16=t_bev, occ_tgt=occ_t, vel_tgt=vel_t, vel_mask=vel_m, drv_tgt=drv_t, drv_valid=drv_v, hr_v3_mix=0.5, bev_f16_weight=0.3)
    assert torch.allclose(loss_a, loss_b, atol=0.0, rtol=0.0)
    loss_g1, _ = compute_geo_distill_loss(out_tr, gt_orig_5=gt5, teacher_logits_5=t_a, hit_nc=hit_nc, hit_ttc=hit_ttc, step_drv=step_drv, teacher_bev_f16=t_bev, occ_tgt=occ_t, vel_tgt=vel_t, vel_mask=vel_m, drv_tgt=drv_t, drv_valid=drv_v, hr_v3_mix=0.0, bev_f16_weight=0.0)
    loss_g2, _ = compute_geo_distill_loss(out_tr, gt_orig_5=gt5, teacher_logits_5=-t_a, hit_nc=hit_nc, hit_ttc=hit_ttc, step_drv=step_drv, teacher_bev_f16=-t_bev, occ_tgt=occ_t, vel_tgt=vel_t, vel_mask=vel_m, drv_tgt=drv_t, drv_valid=drv_v, hr_v3_mix=0.0, bev_f16_weight=0.0)
    assert torch.allclose(loss_g1, loss_g2, atol=0.0, rtol=0.0)

    # 6. End-to-end closed-loop DinoDriftHRSensorAgent hook with GeoSTBEVHDScorer
    mcfg = DinoDriftHRConfig(image_size=(112, 112), use_lora=True, lora_rank=8, condition_on_belief=False, use_aux_bev_head=False)
    base_model = DinoDriftHRModel(mcfg, use_hr_teacher=False).eval()
    s1_ckpt = tmp_path / "s1.ckpt"
    torch.save({"state_dict": base_model.state_dict()}, s1_ckpt)
    manifest = tmp_path / "manifest_hd.json"
    manifest.write_text(json.dumps({"weights": str(s1_ckpt), "distilled_scorer_ckpt": str(ckpt), "image_size": [112, 112], "lora_rank": 8, "device": "cpu", "amp": False, "use_ema": True, "route_align": 0.0, "smooth_control": False}), encoding="utf-8")
    sensor_mod.load_policy.cache_clear()
    lm, _ = sensor_mod.load_policy(str(manifest))
    assert type(lm.distilled_scorer).__name__ == "GeoSTBEVHDScorer"
    assert getattr(lm.distilled_scorer, "geo_projector", None) is not None
    agent = sensor_mod.DinoDriftHRSensorAgent.__new__(sensor_mod.DinoDriftHRSensorAgent)
    agent.model = lm; agent.spec = json.loads(manifest.read_text()); agent.distilled_scorer = lm.distilled_scorer
    agent._scorer_bev_hist = sensor_mod.deque(maxlen=3); agent.scorer_top1_rewrites = 0; agent.disco = None
    agent.device = torch.device("cpu"); agent.use_amp = False; agent.amp_dtype = torch.float32
    agent.route_align = 0.0; agent.route_align_max_scale = None; agent.use_robust_route_scale = True
    agent.tick = 0; agent.replan_count = 0; agent.step_latencies_ms = []; agent.belief_state = None
    agent.action_buf_10hz = []; agent.plan = None; agent.plan_t0 = 0.0
    agent._images_tensor = lambda _d: torch.randn(1, 4, 3, 112, 112)
    agent._build_ego_13d = lambda _p: torch.zeros(1, 13)
    for k, p in enumerate([np.array([0.0, 0.0, 0.0]), np.array([2.5, 0.1, 0.04]), np.array([5.1, 0.3, 0.09])]):
        agent._replan({}, float(k) * 0.5, p)
        assert len(agent._scorer_bev_hist) == 3
    assert agent.replan_count == 3 and np.isfinite(agent.plan).all()
    sensor_mod.load_policy.cache_clear()

    # No Stage-1 scoring weights or module are present, even for diagnostics.
    no_head = {k: v for k, v in base_model.state_dict().items() if not k.startswith("phys_scorer.")}
    torch.save({"state_dict": no_head}, s1_ckpt)
    with pytest.raises(RuntimeError, match="phys_scorer"):
        sensor_mod.load_policy(str(manifest))
    manifest.write_text(json.dumps(dict(agent.spec, distilled_scorer_ckpt=str(independent_ckpt))))
    agent.model, agent.spec = sensor_mod.load_policy(str(manifest))
    agent.distilled_scorer = agent.model.distilled_scorer
    assert agent.model.phys_scorer is None and agent.distilled_scorer.independent_scoring
    agent._scorer_bev_hist.clear()
    agent.plan = None
    for k in range(3):
        agent._replan({}, k * 0.5, np.array([k * 2.5, 0.0, 0.0]))
    assert agent.replan_count == 6 and np.isfinite(agent.plan).all()
    sensor_mod.load_policy.cache_clear()

    # V5 must take the same independent online path with a learned progress head.
    v5 = GeoSTBEVHDScorer(GeoSTBEVConfig(version=5, bev_dim=64, horizon_dim=24)).eval()
    v5_ckpt = tmp_path / "v5.ckpt"
    torch.save({"scorer_config": v5.config.to_dict(), "state_dict": v5.state_dict()}, v5_ckpt)
    manifest.write_text(json.dumps(dict(agent.spec, distilled_scorer_ckpt=str(v5_ckpt))))
    agent.model, agent.spec = sensor_mod.load_policy(str(manifest))
    agent.distilled_scorer = agent.model.distilled_scorer
    assert agent.model.phys_scorer is None and agent.model.hr_teacher is None
    assert agent.distilled_scorer.ep_head is not None
    agent._scorer_bev_hist.clear()
    agent._build_ego_13d = lambda _p: torch.tensor([[0.0] * 11 + [20.0, 0.0]])
    for k in range(3):
        agent._replan({}, k * 0.5, np.array([k * 2.5, 0.0, 0.0]))
    assert agent.replan_count == 9 and np.isfinite(agent.plan).all()
    sensor_mod.load_policy.cache_clear()

    # The V6 decoder must work with an S1 checkpoint that contains no scoring head.
    v6 = GeoSTBEVHDScorer(GeoSTBEVConfig(version=6, bev_dim=64, horizon_dim=24)).eval()
    v6_ckpt = tmp_path / "v6.ckpt"
    torch.save({"scorer_config": v6.config.to_dict(), "state_dict": v6.state_dict()}, v6_ckpt)
    manifest.write_text(json.dumps(dict(agent.spec, distilled_scorer_ckpt=str(v6_ckpt))))
    agent.model, agent.spec = sensor_mod.load_policy(str(manifest))
    agent.distilled_scorer = agent.model.distilled_scorer
    assert agent.model.phys_scorer is None and agent.model.hr_teacher is None
    assert agent.distilled_scorer.value_decoder is not None and agent.distilled_scorer.aux_teacher_occ is None
    agent._scorer_bev_hist.clear()
    for k in range(3):
        agent._replan({}, k * 0.5, np.array([k * 2.5, 0.0, 0.0]))
    assert agent.replan_count == 12 and np.isfinite(agent.plan).all()
    sensor_mod.load_policy.cache_clear()


def test_independent_progress_and_comfort():
    from agent.dino_drift_hr.distilled_scorer.geo_bev import navigation_progress
    from agent.dino_drift_hr.physical_metrics import trajectory_comfort

    proposals = torch.zeros(4, 20, 8, 3)
    proposals[:, :, -1, 0] = 10.0
    proposals[:, :3, -1, 0] = torch.tensor([-5.0, 5.0, 100.0])
    proposals[3, :, -1, 0] = torch.linspace(0.0, 5.0, 20)
    ego = torch.zeros(4, 13)
    ego[[0, 3], 11] = 20.0
    ego[1, 12] = 20.0
    ep = navigation_progress(proposals, ego)
    torch.testing.assert_close(ep[0, :4], torch.tensor([0.0, 0.5, 1.0, 1.0]))
    assert (ep[1:] == 1.0).all()
    xy = torch.zeros(1, 3, 8, 2)
    yaw = torch.zeros(1, 3, 8)
    xy[0, 1, -1, 0] = 15.0
    yaw[0, 2, -1] = 1.0
    torch.testing.assert_close(trajectory_comfort(xy, yaw), torch.tensor([[1., 0., 0.]]))


def test_v5_progress_projection_and_targets():
    from agent.dino_drift_hr.distilled_scorer.geo_bev import ProgressHead
    from agent.dino_drift_hr.distilled_scorer.train_hd import progress_losses

    candidates = torch.zeros(3, 4, 8, 3)
    candidates[:, :, -1, 0] = torch.tensor([-2.0, 0.0, 5.0, 15.0])
    nav = torch.tensor([[20., 0.], [20., 0.], [0., 0.]])
    short_logit = torch.tensor([[0.], [40.], [-40.]])
    distance = torch.full((3, 1), 10., requires_grad=True)
    ep = ProgressHead.project(candidates, nav, short_logit, distance)
    torch.testing.assert_close(ep[0], torch.tensor([0.5, 0.5, 0.75, 1.]))
    assert (ep[1:] == 1).all()  # short motion and missing direction are neutral
    torch.testing.assert_close(ep[:, :2], ProgressHead.project(candidates[:, :2], nav, short_logit, distance))

    out = dict(ep_short_logit=short_logit, ep_distance_m=distance, ep=ep)
    gt = torch.ones_like(ep)
    short_only = torch.tensor([5., 0., 2.])
    metrics = progress_losses(out, gt, short_only)
    assert metrics["loss_distance"] == 0 and torch.isfinite(metrics["loss_ep"])
    # Even with a teacher, do not penalize waiting in neutral scenes.
    mixed = progress_losses(out, gt, short_only, torch.full_like(ep, -50.), 0.9)
    torch.testing.assert_close(metrics["loss_ep"], mixed["loss_ep"])
    dist = torch.tensor([5., 5.1, 0.])
    long = progress_losses(out, gt, dist)
    grad, = torch.autograd.grad(long["loss_distance"], distance)
    assert grad[1] > 0 and grad[0] == 0 and grad[2] == 0
    mixed = progress_losses(out, gt, dist, torch.full_like(ep, -50.), 0.9)
    assert mixed["loss_progress"] > long["loss_progress"]


def test_v5_joint_gradients_teacher_isolation_and_checkpoint(tmp_path):
    from agent.dino_drift_hr.distilled_scorer.geo_bev import GeoSTBEVConfig, GeoSTBEVHDScorer
    from agent.dino_drift_hr.distilled_scorer.train_hd import compute_geo_distill_loss

    torch.manual_seed(42)
    cfg = GeoSTBEVConfig(version=5, bev_dim=64, horizon_dim=24, dropout=0.0)
    model = GeoSTBEVHDScorer(cfg).eval()
    assert model.independent_scoring and model.ep_head is not None
    geo = torch.randn(2, 3, model.num_vis, 384)
    patches = torch.randn(2, 3, 240, 384)
    ego = torch.randn(2, 3, 13)
    ego[:, -1, 11:] = torch.tensor([20., 0.])
    rel = torch.zeros(2, 3, 3)
    rel[:, 0, 0] = 2.
    cand = torch.zeros(2, 20, 8, 3)
    cand[..., 0] = torch.linspace(0.1, 3., 20)[:, None] * torch.arange(1, 9)
    out = model(geo, ego, rel, cand, patches_hist=patches, return_aux=True)
    assert out["phys_probs"].shape == (2, 20, 5)
    assert (out["ep_distance_m"] >= 5).all()
    assert torch.isfinite(out["phys_probs"]).all()
    torch.testing.assert_close(out["phys_probs"][..., 3], out["ep"])
    assert set(out["phys_probs"][..., 4].flatten().tolist()) <= {0., 1.}
    # Check gradient paths only. No optimizer or parameter update.
    for head in range(3):
        grad, = torch.autograd.grad(out["safety_logits"][..., head].sum(),
                                    model.temporal_reduce[0].weight, retain_graph=True)
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0
    gt = torch.ones(2, 20, 5)
    gt[1, :, 3] = torch.linspace(0., 1., 20)
    args = dict(gt_orig_5=gt, hit_nc=torch.zeros(2, 20, 8), hit_ttc=torch.zeros(2, 20, 8),
                step_drv=torch.ones(2, 20, 8), expert_distance_m=torch.tensor([3., 25.]))
    loss, metrics = compute_geo_distill_loss(out, **args, hr_v3_mix=0., bev_f16_weight=0.)
    torch.testing.assert_close(loss.detach(), metrics["loss_phys"] + 0.5 * metrics["loss_step"] +
                               0.3 * metrics["loss_ep"])
    poison = torch.full_like(gt, float("nan"))
    ignore, _ = compute_geo_distill_loss(out, **args, hr_v3_mix=0., bev_f16_weight=0.,
                                         teacher_logits_5=poison, teacher_bev_f16=torch.full_like(out["pred_bev_f16"], float("nan")))
    torch.testing.assert_close(ignore, loss, atol=0, rtol=0)
    teacher = torch.zeros_like(gt)
    ref, _ = compute_geo_distill_loss(out, **args, teacher_logits_5=teacher)
    teacher[..., [1, 3, 4]] = float("nan")
    actual, _ = compute_geo_distill_loss(out, **args, teacher_logits_5=teacher)
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)
    for g in torch.autograd.grad(loss, (model.ep_head.readout[-1].weight, model.step_hazard_head[-1].weight,
                                        model.dac_step_head[-1].weight, model.temporal_reduce[0].weight),
                                 retain_graph=True):
        assert torch.isfinite(g).all() and g.abs().sum() > 0
    ep_grad = torch.autograd.grad(out["ep"].sum(), (model.fut_bev_proj[0].weight, model.temporal_reduce[0].weight))
    assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in ep_grad)

    path = tmp_path / "v5.ckpt"
    # The EMA copy must take precedence and retain the progress head when stripping auxiliaries.
    raw = dict(model.state_dict())
    raw["ep_head.readout.4.bias"] = torch.full((2,), -99.)
    torch.save(dict(scorer_config=cfg.to_dict(), state_dict=raw, ema_state_dict=model.state_dict()), path)
    loaded, _ = load_distilled_scorer(path)
    assert loaded.ep_head is not None and loaded.aux_bev_f16 is None
    with torch.no_grad():
        frames = torch.stack([loaded.encode_frame(geo[:, i], ego[:, i], patches=patches[:, i])
                              for i in range(3)], dim=1)
        online = loaded.score_from_bev_history(frames, rel, cand, ego=ego[:, -1])
        torch.testing.assert_close(online["phys_probs"], out["phys_probs"], atol=1e-5, rtol=1e-5)
        with pytest.raises(ValueError, match="base_logits"):
            loaded.score_from_bev_history(frames, rel, cand, gt, ego=ego[:, -1])
        with pytest.raises(ValueError, match="current ego"):
            loaded.score_from_bev_history(frames, rel, cand)
        with pytest.raises(ValueError, match="cannot fuse"):
            loaded.fuse_with_stage1(out["safety_logits"], gt, fusion_mode="solo")
    del raw["ep_head.readout.4.bias"]
    torch.save(dict(scorer_config=cfg.to_dict(), state_dict=raw), path)
    with pytest.raises(RuntimeError, match="ep_head"):
        load_distilled_scorer(path)


def test_v5_cli_and_sidecar_alignment(tmp_path):
    from agent.dino_drift_hr.distilled_scorer.train_hd import GeoSTBEVDataset, parse_args
    from agent.dino_drift_hr.distilled_scorer.geo_bev import GeoSTBEVConfig

    paths = ["--patch-cache-dir", ".", "--s1-cache-dir", ".", "--oracle-dir", ".",
             "--processed-root", ".", "--out-dir", "."]
    main = parse_args(paths)
    assert (main.version, main.ep_weight, main.ep_teacher_mix) == (5, 0.3, 0.)
    pure = parse_args(paths + ["--distill-mode", "gt_only", "--ep-teacher-mix", "0.6"])
    assert pure.ep_teacher_mix == pure.hr_v3_mix == pure.bev_f16_weight == 0.
    assert parse_args(paths + ["--version", "4"]).ep_weight == 0
    with pytest.raises(SystemExit):
        parse_args(paths + ["--version", "5", "--fusion-mode", "solo"])
    with pytest.raises(ValueError, match="independent"):
        GeoSTBEVConfig(version=5, fusion_mode="bl_sdac")

    # No Stage-1 scores, teacher logits or BEV targets in this GT-only training cache.
    arrays = dict(sample_idx=[2, 0], is_val=[False, False], prev_cache_idx=[-1, 0],
                  geo_bev_28x18=np.zeros((2, 1, 384)), candidates=np.zeros((2, 4, 8, 3)),
                  orig_phys=np.ones((2, 4, 5)), rel_poses_3f=np.zeros((2, 3, 3)), ego=np.zeros((2, 13)),
                  cur=np.zeros((2, 1, 11)), mask=np.zeros((2, 1)), drivable_sidecar=np.zeros((3, 120, 100)))
    for name, arr in arrays.items():
        np.save(tmp_path / (name + ".npy"), arr)
    fut = np.zeros((3, 8, 3))
    fut[0, -1, :2], fut[2, -1, :2] = [3., -4.], [-5., 12.]
    np.savez(tmp_path / "sidecar_route_tp.npz", fut=fut)
    np.savez(tmp_path / "boxes_sidecar.npz", boxes=np.zeros((3, 9, 1, 5)), bmask=np.zeros((3, 9, 1)))
    ds = GeoSTBEVDataset(tmp_path, tmp_path, tmp_path, tmp_path, version=5, use_coarse=False,
                         use_teacher=False, temporal_drop_prob=0.)
    assert ds[0]["expert_distance_m"] == 13 and ds[1]["expert_distance_m"] == 5
    assert not {"s1_probs", "teacher_logits_5", "teacher_bev_f16"}.intersection(ds[0])
