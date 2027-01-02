#!/usr/bin/env python3
"""Route-disjoint trainer and open-loop validator for V4/V5/V6-HD.

Key design:
  - ZERO residual stacking leakage: trains standalone safety scorer without conditioning on or
    adding Stage-1's train-overfitted ``base_logits`` / ``scene.npy``.
  - Asymmetric HR-v3 safety distillation: confirmed GT collisions (GT=0) stay strictly 0.0 (zero
    teacher false-negative corruption); GT safe candidates blend with HR-v3 soft probs (retaining
    near-miss dark knowledge). DAC stays 100% pure GT_orig_DAC (zero DAC_rc leakage).
  - Dense training-only world-model supervision on extended 56x36 grid (x in [-36, +42]m):
    9-step OBB occupancy, t=0 agent velocity (vx, vy), drivable area, metric-aligned HR-v3 bev_f16,
    and per-step 8-knot collision & drivable targets.
  - Exact L-R mirror augmentation (p=0.5) on geo_bev_28x18, patches_6x10, ego, rel_poses,
    candidates, boxes, agent_cur, and drivable_sidecar.
  - V5 learns scene progress jointly from the first epoch, with optional long-motion EP distillation.
  - V6 uses conditional supervision plus cumulative scene, future and consequence distillation.
  - Supports matched same-architecture ablation via ``--distill-mode gt_only``.
"""
from __future__ import annotations

import argparse
import hashlib
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[3]
AGENT_ROOT = REPO_ROOT / "agent"
for _p in (str(REPO_ROOT), str(AGENT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent.dino_drift_hr.distilled_scorer.geo_bev import (  # noqa: E402
    EXT_BEV_HW,
    EXT_X_RANGE,
    EXT_Y_MAX,
    GeoSTBEVConfig,
    GeoSTBEVHDScorer,
    build_vis_lr_perm,
    xy_to_ext_bev_grid,
)
from agent.dino_drift_hr.distilled_scorer.v6 import (  # noqa: E402
    V6_GROUPS, conditional_bce, moving_center_counts, occupancy_loss, rasterize_obb, summarize_future_metrics, teacher_losses,
)
from agent.dino_drift_hr.distilled_scorer.model import probs_to_safe_logits  # noqa: E402
from agent.dino_drift_hr.distilled_scorer.train import (  # noqa: E402
    ModelEMA,
    build_history_indices,
    mann_whitney_auroc,
    _classify_val_collisions,
)
from agent.dino_drift_hr.physical_metrics import (  # noqa: E402
    DRIVE_F0,
    DRIVE_L0,
    DRIVE_NF,
    DRIVE_NL,
    DRIVE_RES,
    EGO_HL,
    EGO_HW,
    EGO_R2C,
    EP_SHORT_METERS,
    _on_drivable,
    _rect_overlap,
    composite_physical_score,
)


@torch.no_grad()
def build_ext_bev_targets(
    boxes: torch.Tensor,
    bmask: torch.Tensor,
    agent_cur: torch.Tensor,
    agent_mask: torch.Tensor,
    drivable: torch.Tensor,
    bev_hw: Tuple[int, int] = EXT_BEV_HW,
    x_range: Tuple[float, float] = EXT_X_RANGE,
    y_max: float = EXT_Y_MAX,
    *, exact_obb: bool = False,
):
    """Build extended 56x36 9-step OBB occupancy, t=0 velocity (vx,vy)+mask, and drivable mask."""
    B, S, _K, _ = boxes.shape
    Ho, Wo = 2 * int(bev_hw[0]), 2 * int(bev_hw[1])
    dev = boxes.device
    bf = boxes.float()
    bm = bmask.bool() & torch.isfinite(bf).all(-1)

    if exact_obb:
        occ = rasterize_obb(bf, bm, (Ho, Wo), x_range, y_max)
    else:
        cx, cy, yaw, hl, hw = bf[..., 0], bf[..., 1], bf[..., 2], bf[..., 3], bf[..., 4]
        c, s = torch.cos(yaw), torch.sin(yaw)
        ox = torch.stack([torch.zeros_like(cx), 0.7 * hl * c, -0.7 * hl * c, -0.7 * hw * s, 0.7 * hw * s], dim=-1)
        oy = torch.stack([torch.zeros_like(cy), 0.7 * hl * s, -0.7 * hl * s, 0.7 * hw * c, -0.7 * hw * c], dim=-1)
        pts = torch.stack([cx.unsqueeze(-1) + ox, cy.unsqueeze(-1) + oy], dim=-1)
        uv = xy_to_ext_bev_grid(pts, x_range=x_range, y_max=y_max)
        in_b = (uv.abs() <= 1.0).all(dim=-1) & bm.unsqueeze(-1)
        gx = ((uv[..., 0] + 1.0) * 0.5 * Wo).floor().long().clamp(0, Wo - 1)
        gy = ((uv[..., 1] + 1.0) * 0.5 * Ho).floor().long().clamp(0, Ho - 1)
        flat_idx = (gy * Wo + gx).reshape(B, S, -1)
        grid = bf.new_zeros((B, S, Ho * Wo))
        grid.scatter_add_(2, flat_idx, in_b.reshape(B, S, -1).float())
        occ = F.max_pool2d(grid.view(B * S, 1, Ho, Wo).clamp_max(1.0), kernel_size=3, stride=1, padding=1)
        occ = occ.view(B, S, Ho, Wo)

    ac = agent_cur.float()
    am = agent_mask.float() > 0.5
    uv_a = xy_to_ext_bev_grid(ac[..., :2], x_range=x_range, y_max=y_max)
    in_a = (uv_a.abs() <= 1.0).all(dim=-1) & am
    gxa = ((uv_a[..., 0] + 1.0) * 0.5 * Wo).floor().long().clamp(0, Wo - 1)
    gya = ((uv_a[..., 1] + 1.0) * 0.5 * Ho).floor().long().clamp(0, Ho - 1)
    idx_a = gya * Wo + gxa
    v_cnt = bf.new_zeros((B, Ho * Wo))
    vx_sum = bf.new_zeros((B, Ho * Wo))
    vy_sum = bf.new_zeros((B, Ho * Wo))
    w_a = in_a.float()
    v_cnt.scatter_add_(1, idx_a, w_a)
    vx_sum.scatter_add_(1, idx_a, (ac[..., 4] / 10.0).clamp(-3.0, 3.0) * w_a)
    vy_sum.scatter_add_(1, idx_a, (ac[..., 5] / 10.0).clamp(-3.0, 3.0) * w_a)
    vel_mask = (v_cnt > 0).float().view(B, Ho, Wo)
    vel_tgt = torch.stack([vx_sum / v_cnt.clamp_min(1.0), vy_sum / v_cnt.clamp_min(1.0)], dim=1).view(B, 2, Ho, Wo)

    x_min, x_max = float(x_range[0]), float(x_range[1])
    ym = float(y_max)
    dx_o, dy_o = (x_max - x_min) / Ho, (2.0 * ym) / Wo
    xs = torch.linspace(x_max - 0.5 * dx_o, x_min + 0.5 * dx_o, Ho, device=dev)
    ys = torch.linspace(ym - 0.5 * dy_o, -ym + 0.5 * dy_o, Wo, device=dev)
    x_m, y_m = torch.meshgrid(xs, ys, indexing="ij")
    fi = ((x_m - DRIVE_F0) / DRIVE_RES).long()
    li = ((y_m - DRIVE_L0) / DRIVE_RES).long()
    drv_valid = (fi >= 0) & (fi < DRIVE_NF) & (li >= 0) & (li < DRIVE_NL)
    drv = drivable.float()
    if drv.numel() and drv.max() > 1.5:
        drv = (drv > 127.5).float()
    drv_bev = drv[:, fi.clamp(0, DRIVE_NF - 1), li.clamp(0, DRIVE_NL - 1)]
    return occ, vel_tgt, vel_mask, drv_bev, drv_valid.float()


@torch.no_grad()
def compute_step_targets(candidates: torch.Tensor, boxes: torch.Tensor, bmask: torch.Tensor, drivable: torch.Tensor):
    pf = candidates.float()
    bf = boxes.float()
    bm = bmask.bool() & torch.isfinite(bf).all(-1)
    ey = pf[..., 2]
    ec = pf[..., :2] + EGO_R2C * torch.stack([torch.cos(ey), torch.sin(ey)], dim=-1)
    a_c, a_y, a_e, a_m = bf[:, 1:, :, :2], bf[:, 1:, :, 2], bf[:, 1:, :, 3:5], bm[:, 1:]

    def _hit(ec_, ey_):
        c1, y1 = ec_.unsqueeze(3), ey_.unsqueeze(3)
        c2, y2, hb = a_c.unsqueeze(1), a_y.unsqueeze(1), a_e.unsqueeze(1)
        ov = _rect_overlap(c1, y1, (torch.full_like(y1, EGO_HL), torch.full_like(y1, EGO_HW)), c2, y2, (hb[..., 0], hb[..., 1]))
        ov = ov & a_m.unsqueeze(1)
        rel = c2 - c1
        fwd = rel[..., 0] * torch.cos(y1) + rel[..., 1] * torch.sin(y1)
        return (ov & (fwd > -0.5)).any(-1).float()

    h_nc = _hit(ec, ey)
    ec2 = torch.cat([ec[:, :, 1:], ec[:, :, -1:]], dim=2)
    ey2 = torch.cat([ey[:, :, 1:], ey[:, :, -1:]], dim=2)
    h_ttc = _hit(ec2, ey2)
    s_drv = _on_drivable(drivable, ec)
    return h_nc, h_ttc, s_drv


def progress_losses(
    out: Dict[str, torch.Tensor],
    gt_ep: torch.Tensor,
    expert_distance_m: torch.Tensor,
    teacher_ep_logit: Optional[torch.Tensor] = None,
    teacher_mix: float = 0.0,
) -> Dict[str, torch.Tensor]:
    """Supervise candidate EP, the short-motion event and distance conditional on long motion."""
    distance = expert_distance_m.float().reshape(-1, 1)
    short = distance <= EP_SHORT_METERS
    target = gt_ep.float()
    if teacher_mix:
        if teacher_ep_logit is None or not 0.0 <= teacher_mix <= 1.0:
            raise ValueError("EP distillation requires teacher logits and a mix in [0, 1]")
        # Preserve neutral GT progress during short maneuvers, including stationary scenes.
        soft = teacher_ep_logit.detach().float().sigmoid()
        target = torch.where(short, target, torch.lerp(target, soft, teacher_mix))
    progress = F.smooth_l1_loss(out["ep"].float(), target, beta=0.1)
    short_bce = F.binary_cross_entropy_with_logits(out["ep_short_logit"].float(), short.float())
    # Express distance in 20 m units so its loss does not dwarf the probability losses.
    errors = F.smooth_l1_loss(out["ep_distance_m"].float() / 20.0, distance / 20.0,
                              beta=0.1, reduction="none")
    distance_loss = errors.masked_fill(short, 0.0).sum() / (~short).sum().clamp_min(1)
    return dict(loss_ep=progress + short_bce + distance_loss, loss_progress=progress,
                loss_short=short_bce, loss_distance=distance_loss)


def _scene_losses(out, teacher_bev_f16, flipped_mask, occ_tgt, vel_tgt, vel_mask, drv_tgt, drv_valid,
                  bev_f16_weight, occ_weight, vel_weight, drv_weight):
    s_log = out["safety_logits"]
    loss_f16 = s_log.new_zeros(())
    f16_cos = s_log.new_zeros(())
    if float(bev_f16_weight) > 0.0 and teacher_bev_f16 is not None and "pred_bev_f16" in out:
        keep = (~flipped_mask) if flipped_mask is not None else torch.ones(s_log.shape[0], dtype=torch.bool, device=s_log.device)
        if keep.any():
            f16_cos = F.cosine_similarity(out["pred_bev_f16"][keep].float(), teacher_bev_f16[keep].detach().float(), dim=1).mean()
            loss_f16 = 1.0 - f16_cos

    loss_occ = s_log.new_zeros(())
    if float(occ_weight) > 0.0 and occ_tgt is not None and "pred_occ" in out:
        loss_occ = occupancy_loss(out["pred_occ"], occ_tgt)

    loss_vel = s_log.new_zeros(())
    if float(vel_weight) > 0.0 and vel_tgt is not None and vel_mask is not None and "pred_vel" in out:
        loss_vel = (F.smooth_l1_loss(out["pred_vel"].float(), vel_tgt, beta=0.2, reduction="none").mean(1) * vel_mask).sum() / vel_mask.sum().clamp_min(1.0)

    loss_drv = s_log.new_zeros(())
    if float(drv_weight) > 0.0 and drv_tgt is not None and drv_valid is not None and "pred_drivable" in out:
        drv_bce = F.binary_cross_entropy_with_logits(out["pred_drivable"].float(), drv_tgt, reduction="none")
        loss_drv = (drv_bce * drv_valid.unsqueeze(0)).sum() / (s_log.shape[0] * drv_valid.sum().clamp_min(1.0))

    return loss_f16, f16_cos, loss_occ, loss_vel, loss_drv


def compute_v6_loss(out, batch, group, scene_targets, flipped_mask=None):
    """V6-A through D share the GT objective and all auxiliary parameter shapes."""
    use_scene = "scene" in V6_GROUPS[group]
    teacher_bev = batch["teacher_bev_f16"] if use_scene else None
    f16, cos, occ, vel, drv = _scene_losses(
        out, teacher_bev, flipped_mask, *scene_targets, 0.3 if use_scene else 0., 0.3, 0.15, 0.15)
    terms = conditional_bce(out["conditional_logits"], batch["gt_orig_5"])
    future, consequence = teacher_losses(out, batch, group)
    total = terms.sum() + .3 * (occ + f16 + future + consequence) + .15 * (vel + drv)
    stats = dict(loss_total=total, loss_phys=terms.sum(), loss_occ=occ, loss_vel=vel, loss_drv=drv,
                 f16_cos=cos, loss_scene=f16, loss_future=future, loss_consequence=consequence)
    stats.update(zip(("loss_nc", "loss_dac", "loss_ttc", "loss_ep"), terms.unbind()))
    return total, {name: tensor.detach() for name, tensor in stats.items()}


def compute_geo_distill_loss(
    out: Dict[str, torch.Tensor],
    *,
    gt_orig_5: torch.Tensor,
    teacher_logits_5: Optional[torch.Tensor] = None,
    hit_nc: torch.Tensor,
    hit_ttc: torch.Tensor,
    step_drv: torch.Tensor,
    teacher_bev_f16: Optional[torch.Tensor] = None,
    occ_tgt: Optional[torch.Tensor] = None,
    vel_tgt: Optional[torch.Tensor] = None,
    vel_mask: Optional[torch.Tensor] = None,
    drv_tgt: Optional[torch.Tensor] = None,
    drv_valid: Optional[torch.Tensor] = None,
    flipped_mask: Optional[torch.Tensor] = None,
    hr_v3_mix: float = 0.5,
    bev_f16_weight: float = 0.3,
    step_weight: float = 0.5,
    step_pos_weight: float = 3.0,
    occ_weight: float = 0.3,
    vel_weight: float = 0.15,
    drv_weight: float = 0.15,
    expert_distance_m: Optional[torch.Tensor] = None,
    ep_weight: float = 0.3,
    ep_teacher_mix: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Asymmetric HR-v3 safety distillation + per-step hazard + dense extended BEV supervision."""
    s_log = out["safety_logits"].float()  # [B, M, 3] = (NC, DAC, TTC)
    gt3 = gt_orig_5[..., :3].float().clamp(0.0, 1.0)

    # Confirmed GT collisions (GT=0) stay strictly 0.0; GT safe trajectories blend with HR-v3.
    # Channel 1 (DAC) stays 100% pure GT_orig_DAC (never mixes HR-v3's DAC_rc!).
    mix = float(hr_v3_mix)
    targets = gt3.clone()
    if mix:
        if teacher_logits_5 is None or not 0.0 <= mix <= 1.0:
            raise ValueError("Safety distillation requires teacher logits and a mix in [0, 1]")
        safety = gt3[..., [0, 2]]
        teacher = teacher_logits_5[..., [0, 2]].detach().float().sigmoid()
        targets[..., [0, 2]] = torch.where(safety < 0.5, safety, (1.0 - mix) * safety + mix * teacher)
    loss_phys = F.binary_cross_entropy_with_logits(s_log, targets)

    with torch.no_grad():
        gt_safety_bce = F.binary_cross_entropy_with_logits(s_log, gt3)

    pos_w = s_log.new_tensor(float(step_pos_weight))
    loss_step = (
        F.binary_cross_entropy_with_logits(out["z_nc_step"].float(), hit_nc.float(), pos_weight=pos_w)
        + F.binary_cross_entropy_with_logits(out["z_ttc_step"].float(), hit_ttc.float(), pos_weight=pos_w)
        + 0.4 * F.binary_cross_entropy_with_logits(out["z_dac_step"].float(), step_drv.float())
    ) * 0.5

    loss_f16, f16_cos, loss_occ, loss_vel, loss_drv = _scene_losses(
        out, teacher_bev_f16, flipped_mask, occ_tgt, vel_tgt, vel_mask, drv_tgt, drv_valid,
        bev_f16_weight, occ_weight, vel_weight, drv_weight,
    )
    total = (
        loss_phys
        + float(step_weight) * loss_step
        + float(bev_f16_weight) * loss_f16
        + float(occ_weight) * loss_occ
        + float(vel_weight) * loss_vel
        + float(drv_weight) * loss_drv
    )
    ep_metrics = {}
    if "ep" in out:
        if expert_distance_m is None:
            raise ValueError("V5-HD requires expert_distance_m as a training target")
        ep_metrics = progress_losses(
            out, gt_orig_5[..., 3], expert_distance_m,
            teacher_logits_5[..., 3] if ep_teacher_mix and teacher_logits_5 is not None else None,
            ep_teacher_mix,
        )
        total = total + ep_weight * ep_metrics["loss_ep"]
    return total, {
        **{k: v.detach() for k, v in ep_metrics.items()},
        "loss_total": total.detach(),
        "loss_phys": loss_phys.detach(),
        "gt_safety_bce": gt_safety_bce.detach(),
        "loss_step": loss_step.detach(),
        "f16_cos": f16_cos.detach(),
        "loss_occ": loss_occ.detach(),
    }


def apply_lr_flip_batch(batch: Dict[str, torch.Tensor], vis_lr_perm: torch.Tensor, pool_size: Tuple[int, int] = (6, 10)):
    B = batch["geo_bev_hist"].shape[0]
    dev = batch["geo_bev_hist"].device
    flip = torch.rand(B, device=dev) < 0.5
    if not flip.any():
        return batch, flip
    out = dict(batch)

    g = out["geo_bev_hist"].clone()
    g[flip] = g[flip][:, :, vis_lr_perm, :]
    out["geo_bev_hist"] = g

    if "patches_hist" in out:
        ph, pw = pool_size
        p = out["patches_hist"].clone()
        T = p.shape[1]
        pf = p[flip].view(-1, T, 4, ph, pw, p.shape[-1])[:, :, [0, 1, 3, 2]].flip(-2)
        p[flip] = pf.reshape(-1, T, 4 * ph * pw, p.shape[-1])
        out["patches_hist"] = p

    e = out["ego_hist"].clone()
    ef = e[flip].clone()
    ef[..., [1, 2, 4, 6, 12]] = -ef[..., [1, 2, 4, 6, 12]]
    c7, c8 = ef[..., 7].clone(), ef[..., 8].clone()
    ef[..., 7], ef[..., 8] = c8, c7
    e[flip] = ef
    out["ego_hist"] = e

    rp = out["rel_poses"].clone(); rp[flip, :, 1] *= -1; rp[flip, :, 2] *= -1; out["rel_poses"] = rp
    ca = out["candidates"].clone(); ca[flip, :, :, 1] *= -1; ca[flip, :, :, 2] *= -1; out["candidates"] = ca
    bx = out["boxes"].clone(); bx[flip, :, :, 1] *= -1; bx[flip, :, :, 2] *= -1; out["boxes"] = bx
    ac = out["agent_cur"].clone(); ac[flip, :, 1] *= -1; ac[flip, :, 3] *= -1; ac[flip, :, 5] *= -1; out["agent_cur"] = ac
    if "teacher_future" in out:
        tf = out["teacher_future"].clone()
        tf[flip, ..., 1:] *= -1  # y and yaw; agent slots and time order are unchanged
        out["teacher_future"] = tf
    dr = out["drivable"].clone(); dr[flip] = dr[flip].flip(-1); out["drivable"] = dr
    return out, flip


class GeoSTBEVDataset(Dataset):
    def __init__(
        self,
        patch_cache_dir: Path,
        s1_cache_dir: Path,
        oracle_dir: Path,
        processed_root: Path,
        *,
        val: bool = False,
        bev_hw: Tuple[int, int] = EXT_BEV_HW,
        use_coarse: bool = True,
        temporal_drop_prob: float = 0.10,
        version: int = 4,
        use_teacher: bool = True,
        v6_group: Optional[str] = None,
    ):
        signals = ()
        if version == 6:
            group = v6_group or ("D" if use_teacher else "A")
            if group not in V6_GROUPS or (not use_teacher and group != "A"):
                raise ValueError("Invalid V6 teacher group")
            signals = () if val else V6_GROUPS[group]
        elif v6_group is not None:
            raise ValueError("V6 groups require version=6")
        self.val = bool(val)
        self.use_coarse = bool(use_coarse)
        self.temporal_drop_prob = 0.0 if self.val else float(temporal_drop_prob)
        is_val = np.load(s1_cache_dir / "is_val.npy").astype(bool)
        prev_idx = np.load(s1_cache_dir / "prev_cache_idx.npy")
        self.sample_idx = np.load(s1_cache_dir / "sample_idx.npy")
        self.hist_idx = build_history_indices(prev_idx, is_val, num_frames=3)
        self.rows = np.flatnonzero(is_val if self.val else ~is_val)

        self.geo_bev = np.load(patch_cache_dir / f"geo_bev_{bev_hw[0]}x{bev_hw[1]}.npy", mmap_mode="r")
        self.patches = np.load(patch_cache_dir / "patches_6x10.npy", mmap_mode="r") if self.use_coarse else None
        # Stage-1 scores are a validation baseline only. Never feed them to the student.
        self.s1_probs = np.load(s1_cache_dir / "phys_probs.npy", mmap_mode="r") if val else None
        self.candidates = np.load(s1_cache_dir / "candidates.npy", mmap_mode="r")
        self.orig_phys = np.load(patch_cache_dir / "orig_phys.npy", mmap_mode="r")
        self.rel_poses = np.load(patch_cache_dir / "rel_poses_3f.npy", mmap_mode="r")

        scene = "scene" in signals if version == 6 else use_teacher
        consequences = "consequence" in signals if version == 6 else (use_teacher and not val)
        self.teacher_bev = np.load(oracle_dir / "bev.npy", mmap_mode="r") if scene else None
        self.teacher_logits = np.load(oracle_dir / "logits.npy", mmap_mode="r") if consequences else None
        self.teacher_future = np.load(oracle_dir / "future.npy", mmap_mode="r") if "future" in signals else None
        self.teacher_risk = np.load(oracle_dir / "risk.npy", mmap_mode="r") if "consequence" in signals else None
        self.expert_distance_m = None
        if version == 5:
            # The sidecar uses raw sample indices. Keep only the invariant endpoint norm
            # as a target. Reflection augmentation does not change this scalar.
            with np.load(processed_root / "sidecar_route_tp.npz") as sidecar:
                endpoint = sidecar["fut"][self.sample_idx, -1, :2].astype(np.float32)
            self.expert_distance_m = np.linalg.norm(endpoint, axis=-1)
            if not np.isfinite(self.expert_distance_m).all():
                raise ValueError("Non-finite expert displacement in the EP supervision")
        self.ego = np.load(oracle_dir / "ego.npy", mmap_mode="r")
        self.agent_cur = np.load(oracle_dir / "cur.npy", mmap_mode="r")
        self.agent_mask = np.load(oracle_dir / "mask.npy", mmap_mode="r")

        bz = np.load(processed_root / "boxes_sidecar.npz", allow_pickle=False)
        self.boxes = bz["boxes"]
        self.bmask = bz["bmask"]
        self.drivable = np.load(processed_root / "drivable_sidecar.npy", mmap_mode="r")

        if version == 6:
            self._check_v6_cache(s1_cache_dir, patch_cache_dir, oracle_dir, signals)

    def _check_v6_cache(self, s1_cache_dir, patch_cache_dir, oracle_dir, signals):
        n, modes = self.candidates.shape[:2]
        slots = self.agent_cur.shape[1]
        for name, array, shape in (
            ("sample_idx", self.sample_idx, (n,)), ("candidates", self.candidates, (n, modes, 8, 3)),
            ("ego", self.ego, (n, 13)), ("cur", self.agent_cur, (n, slots, 11)),
            ("mask", self.agent_mask, (n, slots)), ("orig_phys", self.orig_phys, (n, modes, 5)),
            ("rel_poses", self.rel_poses, (n, 3, 3)), ("teacher BEV", self.teacher_bev, (n, 192, 16, 16)),
            ("future", self.teacher_future, (n, slots, 8, 3)), ("risk", self.teacher_risk, (n, modes, 4)),
            ("logits", self.teacher_logits, (n, modes, 6)),
        ):
            if array is not None and array.shape != shape:
                raise ValueError(f"V6 {name}: expected {shape}, got {array.shape}")
        if len(self.geo_bev) != n or (self.patches is not None and len(self.patches) != n):
            raise ValueError("Mismatched V6 visual cache lengths")
        if self.sample_idx.min() < 0 or self.sample_idx.max() >= min(len(self.boxes), len(self.drivable)):
            raise ValueError("V6 sample indices outside raw labels")
        meta = json.loads((patch_cache_dir / "meta.json").read_text())
        sample_hash = hashlib.sha256((s1_cache_dir / "sample_idx.npy").read_bytes()).hexdigest()
        planner_hash = json.loads((s1_cache_dir / "meta.json").read_text())["ckpt_sha256"]
        if meta["s1_sample_idx_sha256"] != sample_hash or meta["stage1_sha256"] != planner_hash:
            raise ValueError("Mismatched V6 sample order or frozen planner")
        if signals:
            teacher = json.loads((oracle_dir / "complete.json").read_text())
            paths = np.load(oracle_dir / "paths.npy", mmap_mode="r")
            if teacher["stage1"] != planner_hash or not np.array_equal(paths, self.candidates):
                raise ValueError("HR-v3 teacher paths do not match frozen candidate order")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        r = int(self.rows[idx])
        si = int(self.sample_idx[r])
        h_idx = self.hist_idx[r].copy()
        rel = np.array(self.rel_poses[r], dtype=np.float32, copy=True)
        if self.temporal_drop_prob > 0.0 and np.random.rand() < self.temporal_drop_prob:
            h_idx[:] = r
            rel[:] = 0.0
        item = {
            "geo_bev_hist": torch.from_numpy(np.stack([np.array(self.geo_bev[i], copy=True) for i in h_idx], 0)),
            "ego_hist": torch.from_numpy(np.stack([np.array(self.ego[i], dtype=np.float32, copy=True) for i in h_idx], 0)),
            "rel_poses": torch.from_numpy(rel),
            "candidates": torch.from_numpy(np.array(self.candidates[r], dtype=np.float32, copy=True)),
            "gt_orig_5": torch.from_numpy(np.array(self.orig_phys[r], dtype=np.float32, copy=True)),
            "agent_cur": torch.from_numpy(np.array(self.agent_cur[r], dtype=np.float32, copy=True)),
            "agent_mask": torch.from_numpy(np.array(self.agent_mask[r], dtype=np.float32, copy=True)),
            "boxes": torch.from_numpy(np.array(self.boxes[si], copy=True)),
            "bmask": torch.from_numpy(np.array(self.bmask[si], copy=True)),
            "drivable": torch.from_numpy(np.array(self.drivable[si], copy=True)),
        }
        if self.expert_distance_m is not None:
            item["expert_distance_m"] = torch.tensor(self.expert_distance_m[r], dtype=torch.float32)
        if self.s1_probs is not None:
            item["s1_probs"] = torch.from_numpy(np.array(self.s1_probs[r], dtype=np.float32, copy=True))
        if self.teacher_future is not None:
            item["teacher_future"] = torch.from_numpy(np.array(self.teacher_future[r], copy=True))
        if self.teacher_risk is not None:
            item["teacher_risk"] = torch.from_numpy(np.array(self.teacher_risk[r], copy=True))
        if self.teacher_logits is not None:
            item["teacher_logits_5"] = torch.from_numpy(np.array(self.teacher_logits[r, :, :5], dtype=np.float32, copy=True))
        if self.teacher_bev is not None:
            item["teacher_bev_f16"] = torch.from_numpy(np.array(self.teacher_bev[r], copy=True))
        if self.patches is not None:
            item["patches_hist"] = torch.from_numpy(np.stack([np.array(self.patches[i], copy=True) for i in h_idx], 0))
        return item


def _eval_prob_metrics(probs5: torch.Tensor, s1_probs: torch.Tensor, gt5: torch.Tensor, ha, hs, hm, hn, hf,
                       *, sel=None, s1_sel=None) -> Dict[str, float]:
    neg = ~ha
    p_col = (1.0 - probs5[..., 0]).numpy()
    def sub(pos):
        m = pos | neg
        return mann_whitney_auroc(p_col[m], pos[m])
    has_both = ha.any(1) & (~ha).any(1)
    ws = float(np.mean([mann_whitney_auroc(p_col[i], ha[i]) for i in np.flatnonzero(has_both)]))

    if sel is None:
        sel = composite_physical_score(probs5).argmax(1)
    if s1_sel is None:
        s1_sel = composite_physical_score(s1_probs).argmax(1)
    bidx = torch.arange(len(sel))
    sg = gt5[bidx, sel]
    gt_value = composite_physical_score(gt5)
    selected_value = gt_value[bidx, sel]
    gp = float(selected_value.mean().item())
    resc = int(((gt5[bidx, s1_sel, 0] < 0.5) & (sg[:, 0] > 0.5)).sum())
    newc = int(((gt5[bidx, s1_sel, 0] > 0.5) & (sg[:, 0] < 0.5)).sum())
    out = dict(
        gt_col_auc=round(sub(ha), 5),
        col_auc_static=round(sub(hs), 5),
        col_auc_moving=round(sub(hm), 5),
        col_auc_near=round(sub(hn), 5),
        col_auc_far=round(sub(hf), 5),
        within_scene_col_auc=round(ws, 5),
        selected_nc=round(float(sg[:, 0].mean()), 5),
        selected_dac=round(float(sg[:, 1].mean()), 5),
        selected_ttc=round(float(sg[:, 2].mean()), 5),
        selected_ep=round(float(sg[:, 3].mean()), 5),
        selected_comfort=round(float(sg[:, 4].mean()), 5),
        selected_phys=round(gp, 5),
        regret=round(float((gt_value.amax(1) - selected_value).mean()), 6),
        collisions=int((sg[:, 0] < .5).sum()),
        avoidable=int(((sg[:, 0] < .5) & (gt5[..., 0] >= .5).any(1)).sum()),
        top1_rewrite_rate=round(float((sel != s1_sel).float().mean().item()), 5),
        rescued_col=resc,
        newly_col=newc,
        net_col_saved=resc - newc,
        col_cal_ratio=round(float(p_col.mean() / max(float(ha.mean()), 1e-6)), 4),
    )
    gates = {
        "col_auc": out["gt_col_auc"] >= 0.84,
        "moving_auc": out["col_auc_moving"] >= 0.83,
        "nc": out["selected_nc"] > 0.953,
        "ttc": out["selected_ttc"] > 0.941,
        "ep": out["selected_ep"] >= 0.931,
        "phys": out["selected_phys"] > 0.910,
    }
    out["gates"] = gates
    out["gates_passed"] = all(gates.values())
    out["gates_count"] = sum(int(v) for v in gates.values())
    return out


@torch.no_grad()
def run_validation(model: GeoSTBEVHDScorer, loader: DataLoader, device: torch.device,
                   amp_dtype: torch.dtype, use_amp: bool, *, ep_weight: float = 0.3):
    was_training = model.training
    model.eval()
    buf = defaultdict(list)
    f16_sum, n_tot = 0.0, 0
    is_v6 = model.config.version == 6
    moving_counts = torch.zeros(2, 8, dtype=torch.long)
    occ_i = torch.zeros(9, dtype=torch.float64)
    occ_u = torch.zeros(9, dtype=torch.float64)
    for b in loader:
        B = b["ego_hist"].shape[0]
        db = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        occ_t, _, _, _, _ = build_ext_bev_targets(db["boxes"], db["bmask"], db["agent_cur"], db["agent_mask"], db["drivable"], exact_obb=is_v6)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(
                db["geo_bev_hist"], db["ego_hist"], db["rel_poses"], db["candidates"],
                patches_hist=db.get("patches_hist"), return_aux=True,
            )
        if is_v6:
            buf["conditional_logits"].append(out["conditional_logits"].float().cpu())
            moving_counts += moving_center_counts(out["pred_occ"], db["boxes"], db["bmask"]).cpu()
        if "pred_bev_f16" in out and "teacher_bev_f16" in db:
            f16_sum += float(F.cosine_similarity(out["pred_bev_f16"].float(), db["teacher_bev_f16"].float(), dim=1).mean().item()) * B
        if "pred_occ" in out:
            po = (out["pred_occ"].float() > 0.0).cpu(); to = (occ_t > 0.5).cpu()
            occ_i += (po & to).sum(dim=(0, 2, 3)).double()
            occ_u += (po | to).sum(dim=(0, 2, 3)).double()
        ha, hs, hm, hn, hf = _classify_val_collisions(db["candidates"], db["boxes"], db["bmask"])
        buf["s_log"].append(out["safety_logits"].float().cpu())
        if model.independent_scoring:
            buf["ep_comfort"].append(out["phys_probs"][..., 3:].float().cpu())
        if model.ep_head is not None:
            for key in ("ep_short_logit", "ep_distance_m"):
                buf[key].append(out[key].float().cpu())
            buf["expert_distance_m"].append(db["expert_distance_m"].float().cpu())
        buf["s1_p"].append(db["s1_probs"].float().cpu())
        buf["gt5"].append(db["gt_orig_5"].float().cpu())
        for k, x in zip(("ha", "hs", "hm", "hn", "hf"), (ha, hs, hm, hn, hf)):
            buf[k].append(x.cpu())
        n_tot += B
    model.train(was_training)

    s_log = torch.cat(buf["s_log"])
    s1_p = torch.cat(buf["s1_p"])
    gt5 = torch.cat(buf["gt5"])
    ha, hs, hm, hn, hf = [torch.cat(buf[k]).numpy() for k in ("ha", "hs", "hm", "hn", "hf")]
    # Match cached FP16 probabilities. V5 and V6 never fuse with the baseline.
    if model.independent_scoring:
        extras = torch.cat(buf["ep_comfort"])
        p_primary = torch.cat([s_log.sigmoid(), extras], -1).half().float()
        primary_logits = s_log
    else:
        s1_l = probs_to_safe_logits(s1_p)
        fused = model.fuse_with_stage1(s_log, s1_l)
        primary_logits = fused[..., :3]
        p_primary = fused.sigmoid().half().float()
    if not torch.isfinite(p_primary).all():
        raise ValueError("Non-finite validation predictions")
    m_primary = _eval_prob_metrics(p_primary, s1_p, gt5, ha, hs, hm, hn, hf)
    if is_v6:
        terms = conditional_bce(torch.cat(buf["conditional_logits"]), gt5)
        bce = terms[:3].sum()
        m_primary.update(summarize_future_metrics(occ_i[1:], occ_u[1:], moving_counts))
        m_primary.update(
            gt_joint_loss=round(float(terms.sum()), 6),
            value_mae=round(float((composite_physical_score(p_primary) - composite_physical_score(gt5)).abs().mean()), 6),
        )
    else:
        bce = F.binary_cross_entropy_with_logits(primary_logits, gt5[..., :3])
    m_primary["gt_safety_bce"] = round(bce.item(), 6)
    if is_v6:
        m_primary["conditional_bce"] = dict(zip(
            ("nc", "dac", "ttc", "ep"), [round(v.item(), 6) for v in terms]))
    if not model.independent_scoring:
        for mode in ("solo", "bl50"):
            probs = model.fuse_with_stage1(s_log, s1_l, fusion_mode=mode).sigmoid().half().float()
            m_primary[mode] = _eval_prob_metrics(probs, s1_p, gt5, ha, hs, hm, hn, hf)
        m_primary["gt_safety_bce_solo"] = round(F.binary_cross_entropy_with_logits(s_log, gt5[..., :3]).item(), 5)
    if model.ep_head is not None:
        distance = torch.cat(buf["expert_distance_m"]).reshape(-1, 1)
        pred = dict(ep=extras[..., 0], ep_short_logit=torch.cat(buf["ep_short_logit"]),
                    ep_distance_m=torch.cat(buf["ep_distance_m"]))
        ep_loss = progress_losses(pred, gt5[..., 3], distance)["loss_ep"]
        long_motion = distance > EP_SHORT_METERS
        distance_err = (pred["ep_distance_m"] - distance).abs()
        m_primary.update(
            gt_joint_loss=round((bce + ep_weight * ep_loss).item(), 6),
            ep_mae=round((pred["ep"] - gt5[..., 3]).abs().mean().item(), 6),
            short_accuracy=round(((pred["ep_short_logit"] >= 0) == ~long_motion).float().mean().item(), 5),
            long_distance_mae_m=round(distance_err[long_motion].mean().item(), 4) if long_motion.any() else None,
        )
    m_primary["bev_f16_cos"] = None if is_v6 else round(f16_sum / max(n_tot, 1), 5)
    m_primary["occ_iou"] = [round(float((occ_i[i] / max(float(occ_u[i]), 1.0)).item()), 4) for i in (0, 2, 4, 6, 8)]
    return m_primary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train V6-HD, V5-HD or V4-HD on frozen Stage-1 caches")
    parser.add_argument("--patch-cache-dir", type=str, required=True)
    parser.add_argument("--s1-cache-dir", type=str, required=True)
    parser.add_argument("--oracle-dir", type=str, required=True)
    parser.add_argument("--processed-root", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--distill-mode", type=str, choices=("hrv3", "gt_only"))
    parser.add_argument("--v6-group", type=str.upper, choices=tuple(V6_GROUPS),
                        help="V6 only: A GT, B +scene, C +future, D +consequence (default D)")
    parser.add_argument("--version", type=int, choices=(4, 5, 6), default=5)
    parser.add_argument("--fusion-mode", choices=("bl_sdac", "bl50", "solo", "independent"),
                        help="Default independent for V5/V6, bl_sdac for V4")
    parser.add_argument("--ep-weight", type=float)
    parser.add_argument("--ep-teacher-mix", type=float, default=0.0,
                        help="Optional HR-v3 EP fraction for long-motion scenes only")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=2e-2)
    parser.add_argument("--hr-v3-mix", type=float)
    parser.add_argument("--bev-f16-weight", type=float)
    parser.add_argument("--no-coarse", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.version == 6:
        if args.fusion_mode not in (None, "independent"):
            parser.error("V6 requires independent scoring")
        if any(v is not None for v in (args.ep_weight, args.hr_v3_mix, args.bev_f16_weight)) or args.ep_teacher_mix:
            parser.error("Use --v6-group for V6. V4/V5 target mixing and weights do not apply.")
        args.v6_group = args.v6_group or ("A" if args.distill_mode == "gt_only" else "D")
        mode = "gt_only" if args.v6_group == "A" else "hrv3"
        if args.distill_mode not in (None, mode):
            parser.error("Conflicting --v6-group and --distill-mode")
        args.distill_mode = mode
        args.bev_f16_weight = 0. if mode == "gt_only" else 0.3
        args.hr_v3_mix = 0.
        args.ep_weight = 1.
        return args
    if args.v6_group is not None:
        parser.error("--v6-group requires --version 6")
    args.distill_mode = args.distill_mode or "hrv3"
    args.ep_weight = .3 if args.ep_weight is None else args.ep_weight
    args.hr_v3_mix = .5 if args.hr_v3_mix is None else args.hr_v3_mix
    args.bev_f16_weight = .3 if args.bev_f16_weight is None else args.bev_f16_weight
    if args.version == 5 and args.fusion_mode not in (None, "independent"):
        parser.error("V5-HD cannot use Stage-1 fusion. Use --version 4 for legacy baselines.")
    if not 0.0 <= args.ep_teacher_mix <= 1.0 or not 0.0 <= args.hr_v3_mix <= 1.0:
        parser.error("Teacher mixing fractions must be in [0, 1]")
    if args.version == 5 and not (math.isfinite(args.ep_weight) and args.ep_weight > 0):
        parser.error("V5-HD requires a positive finite --ep-weight")
    if args.version == 4:
        if args.ep_teacher_mix:
            parser.error("Learned EP requires --version 5")
        args.ep_weight = 0.0
    if args.distill_mode == "gt_only":
        args.hr_v3_mix = 0.0
        args.bev_f16_weight = 0.0
        args.ep_teacher_mix = 0.0
    return args


def main():
    args = parse_args()
    is_v6 = args.version == 6

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    use_coarse = not bool(args.no_coarse)
    cfg = GeoSTBEVConfig(
        version=args.version,
        use_coarse_patches=use_coarse,
        use_cross_attn_refine=use_coarse,
        fusion_mode=args.fusion_mode,
    )
    model = GeoSTBEVHDScorer(cfg).to(device)
    ema = ModelEMA(model, decay=0.996)
    vis_lr_perm = build_vis_lr_perm(model.vis_hd).to(device)

    dataset_args = dict(patch_cache_dir=Path(args.patch_cache_dir), s1_cache_dir=Path(args.s1_cache_dir),
                        oracle_dir=Path(args.oracle_dir), processed_root=Path(args.processed_root),
                        version=args.version, v6_group=args.v6_group, use_teacher=args.distill_mode == "hrv3", use_coarse=use_coarse)
    tr_ds = GeoSTBEVDataset(**dataset_args, val=False)
    va_ds = GeoSTBEVDataset(**dataset_args, val=True)
    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True, drop_last=True, persistent_workers=(args.num_workers > 0))
    va_loader = DataLoader(va_ds, batch_size=args.batch_size, shuffle=False, num_workers=max(2, args.num_workers // 2), pin_memory=True, drop_last=False, persistent_workers=(args.num_workers > 0))

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(tr_loader) * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / 300.0 if s < 300 else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - 300) / max(1, total_steps - 300)))),
    )

    run_meta = {
        "arch": "geo_stbev_hd",
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "amp_dtype": str(amp_dtype),
        "distill_mode": args.distill_mode,
        "n_params": sum(p.numel() for p in model.parameters()),
        "scorer_config": cfg.to_dict(),
        "hr_v3_mix": args.hr_v3_mix,
        "ep_weight": args.ep_weight,
        "ep_teacher_mix": args.ep_teacher_mix,
        "bev_f16_weight": args.bev_f16_weight,
        "epochs": args.epochs,
        "seed": args.seed,
    }
    if is_v6:
        run_meta.update(v6_group=args.v6_group, teacher_signals=V6_GROUPS[args.v6_group],
                        batch_size=args.batch_size, lr=args.lr, weight_decay=args.weight_decay)
    (out_dir / "run_config.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    run_name = f"V6-{args.v6_group}" if is_v6 else args.distill_mode
    print(f"[geo-stbev-hd] START mode={run_name} params={run_meta['n_params']:,} dev={run_meta['device']}", flush=True)

    def _save(name: str, epoch: int, step: int, val_m: Dict):
        payload = {
            "epoch": epoch,
            "global_step": step,
            "v6_group": args.v6_group,
            "distill_mode": args.distill_mode,
            "ep_weight": args.ep_weight,
            "ep_teacher_mix": args.ep_teacher_mix,
            "scorer_config": cfg.to_dict(),
            "state_dict": model.state_dict(),
            "ema_state_dict": ema.state_dict(),
            "val_metrics": val_m,
        }
        if is_v6:
            payload["teacher_signals"] = V6_GROUPS[args.v6_group]
        tmp = out_dir / f".{name}.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, out_dir / name)

    mf = (out_dir / "metrics.jsonl").open("w", encoding="utf-8")
    best_rank = None
    best_loss = float("inf")
    global_step = 0

    for ep in range(1, args.epochs + 1):
        model.train(); t0 = time.perf_counter()
        tr_sums = defaultdict(float); n_tr = 0
        for b in tr_loader:
            B = b["ego_hist"].shape[0]
            db = {k: v.to(device, non_blocking=True) for k, v in b.items()}
            db, flip_m = apply_lr_flip_batch(db, vis_lr_perm)
            scene_targets = build_ext_bev_targets(
                db["boxes"], db["bmask"], db["agent_cur"], db["agent_mask"], db["drivable"], exact_obb=is_v6,
            )
            if not is_v6:
                hit_nc, hit_ttc, step_drv = compute_step_targets(db["candidates"], db["boxes"], db["bmask"], db["drivable"])

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(
                    db["geo_bev_hist"], db["ego_hist"], db["rel_poses"], db["candidates"],
                    patches_hist=db.get("patches_hist"), return_aux=True,
                )
                if is_v6:
                    loss, lm = compute_v6_loss(out, db, args.v6_group, scene_targets, flip_m)
                else:
                    occ_t, vel_t, vel_m, drv_t, drv_v = scene_targets
                    loss, lm = compute_geo_distill_loss(
                        out,
                        gt_orig_5=db["gt_orig_5"],
                        teacher_logits_5=db.get("teacher_logits_5"),
                        expert_distance_m=db.get("expert_distance_m"),
                        ep_weight=args.ep_weight,
                        ep_teacher_mix=args.ep_teacher_mix,
                        hit_nc=hit_nc,
                        hit_ttc=hit_ttc,
                        step_drv=step_drv,
                        teacher_bev_f16=db.get("teacher_bev_f16"),
                        occ_tgt=occ_t,
                        vel_tgt=vel_t,
                        vel_mask=vel_m,
                        drv_tgt=drv_t,
                        drv_valid=drv_v,
                        flipped_mask=flip_m,
                        hr_v3_mix=args.hr_v3_mix,
                        bev_f16_weight=args.bev_f16_weight,
                    )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at ep={ep} step={global_step}: {lm}")
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step(); ema.update(model)
            global_step += 1
            for k, v in lm.items():
                tr_sums[k] += float(v.item()) * B
            n_tr += B

        dt = time.perf_counter() - t0
        tr_avg = {k: round(v / max(n_tr, 1), 5) for k, v in tr_sums.items()}
        bk = ema.swap_into(model)
        vm = run_validation(model, va_loader, device, amp_dtype, use_amp, ep_weight=args.ep_weight)
        ema.restore(model, bk)

        row = {"split": "val", "epoch": ep, "step": global_step, "ep_sec": round(dt, 1), "train": tr_avg, **vm}
        mf.write(json.dumps(row) + "\n"); mf.flush()
        print(
            f"[VAL ep={ep:02d} {dt:4.1f}s] colAUC={vm['gt_col_auc']:.4f}(st={vm['col_auc_static']:.4f},mv={vm['col_auc_moving']:.4f},ws={vm['within_scene_col_auc']:.4f}) "
            f"NC={vm['selected_nc']:.4f} DAC={vm['selected_dac']:.4f} TTC={vm['selected_ttc']:.4f} EP={vm['selected_ep']:.4f} "
            f"phys={vm['selected_phys']:.4f} regret={vm['regret']:.5f} net={vm['net_col_saved']:+d} f16={vm['bev_f16_cos']} g={vm['gates_count']}/6",
            flush=True,
        )
        _save("last.ckpt", ep, global_step, vm)
        val_loss = vm.get("gt_joint_loss", vm["gt_safety_bce"])
        if val_loss < best_loss:
            best_loss = val_loss
            _save("best_loss.ckpt", ep, global_step, vm)
        rk = (bool(vm["gates_passed"]), int(vm["gates_count"]), float(vm["selected_phys"]), -float(val_loss))
        if best_rank is None or rk > best_rank:
            best_rank = rk
            _save("best.ckpt", ep, global_step, vm)
    mf.close()
    print(f"[geo-stbev-hd] FINISHED mode={run_name} best_rank={best_rank}", flush=True)


if __name__ == "__main__":
    main()
