#!/usr/bin/env python3
"""Fast route-disjoint trainer & full open-loop validator for TemporalBEVScorer (Phase 1 v2).

Losses (clean pure-BCE distillation objective; zero loss_rank, zero DAC_rc leakage, zero EP/Comfort drift):
  1. Unbiased safety-channel BCE over (NC, DAC, TTC) with EP & Comfort locked to frozen Stage-1:
       - ch 0 (NC) & ch 2 (TTC): (1 - mix) * GT_orig + mix * HRv3_phys_prob
       - ch 1 (DAC): 100% pure GT_orig_DAC (never mixes HR-v3's DAC_rc!)
       - ch 3 (EP) & ch 4 (Comfort): locked identically to Stage-1 (zero residual, zero loss)
  2. Training-only BEV auxiliary alignment (zero inference cost):
       - Light cosine alignment to HR-v3 16x16 bev_f16 (disabled in gt_only ablation)
       - 32x32 binary vehicle & walker occupancy at t=0s, +1.0s, +2.0s, +3.0s, +4.0s directly
         supervising st_bev and the 4 time-aligned future BEV horizon maps (focal BCE + soft Dice).
  3. Matched same-architecture ablation via ``--distill-mode gt_only`` (sets ``hr_v3_mix=0`` and
     ``bev_f16_weight=0`` to isolate pure HR-v3 distillation gain on identical architecture).
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[3]
AGENT_ROOT = REPO_ROOT / "agent"
for _p in (str(REPO_ROOT), str(AGENT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent.dino_drift_hr.distilled_scorer.model import (  # noqa: E402
    DistilledScorerConfig,
    TemporalBEVScorer,
    probs_to_safe_logits,
    xy_to_bev_grid,
)
from agent.dino_drift_hr.physical_metrics import (  # noqa: E402
    EGO_HL,
    EGO_HW,
    EGO_R2C,
    _rect_overlap,
    composite_physical_score,
)


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.996):
        self.decay = float(decay)
        self.shadow = {
            k: v.detach().float().cpu().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float().cpu(), alpha=1.0 - d)

    @torch.no_grad()
    def swap_into(self, model: torch.nn.Module) -> Dict[str, torch.Tensor]:
        backup: Dict[str, torch.Tensor] = {}
        sd = model.state_dict()
        for k, sv in self.shadow.items():
            if k in sd:
                backup[k] = sd[k].detach().cpu().clone()
                sd[k].copy_(sv.to(device=sd[k].device, dtype=sd[k].dtype))
        return backup

    @torch.no_grad()
    def restore(self, model: torch.nn.Module, backup: Dict[str, torch.Tensor]) -> None:
        sd = model.state_dict()
        for k, ov in backup.items():
            if k in sd:
                sd[k].copy_(ov.to(device=sd[k].device, dtype=sd[k].dtype))

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return self.shadow


def mann_whitney_auroc(scores: np.ndarray, positive: np.ndarray) -> float:
    a = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(positive, dtype=bool).reshape(-1)
    neg = np.sort(a[~y])
    if len(neg) == 0 or not y.any():
        return float("nan")
    pv = a[y]
    return float((neg.searchsorted(pv, "left") + neg.searchsorted(pv, "right")).mean() / (2.0 * len(neg)))


def build_history_indices(prev_cache_idx: np.ndarray, is_val: np.ndarray, num_frames: int = 3) -> np.ndarray:
    """Build ``[N, T]`` oldest->newest frame indices with left-replication and zero-leakage check."""
    N = len(prev_cache_idx)
    rows = np.arange(N, dtype=np.int64)
    if not (
        len(is_val) == N
        and np.all((prev_cache_idx >= -1) & (prev_cache_idx < rows))
        and np.all((prev_cache_idx < 0) | (is_val[prev_cache_idx] == is_val))
    ):
        raise ValueError("Invalid temporal index or train/validation split crossing")
    chain = [rows]
    for _ in range(int(num_frames) - 1):
        p = prev_cache_idx[chain[-1]]
        chain.append(np.where(p < 0, chain[-1], p))
    return np.stack(chain[::-1], axis=1)


def build_occ_targets(
    agent_cur: torch.Tensor,
    agent_fut: torch.Tensor,
    agent_mask: torch.Tensor,
    horizons: Tuple[int, ...] = (-1, 1, 3, 5, 7),
) -> torch.Tensor:
    """Build ``[B, H, 2, 32, 32]`` 3x3-dilated binary occupancy for vehicles (ch0) & walkers (ch1).

    ``horizons`` index into ``agent_fut`` (``-1`` uses ``agent_cur[:, :, :2]`` at t=0s;
    ``1`` -> +1.0s; ``3`` -> +2.0s; ``5`` -> +3.0s; ``7`` -> +4.0s).
    """
    B, A = agent_cur.shape[:2]
    dev = agent_cur.device
    pts_list = []
    for h in horizons:
        if h < 0:
            pts_list.append(agent_cur[:, :, :2].float())
        else:
            pts_list.append(agent_fut[:, :, h, :2].float())
    pts = torch.stack(pts_list, dim=1)  # [B, H, A, 2]
    H = pts.shape[1]
    uv = xy_to_bev_grid(pts)  # [B, H, A, 2] in [-1, 1]
    in_bounds = (uv.abs() <= 1.0).all(dim=-1) & (agent_mask[:, None, :].float() > 0.5)
    gx = ((uv[..., 0] + 1.0) * 15.5).round().long().clamp(0, 31)
    gy = ((uv[..., 1] + 1.0) * 15.5).round().long().clamp(0, 31)
    ch = (agent_cur[:, None, :, 9].float() > 0.5).long().expand(B, H, A)
    flat_idx = ch * 1024 + gy * 32 + gx
    grid = pts.new_zeros((B, H, 2048))
    grid.scatter_add_(2, flat_idx, in_bounds.float())
    occ = grid.view(B * H, 2, 32, 32).clamp_max(1.0)
    occ = F.max_pool2d(occ, kernel_size=3, stride=1, padding=1)
    return occ.view(B, H, 2, 32, 32)


def compute_distill_loss(
    out: Dict[str, torch.Tensor],
    *,
    gt_orig_5: torch.Tensor,
    teacher_logits_5: torch.Tensor,
    teacher_bev_f16: Optional[torch.Tensor] = None,
    occ_targets: Optional[torch.Tensor] = None,
    hr_v3_mix: float = 0.6,
    bev_f16_weight: float = 0.2,
    occ_weight: float = 0.25,
    rank_weight: float = 0.0,
    rank_margin: float = 1.0,
    safety_only: bool = True,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """Pure unbiased BCE HR-v3 safety distillation loss (zero DAC_rc leakage, optional EP/Comfort lock)."""
    logits = out["phys_logits"].float()  # [B, M, 5]
    gt5 = gt_orig_5.float().clamp(0.0, 1.0)
    t_probs = torch.sigmoid(teacher_logits_5.float()).clamp(0.0, 1.0)

    # Channel 1 (DAC) stays 100% pure GT_orig_DAC; NC & TTC blend with HR-v3.
    # When safety_only=True, EP (ch3) and Comfort (ch4) are locked to Stage-1 (zero residual/loss).
    mix = float(hr_v3_mix)
    if safety_only:
        mix_vec = logits.new_tensor([mix, 0.0, mix]).view(1, 1, 3)
        target_s = (1.0 - mix_vec) * gt5[..., :3] + mix_vec * t_probs[..., :3]
        bce_ch = F.binary_cross_entropy_with_logits(
            logits[..., :3], target_s, reduction="none"
        ).mean(dim=(0, 1))
        loss_phys = bce_ch.mean()
    else:
        mix_vec = logits.new_tensor([mix, 0.0, mix, mix, mix]).view(1, 1, 5)
        target_5 = (1.0 - mix_vec) * gt5 + mix_vec * t_probs
        bce_ch = F.binary_cross_entropy_with_logits(
            logits, target_5, reduction="none"
        ).mean(dim=(0, 1))
        loss_phys = bce_ch.mean()
    loss_nc_bce, loss_dac_bce, loss_ttc_bce = bce_ch[0], bce_ch[1], bce_ch[2]

    # Pure GT safety BCE (apples-to-apples across hrv3 vs gt_only ablation)
    with torch.no_grad():
        gt_safety_bce = F.binary_cross_entropy_with_logits(logits[..., :3], gt5[..., :3])

    # Optional within-scene pairwise margin ranking on NC logits (disabled by default in Phase 1)
    loss_rank = logits.new_zeros(())
    if float(rank_weight) > 0.0:
        nc_l = logits[..., 0]  # [B, M]
        is_safe = gt5[..., 0] > 0.5
        is_col = ~is_safe
        pair_mask = is_safe.unsqueeze(2) & is_col.unsqueeze(1)  # [B, M_safe, M_col]
        if pair_mask.any():
            diff = nc_l.unsqueeze(2) - nc_l.unsqueeze(1)
            hinge = F.relu(float(rank_margin) - diff)
            loss_rank = (hinge * pair_mask.float()).sum() / pair_mask.float().sum().clamp_min(1.0)

    # Training-only BEV feature cosine alignment
    loss_bev_f16 = logits.new_zeros(())
    bev_f16_cos = logits.new_zeros(())
    if float(bev_f16_weight) > 0.0 and teacher_bev_f16 is not None and "pred_bev_f16" in out:
        p_f16 = out["pred_bev_f16"].float()
        t_f16 = teacher_bev_f16.float()
        bev_f16_cos = F.cosine_similarity(p_f16, t_f16, dim=1).mean()
        loss_bev_f16 = 1.0 - bev_f16_cos

    # Training-only 32x32 multi-horizon occupancy (focal BCE + soft Dice)
    loss_occ = logits.new_zeros(())
    if float(occ_weight) > 0.0 and occ_targets is not None and "pred_occ" in out:
        o_log = out["pred_occ"].float()
        o_tgt = occ_targets.float()
        o_prob = torch.sigmoid(o_log)
        bce = F.binary_cross_entropy_with_logits(o_log, o_tgt, reduction="none")
        focal = ((o_prob - o_tgt).square() * bce).mean()
        inter = (o_prob * o_tgt).sum(dim=(-2, -1))
        denom = o_prob.sum(dim=(-2, -1)) + o_tgt.sum(dim=(-2, -1))
        dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
        loss_occ = focal + 0.5 * dice.mean()

    total = (
        loss_phys
        + float(rank_weight) * loss_rank
        + float(bev_f16_weight) * loss_bev_f16
        + float(occ_weight) * loss_occ
    )
    return total, {
        "loss_total": total.detach(),
        "loss_phys": loss_phys.detach(),
        "loss_nc_bce": loss_nc_bce.detach(),
        "loss_dac_bce": loss_dac_bce.detach(),
        "loss_ttc_bce": loss_ttc_bce.detach(),
        "gt_safety_bce": gt_safety_bce.detach(),
        "loss_rank": loss_rank.detach(),
        "loss_bev_f16": loss_bev_f16.detach(),
        "loss_occ": loss_occ.detach(),
        "bev_f16_cos": bev_f16_cos.detach(),
    }


class DistilledScorerDataset(Dataset):
    """Route-disjoint cached dataset joining pooled DINOv2 patches, Stage-1 cache, and HR-v3 oracle."""

    def __init__(
        self,
        *,
        patch_cache_dir: Path,
        s1_cache_dir: Path,
        oracle_dir: Path,
        processed_root: Path,
        val: bool = False,
        patch_pool_size: Tuple[int, int] = (6, 10),
        num_frames: int = 3,
        temporal_drop_prob: float = 0.10,
        use_scene_tokens: bool = True,
        preload_patches: bool = False,
    ):
        self.val = bool(val)
        self.num_frames = int(num_frames)
        self.temporal_drop_prob = 0.0 if self.val else float(temporal_drop_prob)
        self.use_scene_tokens = bool(use_scene_tokens)

        is_val = np.load(s1_cache_dir / "is_val.npy").astype(bool)
        prev_idx = np.load(s1_cache_dir / "prev_cache_idx.npy")
        self.sample_idx = np.load(s1_cache_dir / "sample_idx.npy")
        self.hist_idx = build_history_indices(prev_idx, is_val, num_frames=self.num_frames)
        self.rows = np.flatnonzero(is_val if self.val else ~is_val)

        p_file = patch_cache_dir / f"patches_{patch_pool_size[0]}x{patch_pool_size[1]}.npy"
        self.patches = np.load(p_file, mmap_mode=None if preload_patches else "r")
        self.scene = (
            np.load(s1_cache_dir / "scene.npy", mmap_mode=None if preload_patches else "r")
            if self.use_scene_tokens
            else None
        )
        self.s1_phys_probs = np.load(s1_cache_dir / "phys_probs.npy", mmap_mode="r")
        # A different AMP / device may have replanned the patch pass. Keep native
        # logits only where they reproduce the original cached probability.
        self.base_logits = None
        bl_file = patch_cache_dir / "base_logits.npy"
        if bl_file.is_file():
            self.base_logits = np.load(bl_file, mmap_mode="r")
        self.candidates = np.load(s1_cache_dir / "candidates.npy", mmap_mode="r")
        self.orig_phys = np.load(patch_cache_dir / "orig_phys.npy", mmap_mode="r")
        self.rel_poses = np.load(patch_cache_dir / f"rel_poses_{self.num_frames}f.npy", mmap_mode="r")

        self.teacher_logits = np.load(oracle_dir / "logits.npy", mmap_mode="r")
        self.teacher_bev = np.load(oracle_dir / "bev.npy", mmap_mode="r")
        self.ego = np.load(oracle_dir / "ego.npy", mmap_mode="r")
        self.agent_cur = np.load(oracle_dir / "cur.npy", mmap_mode="r")
        self.agent_fut = np.load(oracle_dir / "future.npy", mmap_mode="r")
        self.agent_mask = np.load(oracle_dir / "mask.npy", mmap_mode="r")
        self.ade = np.load(oracle_dir / "ade.npy", mmap_mode="r")

        if self.val:
            bz = np.load(processed_root / "boxes_sidecar.npz", allow_pickle=False)
            self.boxes = bz["boxes"]
            self.bmask = bz["bmask"]
        else:
            self.boxes = None
            self.bmask = None

        if len(self.patches) != len(is_val) or len(self.teacher_logits) != len(is_val):
            raise ValueError("Sample count mismatch across patch cache, s1 cache, and oracle")
        if self.scene is not None and len(self.scene) != len(is_val):
            raise ValueError("Sample count mismatch in s1/scene.npy")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        r = int(self.rows[idx])
        h_idx = self.hist_idx[r].copy()
        rel = np.array(self.rel_poses[r], dtype=np.float32, copy=True)

        # Occasional temporal dropout during training so episode-start replicated frames stay in-dist.
        if self.temporal_drop_prob > 0.0 and np.random.rand() < self.temporal_drop_prob:
            h_idx[:] = r
            rel[:] = 0.0

        patches_h = np.stack([np.array(self.patches[i], copy=True) for i in h_idx], axis=0)
        ego_h = np.stack([np.array(self.ego[i], dtype=np.float32, copy=True) for i in h_idx], axis=0)

        s1_probs = torch.from_numpy(np.array(self.s1_phys_probs[r], dtype=np.float32, copy=True))
        base_l = probs_to_safe_logits(s1_probs)
        if self.base_logits is not None:
            raw = torch.from_numpy(np.array(self.base_logits[r], dtype=np.float32, copy=True))
            base_l = torch.where(raw.sigmoid().half().float() == s1_probs, raw, base_l)

        item = {
            "patches_hist": torch.from_numpy(patches_h),
            "ego_hist": torch.from_numpy(ego_h),
            "rel_poses": torch.from_numpy(rel),
            "candidates": torch.from_numpy(np.array(self.candidates[r], dtype=np.float32, copy=True)),
            "base_logits": base_l,
            "s1_phys_probs": s1_probs,
            "gt_orig_5": torch.from_numpy(np.array(self.orig_phys[r], dtype=np.float32, copy=True)),
            "teacher_logits_5": torch.from_numpy(np.array(self.teacher_logits[r, :, :5], dtype=np.float32, copy=True)),
            "teacher_bev_f16": torch.from_numpy(np.array(self.teacher_bev[r], copy=True)),
            "agent_cur": torch.from_numpy(np.array(self.agent_cur[r], dtype=np.float32, copy=True)),
            "agent_fut": torch.from_numpy(np.array(self.agent_fut[r], dtype=np.float32, copy=True)),
            "agent_mask": torch.from_numpy(np.array(self.agent_mask[r], dtype=np.float32, copy=True)),
            "ade": torch.from_numpy(np.array(self.ade[r], dtype=np.float32, copy=True)),
        }
        if self.scene is not None:
            scene_h = np.stack([np.array(self.scene[i], copy=True) for i in h_idx], axis=0)
            item["scene_hist"] = torch.from_numpy(scene_h)
        if self.boxes is not None and self.bmask is not None:
            si = int(self.sample_idx[r])
            item["boxes"] = torch.from_numpy(np.array(self.boxes[si], copy=True))
            item["bmask"] = torch.from_numpy(np.array(self.bmask[si], copy=True))
        return item


@torch.no_grad()
def _classify_val_collisions(
    poses: torch.Tensor, boxes: torch.Tensor, bmask: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pf = poses.float()
    bf = boxes.to(poses.device).float()
    bm = bmask.to(poses.device).bool() & torch.isfinite(bf).all(-1)
    dxy = (bf[:, 1:, :, :2] - bf[:, :-1, :, :2]).norm(dim=-1)
    valid_pair = bm[:, 1:] & bm[:, :-1]
    box_moving = dxy.masked_fill(~valid_pair, 0.0).amax(dim=1) > 0.25

    ego_y = pf[..., 2]
    ego_c = pf[..., :2] + EGO_R2C * torch.stack([torch.cos(ego_y), torch.sin(ego_y)], dim=-1)
    a_c, a_y, a_e, a_m = bf[:, 1:, :, :2], bf[:, 1:, :, 2], bf[:, 1:, :, 3:5], bm[:, 1:]
    c1, y1 = ego_c.unsqueeze(3), ego_y.unsqueeze(3)
    c2, y2, hb = a_c.unsqueeze(1), a_y.unsqueeze(1), a_e.unsqueeze(1)
    ov = _rect_overlap(
        c1, y1, (torch.full_like(y1, EGO_HL), torch.full_like(y1, EGO_HW)),
        c2, y2, (hb[..., 0], hb[..., 1]),
    )
    ov = ov & a_m.unsqueeze(1)
    rel = c2 - c1
    fwd = rel[..., 0] * torch.cos(y1) + rel[..., 1] * torch.sin(y1)
    ov = ov & (fwd > -0.5)
    hit_any = ov.any(-1).any(-1)
    hit_moving = (ov & box_moving[:, None, None, :]).any(-1).any(-1)
    hit_static = hit_any & (~hit_moving)
    hit_near = ov[:, :, :4, :].any(-1).any(-1)
    hit_far = hit_any & (~hit_near)
    return hit_any, hit_static, hit_moving, hit_near, hit_far


@torch.no_grad()
def run_validation(
    model: TemporalBEVScorer,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    loss_kwargs: Dict[str, float],
    occ_steps: Tuple[int, ...] = (-1, 1, 3, 5, 7),
) -> Dict[str, float]:
    model.eval()
    loss_sums: Dict[str, float] = defaultdict(float)
    n_samples = 0
    buf: Dict[str, List[torch.Tensor]] = defaultdict(list)
    occ_inter = torch.zeros(len(occ_steps), dtype=torch.float64)
    occ_union = torch.zeros(len(occ_steps), dtype=torch.float64)

    for batch in val_loader:
        B = batch["ego_hist"].shape[0]
        dev_b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        occ_tgt = build_occ_targets(
            dev_b["agent_cur"], dev_b["agent_fut"], dev_b["agent_mask"], horizons=occ_steps
        )
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(
                dev_b["patches_hist"],
                dev_b["ego_hist"],
                dev_b["rel_poses"],
                dev_b["candidates"],
                dev_b["base_logits"],
                scene_hist=dev_b.get("scene_hist"),
                return_aux=True,
            )
            _, lmets = compute_distill_loss(
                out,
                gt_orig_5=dev_b["gt_orig_5"],
                teacher_logits_5=dev_b["teacher_logits_5"],
                teacher_bev_f16=dev_b["teacher_bev_f16"],
                occ_targets=occ_tgt,
                **loss_kwargs,
            )
        for k, v in lmets.items():
            loss_sums[k] += float(v.item()) * B
        n_samples += B

        if "pred_occ" in out:
            pred_o = (out["pred_occ"].float() > 0.0).cpu()
            tgt_o = (occ_tgt > 0.5).cpu()
            occ_inter += (pred_o & tgt_o).sum(dim=(0, 2, 3, 4)).double()
            occ_union += (pred_o | tgt_o).sum(dim=(0, 2, 3, 4)).double()

        ha, hs, hm, hn, hf = _classify_val_collisions(
            dev_b["candidates"], dev_b["boxes"], dev_b["bmask"]
        )
        # Compare both scorers at the same probability precision as the fp16 cache.
        # This also preserves exact ties after logit -> sigmoid when delta is zero.
        buf["probs"].append(torch.sigmoid(out["phys_logits"].float()).half().float().cpu())
        buf["s1_probs"].append(dev_b["s1_phys_probs"].float().cpu())
        buf["gt5"].append(dev_b["gt_orig_5"].float().cpu())
        buf["ade"].append(dev_b["ade"].float().cpu())
        buf["hit_any"].append(ha.cpu())
        buf["hit_stat"].append(hs.cpu())
        buf["hit_mov"].append(hm.cpu())
        buf["hit_near"].append(hn.cpu())
        buf["hit_far"].append(hf.cpu())

    model.train()
    probs = torch.cat(buf["probs"])
    s1_probs = torch.cat(buf["s1_probs"])
    gt5 = torch.cat(buf["gt5"])
    ade = torch.cat(buf["ade"])
    h_any = torch.cat(buf["hit_any"]).numpy()
    h_stat = torch.cat(buf["hit_stat"]).numpy()
    h_mov = torch.cat(buf["hit_mov"]).numpy()
    h_near = torch.cat(buf["hit_near"]).numpy()
    h_far = torch.cat(buf["hit_far"]).numpy()

    p_col = (1.0 - probs[..., 0]).numpy()
    neg = ~h_any

    def _sub_auc(pos_m):
        m = pos_m | neg
        return mann_whitney_auroc(p_col[m], pos_m[m])

    # Within-scene collision AUROC on scenes with both safe and colliding candidates
    has_both = h_any.any(axis=1) & (~h_any).any(axis=1)
    ws_aucs = [mann_whitney_auroc(p_col[i], h_any[i]) for i in np.flatnonzero(has_both)]

    scores = composite_physical_score(probs)
    s1_scores = composite_physical_score(s1_probs)
    sel = scores.argmax(dim=1)
    s1_sel = s1_scores.argmax(dim=1)
    b_idx = torch.arange(len(sel))

    gt_phys_all = composite_physical_score(gt5)
    sel_gt = gt5[b_idx, sel]
    s1_nc = gt5[b_idx, s1_sel, 0]
    new_nc = sel_gt[:, 0]
    rescued = int(((s1_nc < 0.5) & (new_nc > 0.5)).sum().item())
    newly_col = int(((s1_nc > 0.5) & (new_nc < 0.5)).sum().item())

    p_nc, p_dac = probs[..., 0], probs[..., 1]
    log_nc_std = float(torch.log(p_nc.clamp_min(1e-4)).std(dim=1).mean().item())
    log_dac_std = float(torch.log(p_dac.clamp_min(1e-4)).std(dim=1).mean().item())

    metrics = {k: round(v / max(n_samples, 1), 5) for k, v in loss_sums.items()}
    metrics.update(
        val_samples=n_samples,
        gt_col_auc=round(_sub_auc(h_any), 5),
        col_auc_static=round(_sub_auc(h_stat), 5),
        col_auc_moving=round(_sub_auc(h_mov), 5),
        col_auc_near=round(_sub_auc(h_near), 5),
        col_auc_far=round(_sub_auc(h_far), 5),
        within_scene_col_auc=round(float(np.mean(ws_aucs)), 5) if ws_aucs else 0.0,
        selected_nc=round(float(sel_gt[:, 0].mean().item()), 5),
        selected_dac=round(float(sel_gt[:, 1].mean().item()), 5),
        selected_ttc=round(float(sel_gt[:, 2].mean().item()), 5),
        selected_ep=round(float(sel_gt[:, 3].mean().item()), 5),
        selected_comfort=round(float(sel_gt[:, 4].mean().item()), 5),
        selected_phys=round(float(gt_phys_all[b_idx, sel].mean().item()), 5),
        selected_ade=round(float(ade[b_idx, sel].mean().item()), 4),
        top1_rewrite_rate=round(float((sel != s1_sel).float().mean().item()), 5),
        rescued_col=rescued,
        newly_col=newly_col,
        net_col_saved=rescued - newly_col,
        col_brier=round(float(((p_col - h_any.astype(np.float64)) ** 2).mean()), 5),
        col_cal_ratio=round(float(p_col.mean() / max(float(h_any.mean()), 1e-6)), 4),
        std_log_nc=round(log_nc_std, 4),
        std_log_dac=round(log_dac_std, 4),
        occ_iou=[round(float((occ_inter[i] / max(float(occ_union[i]), 1.0)).item()), 4) for i in range(len(occ_inter))],
    )
    gates = {
        "col_auc": metrics["gt_col_auc"] >= 0.84,
        "moving_auc": metrics["col_auc_moving"] >= 0.83,
        "nc": metrics["selected_nc"] > 0.953,
        "ttc": metrics["selected_ttc"] > 0.941,
        "ep": metrics["selected_ep"] >= 0.931,
        "phys": metrics["selected_phys"] > 0.910,
    }
    metrics["gates"] = gates
    metrics["gates_passed"] = all(gates.values())
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train HR-v3 distilled TemporalBEVScorer on frozen Stage-1 cache")
    parser.add_argument("--patch-cache-dir", type=str, required=True)
    parser.add_argument("--s1-cache-dir", type=str, required=True)
    parser.add_argument("--oracle-dir", type=str, required=True)
    parser.add_argument("--processed-root", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=6)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.996)
    parser.add_argument("--bev-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--horizon-dim", type=int, default=64)
    parser.add_argument("--num-bev-horizons", type=int, default=4, choices=(1, 2, 4, 8))
    parser.add_argument("--delta-bound", type=float, default=2.5)
    parser.add_argument("--no-scene-tokens", action="store_true")
    parser.add_argument("--no-bev-self-attn", action="store_true")
    parser.add_argument("--no-safety-only", action="store_true")
    parser.add_argument("--pool-h", type=int, default=6)
    parser.add_argument("--pool-w", type=int, default=10)
    parser.add_argument("--num-frames", type=int, default=3)
    parser.add_argument(
        "--distill-mode",
        type=str,
        default="hrv3",
        choices=("hrv3", "gt_only"),
        help="'hrv3' distills HR-v3 safety logits + bev_f16; 'gt_only' runs matched same-arch ablation.",
    )
    parser.add_argument("--hr-v3-mix", type=float, default=0.6)
    parser.add_argument("--bev-f16-weight", type=float, default=0.2)
    parser.add_argument("--occ-weight", type=float, default=0.25)
    parser.add_argument("--rank-weight", type=float, default=0.0)
    parser.add_argument("--rank-margin", type=float, default=1.0)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--bev-dropout", type=float, default=0.15)
    parser.add_argument("--patch-noise-std", type=float, default=0.05)
    parser.add_argument("--patch-token-dropout", type=float, default=0.10)
    parser.add_argument("--temporal-drop-prob", type=float, default=0.10)
    parser.add_argument("--preload-patches", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.distill_mode == "gt_only":
        args.hr_v3_mix = 0.0
        args.bev_f16_weight = 0.0

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    native_bf16 = use_amp and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pool_size = (int(args.pool_h), int(args.pool_w))
    use_scene_tokens = not bool(args.no_scene_tokens)
    use_bev_self_attn = not bool(args.no_bev_self_attn)
    safety_only = not bool(args.no_safety_only)
    num_bev_horizons = int(args.num_bev_horizons)
    if num_bev_horizons == 4:
        occ_steps: Tuple[int, ...] = (-1, 1, 3, 5, 7)
    elif num_bev_horizons == 2:
        occ_steps = (-1, 3, 7)
    elif num_bev_horizons == 8:
        occ_steps = (-1, 0, 1, 2, 3, 4, 5, 6, 7)
    else:
        occ_steps = (-1, 1, 3)

    cfg = DistilledScorerConfig(
        version=2,
        patch_pool_size=pool_size,
        use_scene_tokens=use_scene_tokens,
        bev_dim=args.bev_dim,
        hidden_dim=args.hidden_dim,
        num_frames=args.num_frames,
        use_bev_self_attn=use_bev_self_attn,
        num_bev_horizons=num_bev_horizons,
        horizon_dim=args.horizon_dim,
        safety_only_residual=safety_only,
        delta_bound=args.delta_bound,
        dropout=args.dropout,
        bev_dropout=args.bev_dropout,
        patch_noise_std=args.patch_noise_std,
        patch_token_dropout=args.patch_token_dropout,
        occ_horizons=len(occ_steps),
    )
    model = TemporalBEVScorer(cfg).to(device)
    ema = ModelEMA(model, decay=args.ema_decay)

    train_ds = DistilledScorerDataset(
        patch_cache_dir=Path(args.patch_cache_dir),
        s1_cache_dir=Path(args.s1_cache_dir),
        oracle_dir=Path(args.oracle_dir),
        processed_root=Path(args.processed_root),
        val=False,
        patch_pool_size=pool_size,
        num_frames=args.num_frames,
        temporal_drop_prob=args.temporal_drop_prob,
        use_scene_tokens=use_scene_tokens,
        preload_patches=args.preload_patches,
    )
    val_ds = DistilledScorerDataset(
        patch_cache_dir=Path(args.patch_cache_dir),
        s1_cache_dir=Path(args.s1_cache_dir),
        oracle_dir=Path(args.oracle_dir),
        processed_root=Path(args.processed_root),
        val=True,
        patch_pool_size=pool_size,
        num_frames=args.num_frames,
        temporal_drop_prob=0.0,
        use_scene_tokens=use_scene_tokens,
        preload_patches=args.preload_patches,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(2, args.num_workers // 2),
        pin_memory=True,
        drop_last=False,
        persistent_workers=(args.num_workers > 0),
    )

    total_steps = len(train_loader) * args.epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    loss_kwargs = {
        "hr_v3_mix": args.hr_v3_mix,
        "bev_f16_weight": args.bev_f16_weight,
        "occ_weight": args.occ_weight,
        "rank_weight": args.rank_weight,
        "rank_margin": args.rank_margin,
        "safety_only": safety_only,
    }

    run_meta = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "amp_dtype": str(amp_dtype),
        "distill_mode": args.distill_mode,
        "n_params": sum(p.numel() for p in model.parameters()),
        "base_probabilities": str(Path(args.s1_cache_dir) / "phys_probs.npy"),
        "validation_probability_dtype": "float16",
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "occ_steps": list(occ_steps),
        "scorer_config": cfg.to_dict(),
        "loss_kwargs": loss_kwargs,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    print(
        f"[distilled-scorer] START mode={args.distill_mode} params={run_meta['n_params']:,} "
        f"device={run_meta['device']}",
        flush=True,
    )

    metrics_f = (out_dir / "metrics.jsonl").open("a", encoding="utf-8")

    def _eval_ema():
        backup = ema.swap_into(model)
        try:
            return run_validation(
                model, val_loader, device, amp_dtype, use_amp, loss_kwargs, occ_steps=occ_steps
            )
        finally:
            ema.restore(model, backup)

    def _save(name: str, epoch: int, step: int, val_mets: Dict[str, float]):
        payload = {
            "epoch": epoch,
            "global_step": step,
            "distill_mode": args.distill_mode,
            "scorer_config": cfg.to_dict(),
            "state_dict": model.state_dict(),
            "ema_state_dict": ema.state_dict(),
            "val_metrics": val_mets,
        }
        tmp = out_dir / f".{name}.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, out_dir / name)

    # Record epoch-0 exact Stage-1 parity baseline
    val0 = _eval_ema()
    if val0["top1_rewrite_rate"] != 0.0:
        raise RuntimeError(f"Stage-1 parity failed at step 0: {val0}")
    s1_nc_baseline = float(val0["selected_nc"])
    row0 = {"split": "val", "epoch": 0, "step": 0, **val0}
    metrics_f.write(json.dumps(row0) + "\n")
    metrics_f.flush()
    print(
        f"[VAL ep=00] colAUC={val0['gt_col_auc']:.4f} (stat={val0['col_auc_static']:.4f} mov={val0['col_auc_moving']:.4f} "
        f"ws={val0['within_scene_col_auc']:.4f}) NC={val0['selected_nc']:.4f} TTC={val0['selected_ttc']:.4f} "
        f"EP={val0['selected_ep']:.4f} phys={val0['selected_phys']:.4f} gtBCE={val0['gt_safety_bce']:.4f} "
        f"std(NC/DAC)={val0['std_log_nc']:.3f}/{val0['std_log_dac']:.3f}",
        flush=True,
    )

    best_rank_key: Optional[Tuple[bool, bool, float, float]] = None
    best_gt_bce = float("inf")
    global_step = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep = time.perf_counter()
        tr_sums: Dict[str, float] = defaultdict(float)
        n_tr = 0

        for batch in train_loader:
            B = batch["ego_hist"].shape[0]
            dev_b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            occ_tgt = build_occ_targets(
                dev_b["agent_cur"], dev_b["agent_fut"], dev_b["agent_mask"], horizons=occ_steps
            )

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(
                    dev_b["patches_hist"],
                    dev_b["ego_hist"],
                    dev_b["rel_poses"],
                    dev_b["candidates"],
                    dev_b["base_logits"],
                    scene_hist=dev_b.get("scene_hist"),
                    return_aux=True,
                )
                loss, lmets = compute_distill_loss(
                    out,
                    gt_orig_5=dev_b["gt_orig_5"],
                    teacher_logits_5=dev_b["teacher_logits_5"],
                    teacher_bev_f16=dev_b["teacher_bev_f16"],
                    occ_targets=occ_tgt,
                    **loss_kwargs,
                )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch={epoch} step={global_step}: {lmets}")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)
            global_step += 1

            for k, v in lmets.items():
                tr_sums[k] += float(v.item()) * B
            n_tr += B

        ep_sec = time.perf_counter() - t_ep
        tr_avg = {k: round(v / max(n_tr, 1), 5) for k, v in tr_sums.items()}
        val_m = _eval_ema()
        row = {
            "split": "val",
            "epoch": epoch,
            "step": global_step,
            "ep_sec": round(ep_sec, 1),
            "lr": round(optimizer.param_groups[0]["lr"], 7),
            "train": tr_avg,
            **val_m,
        }
        metrics_f.write(json.dumps(row) + "\n")
        metrics_f.flush()
        print(
            f"[VAL ep={epoch:02d} {ep_sec:4.1f}s] colAUC={val_m['gt_col_auc']:.4f} "
            f"(stat={val_m['col_auc_static']:.4f} mov={val_m['col_auc_moving']:.4f} ws={val_m['within_scene_col_auc']:.4f}) "
            f"NC={val_m['selected_nc']:.4f} TTC={val_m['selected_ttc']:.4f} EP={val_m['selected_ep']:.4f} "
            f"phys={val_m['selected_phys']:.4f} netSaved={val_m['net_col_saved']:+d} "
            f"gtBCE={val_m['gt_safety_bce']:.4f} rw={100*val_m['top1_rewrite_rate']:4.1f}% "
            f"f16Cos={val_m['bev_f16_cos']:.3f} gate={val_m['gates_passed']}",
            flush=True,
        )

        _save("last.ckpt", epoch, global_step, val_m)
        if val_m["gt_safety_bce"] < best_gt_bce:
            best_gt_bce = val_m["gt_safety_bce"]
            _save("best_loss.ckpt", epoch, global_step, val_m)
        # Safety-guarded selection: prefer gate-passing epochs, never prefer NC regression over safe epochs
        rank_key = (
            bool(val_m["gates_passed"]),
            bool(val_m["selected_nc"] >= s1_nc_baseline),
            float(val_m["selected_phys"]),
            -float(val_m["gt_safety_bce"]),
        )
        if best_rank_key is None or rank_key > best_rank_key:
            best_rank_key = rank_key
            _save("best.ckpt", epoch, global_step, val_m)

    metrics_f.close()
    print(
        f"[distilled-scorer] FINISHED mode={args.distill_mode} best_rank={best_rank_key} "
        f"best_gt_safety_bce={best_gt_bce:.5f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
