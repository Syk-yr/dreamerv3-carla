"""Pure-PyTorch GPU-fast physical consequence metrics & multi-positive pool for Bench2Drive (zero W4S).

Computes exact physical safety and driving metrics directly from ``boxes_sidecar.npz`` and
``drivable_sidecar.npy``:
  * ``NC`` (no_at_fault_collisions): oriented SAT box overlap with forward-fault filter
  * ``DAC`` (drivable_area_compliance): exact ego-center drivable raster lookup
  * ``TTC`` (time_to_collision_within_bound): 0.5s lookahead collision check
  * ``EP`` (ego_progress): forward projection along GT progress direction
  * ``Comfort``: longitudinal acceleration (<9.0 m/s^2) and yaw-rate (<1.5 rad/s) bounds
"""
import math
from typing import Dict, Tuple

import torch

EGO_HL: float = 2.45
EGO_HW: float = 0.92
EGO_R2C: float = 1.35
DT: float = 0.5
EP_SHORT_METERS: float = 5.0
DRIVE_F0: float = -10.0
DRIVE_L0: float = -25.0
DRIVE_RES: float = 0.5
DRIVE_NF: int = 120
DRIVE_NL: int = 100

PHYS_METRIC_NAMES: Tuple[str, ...] = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "time_to_collision_within_bound",
    "ego_progress",
    "comfort",
)


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _rect_overlap(c1, yaw1, e1, c2, yaw2, e2) -> torch.Tensor:
    d = c2 - c1
    out = None
    for yaw, (hl_a, hw_a), (hl_b, hw_b) in ((yaw1, e1, e2), (yaw2, e2, e1)):
        ca, sa = torch.cos(yaw), torch.sin(yaw)
        for ax, ay, half_a in ((ca, sa, hl_a), (-sa, ca, hw_a)):
            proj_d = (d[..., 0] * ax + d[..., 1] * ay).abs()
            oth = yaw2 if yaw is yaw1 else yaw1
            co, so = torch.cos(oth), torch.sin(oth)
            r_oth = (co * ax + so * ay).abs() * hl_b + (-so * ax + co * ay).abs() * hw_b
            sep = proj_d > (half_a + r_oth)
            out = sep if out is None else (out | sep)
    return ~out


def _on_drivable(patch: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    fi = ((xy[..., 0] - DRIVE_F0) / DRIVE_RES).long()
    li = ((xy[..., 1] - DRIVE_L0) / DRIVE_RES).long()
    ok = (fi >= 0) & (fi < DRIVE_NF) & (li >= 0) & (li < DRIVE_NL)
    fi, li = fi.clamp(0, DRIVE_NF - 1), li.clamp(0, DRIVE_NL - 1)
    b = torch.arange(patch.shape[0], device=patch.device)[:, None, None].expand_as(fi)
    v = patch[b, fi, li].float()
    if v.numel() > 0 and v.max() > 1.5:
        v = (v > 127.5).float()
    return torch.where(ok, v, torch.ones_like(v))


def trajectory_comfort(ego_c: torch.Tensor, ego_y: torch.Tensor) -> torch.Tensor:
    """Trajectory-only comfort using the same origin and timestep as offline labels."""
    xy = torch.cat([torch.zeros_like(ego_c[..., :1, :]), ego_c], dim=-2)
    yaw = torch.cat([torch.zeros_like(ego_y[..., :1]), ego_y], dim=-1)
    v = torch.diff(xy, dim=-2).norm(dim=-1) / DT
    acc = ((v[..., 2:] - v[..., :-2]) / (2.0 * DT)).abs()
    yr = _wrap(torch.diff(yaw, dim=-1)).abs() / DT
    return ((acc.amax(-1) < 9.0) & (yr.amax(-1) < 1.5)).float()


@torch.no_grad()
def label_candidates_physical(
    pool: torch.Tensor,
    boxes: torch.Tensor,
    bmask: torch.Tensor,
    gt: torch.Tensor,
    drive: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Compute exact physical metrics ``[B, M]`` for candidate trajectories ``pool [B, M, 8, 3]``."""
    dev = pool.device
    pool_f = pool.float()
    boxes_f = boxes.to(dev).float()
    bmask_b = bmask.to(dev).bool() & torch.isfinite(boxes_f).all(-1)
    gt_f = gt.to(dev).float()

    ego_y = pool_f[..., 2]
    ego_c = pool_f[..., :2] + EGO_R2C * torch.stack([torch.cos(ego_y), torch.sin(ego_y)], dim=-1)
    a_c = boxes_f[:, 1:, :, :2]
    a_y = boxes_f[:, 1:, :, 2]
    a_e = boxes_f[:, 1:, :, 3:5]
    a_m = bmask_b[:, 1:]

    def coll(ec: torch.Tensor, ey: torch.Tensor) -> torch.Tensor:
        c1, y1 = ec.unsqueeze(3), ey.unsqueeze(3)
        c2, y2, hb = a_c.unsqueeze(1), a_y.unsqueeze(1), a_e.unsqueeze(1)
        ov = _rect_overlap(
            c1,
            y1,
            (torch.full_like(y1, EGO_HL), torch.full_like(y1, EGO_HW)),
            c2,
            y2,
            (hb[..., 0], hb[..., 1]),
        )
        ov = ov & a_m.unsqueeze(1)
        rel = c2 - c1
        fwd = rel[..., 0] * torch.cos(y1) + rel[..., 1] * torch.sin(y1)
        ov = ov & (fwd > -0.5)
        return ov.any(-1).any(-1)

    noc = (~coll(ego_c, ego_y)).float()
    ec2 = torch.cat([ego_c[:, :, 1:], ego_c[:, :, -1:]], dim=2)
    ey2 = torch.cat([ego_y[:, :, 1:], ego_y[:, :, -1:]], dim=2)
    ttc = (~coll(ec2, ey2)).float()

    gdir = gt_f[:, -1, :2]
    gdir = gdir / gdir.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    proj = (pool_f[:, :, -1, :2] * gdir[:, None]).sum(-1).clamp_min(0.0)
    ref = (gt_f[:, -1, :2] * gdir).sum(-1)[:, None]
    prog = torch.where(ref > EP_SHORT_METERS, proj / ref.clamp_min(1e-3), torch.ones_like(proj)).clamp(0.0, 1.0)

    comfort = trajectory_comfort(ego_c, ego_y)

    dac = _on_drivable(drive.to(dev), ego_c).mean(-1)
    phys_score = noc * dac * (5.0 * prog + 5.0 * ttc + 2.0 * comfort) / 12.0
    return {
        "no_at_fault_collisions": noc,
        "drivable_area_compliance": dac,
        "time_to_collision_within_bound": ttc,
        "ego_progress": prog,
        "comfort": comfort,
        "phys_score": phys_score,
    }


def composite_physical_score(probs_5: torch.Tensor) -> torch.Tensor:
    """Compute multiplicative physical driving score from ``[..., 5]`` probabilities ``(NC, DAC, TTC, EP, Comfort)``."""
    nc, dac, ttc, ep, comfort = probs_5.unbind(dim=-1)
    return nc * dac * (5.0 * ep + 5.0 * ttc + 2.0 * comfort) / 12.0


@torch.no_grad()
def build_physical_positive_pool(
    gt_traj: torch.Tensor,
    candidates: torch.Tensor,
    boxes: torch.Tensor,
    bmask: torch.Tensor,
    drive: torch.Tensor,
    *,
    max_extra: int = 4,
    min_distinct_ade: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    """Build a zero-W4S physically safe multi-positive trajectory pool from GT + candidate modes.

    Slot 0 is always GT (weight 1.0). Up to ``max_extra`` additional distinct safe candidates
    (``NC=1, DAC>=0.95, TTC=1, EP>=0.40``) are greedily selected by descending ``phys_score`` with
    pairwise ADE >= ``min_distinct_ade`` so 20 modes preserve multi-modal coverage without collapsing.
    """
    B, M, T, D = candidates.shape
    dev = candidates.device
    mets = label_candidates_physical(candidates, boxes, bmask, gt_traj, drive)
    safe = (
        (mets["no_at_fault_collisions"] > 0.5)
        & (mets["drivable_area_compliance"] >= 0.95)
        & (mets["time_to_collision_within_bound"] > 0.5)
        & (mets["ego_progress"] >= 0.40)
    )
    scores = mets["phys_score"].masked_fill(~safe, -1.0)
    order = torch.argsort(scores, dim=1, descending=True)

    positives = torch.zeros((B, 1 + max_extra, T, D), device=dev, dtype=gt_traj.dtype)
    weights = torch.zeros((B, 1 + max_extra), device=dev, dtype=torch.float32)
    positives[:, 0] = gt_traj
    weights[:, 0] = 1.0

    cand_xy = candidates[..., :2].float()
    gt_xy = gt_traj[..., :2].float()
    # Greedy distinct selection per scene (small B, M=20 -> <0.1 ms).
    for b in range(B):
        chosen_xy = [gt_xy[b]]
        slot = 1
        for m in order[b].tolist():
            if slot > max_extra:
                break
            sc_val = float(scores[b, m].item())
            if sc_val <= 0.0:
                break
            xy_m = cand_xy[b, m]
            if all(float((xy_m - prev).norm(dim=-1).mean().item()) >= min_distinct_ade for prev in chosen_xy):
                positives[b, slot] = candidates[b, m]
                weights[b, slot] = 0.35 * sc_val
                chosen_xy.append(xy_m)
                slot += 1

    return positives, weights, mets
