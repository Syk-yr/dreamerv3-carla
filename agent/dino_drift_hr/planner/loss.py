"""Pose reconstruction and multi-temperature drifting field losses."""
import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def pose_difference(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    difference = pred.float() - target.float()
    yaw = difference[..., 2:]
    return torch.cat((difference[..., :2], torch.atan2(yaw.sin(), yaw.cos())), dim=-1)


def _official_cdist(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return torch.cdist(x, y, compute_mode="donot_use_mm_for_euclid_dist").clamp_min(math.sqrt(eps))


def official_drift_target(
    gen: torch.Tensor,
    fixed_pos: torch.Tensor,
    R_list: Tuple[float, ...] = (0.02, 0.05, 0.2),
    positive_mask: Optional[torch.Tensor] = None,
    weight_pos: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    B, C_g, S = gen.shape
    C_p = fixed_pos.shape[1]
    if C_p < 1 or C_g < 2:
        raise ValueError("Drifting requires at least 1 positive and 2 generated candidates")
    if positive_mask is None:
        positive_mask = torch.ones((B, C_p), device=gen.device, dtype=torch.bool)
    positive_mask = positive_mask.to(device=gen.device, dtype=torch.bool)
    if weight_pos is None:
        weight_pos = positive_mask.float()
    else:
        weight_pos = weight_pos.detach().to(device=gen.device, dtype=torch.float32)
        weight_pos = weight_pos.masked_fill(~positive_mask, 0.0)
        positive_mask = positive_mask & (weight_pos > 0)

    with torch.no_grad(), torch.autocast(device_type=gen.device.type, enabled=False):
        old_gen = gen.detach().float()
        fixed_pos = fixed_pos.detach().float().masked_fill(~positive_mask[..., None], 0.0)
        weight_pos = weight_pos / weight_pos.sum(dim=1, keepdim=True).clamp_min(1e-8)
        targets = torch.cat([old_gen, fixed_pos], dim=1)
        target_weights = torch.cat([torch.ones((B, C_g), device=gen.device), weight_pos], dim=1)
        info: Dict[str, torch.Tensor] = {}

        dist = _official_cdist(old_gen, targets)
        scale = (dist * target_weights[:, None]).sum() / (target_weights.sum() * C_g)
        scale_inputs = torch.clamp(scale / math.sqrt(float(S)), min=1e-3)
        origin = old_gen.mean(dim=1, keepdim=True)
        gen_centered = (old_gen - origin) / scale_inputs
        pos_centered = (fixed_pos - origin) / scale_inputs
        dist_normed = dist / torch.clamp(scale, min=1e-3)

        self_mask = torch.eye(C_g, device=gen.device, dtype=torch.bool)[None]
        log_weights = weight_pos.log().masked_fill(~positive_mask, -torch.inf)
        force_across_R = torch.zeros_like(gen_centered)
        for R in R_list:
            pos_logits = -dist_normed[:, :, C_g:] / float(R) + log_weights[:, None]
            neg_logits = (-dist_normed[:, :, :C_g] / float(R)).masked_fill(self_mask, -torch.inf)
            aff_pos = F.softmax(pos_logits, dim=-1)
            aff_neg = F.softmax(neg_logits, dim=-1)
            total_force_R = torch.bmm(aff_pos, pos_centered) - torch.bmm(aff_neg, gen_centered)
            f_norm_val = (total_force_R ** 2).mean()
            info[f"loss_{R}"] = f_norm_val
            force_across_R = force_across_R + total_force_R / torch.sqrt(torch.clamp(f_norm_val, min=1e-8))
        target = old_gen + force_across_R * scale_inputs
        info["scale_inputs"] = scale_inputs
    return target.detach(), scale_inputs.detach(), info


@torch.no_grad()
def _cover_assignment(pred: torch.Tensor, prior: torch.Tensor, positives: torch.Tensor, weights: torch.Tensor):
    valid = weights > 0
    costs = pose_difference(pred[:, :, None], positives[:, None]).abs().mean((-2, -1))
    gt_idx = costs[:, :, 0].argmin(1)
    weighted = (costs * weights[:, None]).cpu().numpy()
    assignments = torch.full(pred.shape[:2], -1, dtype=torch.long)
    for b, (gt_mode, active) in enumerate(zip(gt_idx.tolist(), valid.cpu())):
        assignments[b, gt_mode] = 0
        supports = active.nonzero().flatten()[1:]
        if len(supports):
            modes = [m for m in range(pred.shape[1]) if m != gt_mode]
            if len(supports) > len(modes):
                supports = supports[: len(modes)]
            rows, cols = linear_sum_assignment(weighted[b][modes][:, supports.numpy()])
            assignments[b, [modes[r] for r in rows]] = supports[cols]
    assignments = assignments.to(pred.device)
    covered = assignments >= 0

    safe = valid.clone()
    safe[:, 0] = ~valid[:, 1:].any(1)
    distance = (prior[:, :, None, :, :2] - positives[:, None, :, :, :2]).norm(dim=-1).mean(-1)
    nearest = distance.masked_fill(~safe[:, None], torch.inf).argmin(-1)
    targets = torch.where(covered, assignments, nearest)
    cover_mass = weights.gather(1, targets) * covered
    weak_mass = (~covered).float() / (~covered).sum(1, keepdim=True).clamp_min(1)
    return targets, gt_idx, cover_mass, weak_mass


def matched_trajectory_loss(
    pred: torch.Tensor,
    positives: torch.Tensor,
    weights: torch.Tensor,
    *,
    prior: Optional[torch.Tensor] = None,
    gt_idx: Optional[torch.Tensor] = None,
    relaxed_wta_eps: float = 0.05,
    rec_weight: float = 1.0,
    drift_weight: float = 0.05,
    temperatures: Tuple[float, ...] = (0.02, 0.05, 0.2),
):
    batch, modes, steps, dims = pred.shape
    pred = pred.float()
    positives, weights = positives.detach().to(pred), weights.detach().to(pred)
    valid = weights > 0
    positives = positives.masked_fill(~valid[..., None, None], 0.0)
    batch_idx = torch.arange(batch, device=pred.device)

    if prior is not None:
        nearest, gt_idx, cover_mass, weak_mass = _cover_assignment(pred, prior.detach().float(), positives, weights)
        mass = (1.0 - relaxed_wta_eps) * cover_mass + relaxed_wta_eps * weak_mass
    else:
        costs = (pred.detach()[:, :, None, :, :2] - positives[:, None, :, :, :2]).norm(dim=-1).mean(-1)
        costs = costs.masked_fill(~valid[:, None], torch.inf)
        support_ade, nearest = costs.min(dim=-1)
        if gt_idx is None:
            gt_idx = costs[:, :, 0].argmin(dim=1)
        nearest[batch_idx, gt_idx] = 0
        eps = 0.1
        weak_budget = eps * (modes - 1) / modes
        priority = (support_ade / 2.0).clamp_min(1.0)
        priority[batch_idx, gt_idx] = 0.0
        mass = weak_budget * priority / priority.sum(dim=1, keepdim=True).clamp_min(1.0)
        mass[batch_idx, gt_idx] = 1.0 - weak_budget

    targets = positives.gather(1, nearest[..., None, None].expand(-1, -1, steps, dims))
    residual = pose_difference(pred, targets)
    errors = residual.abs().mean(dim=(-2, -1))
    loss_rec = rec_weight * (errors * mass).sum(1).mean()

    gen = pred[..., :2].flatten(2)
    loss_drift = gen.sum() * 0.0
    info: Dict[str, torch.Tensor] = {}
    if drift_weight > 0.0:
        target, scale, info = official_drift_target(
            gen, positives[..., :2].flatten(2), weight_pos=weights, R_list=temperatures
        )
        diff = (gen - target) / scale
        loss_drift = drift_weight * diff.square().mean()

    with torch.no_grad():
        info["matched_gt_rec"] = errors[batch_idx, gt_idx].mean()
        info["all_mode_support_rec"] = errors.mean()
    return loss_rec, loss_drift, info, gt_idx
