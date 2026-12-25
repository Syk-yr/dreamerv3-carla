"""Shared World4Scorer scoring for rollout, replay and greedy evaluation."""
from typing import Dict

import torch
import torch.nn.functional as F


def differentiable_route_bonus(
    proposals: torch.Tensor, route_pts: torch.Tensor, route_mask: torch.Tensor
) -> torch.Tensor:
    """Agreement between the proposed trajectories and forward route points.
    - Uses unbiased=False (ddof=0) to match NumPy's b.std() to < 1e-6.
    - Detaches pool mean and std so d(B_route_i)/d(tau_j) == 0 for all j != i.
    """
    if route_pts.shape[1] < 2:
        return proposals.new_zeros(proposals.shape[:2])
    w = proposals[:, :, :, :2].float()  # (N_b, 64, 8, 2)
    r = route_pts.float()               # (N_b, M_r, 2)
    diff = w.unsqueeze(3) - r.unsqueeze(1).unsqueeze(2)  # (N_b, 64, 8, M_r, 2)
    dist = torch.sqrt(diff.square().sum(dim=-1) + 1e-12)  # (N_b, 64, 8, M_r)
    dist = torch.where(route_mask[:, None, None, :], dist, torch.full_like(dist, 1e4))
    min_d = dist.amin(dim=-1)  # (N_b, 64, 8)
    tw = torch.linspace(0.5, 1.5, min_d.shape[-1], device=proposals.device, dtype=torch.float32)
    b = torch.exp(-(min_d * tw).sum(dim=-1) / tw.sum() / 4.0)  # (N_b, 64)
    # Detach pool statistics so candidate i's gradient never perturbs candidate j != i
    b_mean = b.mean(dim=-1, keepdim=True).detach()
    sd = b.std(dim=-1, unbiased=False, keepdim=True).detach()
    valid = (route_mask.sum(dim=-1, keepdim=True) >= 2) & (sd > 1e-3)
    norm_b = (b - b_mean) / sd.clamp_min(1e-3)
    return torch.where(valid, norm_b, torch.zeros_like(norm_b)).to(proposals.dtype)


def compute_stabilized_phys_score(cfg, pred_logit: Dict[str, torch.Tensor]) -> torch.Tensor:
    """Numerically stabilized World4Scorer Eq.(2) physical score (avoids bf16 .sigmoid().log() -inf)."""
    noc = F.logsigmoid(pred_logit["no_at_fault_collisions"].float())
    dac = F.logsigmoid(pred_logit["drivable_area_compliance"].float())
    ddc = F.logsigmoid(pred_logit["driving_direction_compliance"].float())
    ttc = torch.sigmoid(pred_logit["time_to_collision_within_bound"].float())
    ep = torch.sigmoid(pred_logit["ego_progress"].float())
    comf = torch.sigmoid(pred_logit["comfort"].float())
    weighted_sum = (
        float(cfg.ttc) * ttc
        + float(cfg.ep) * ep
        + float(cfg.comfort) * comf
    ).clamp_min(1e-4)
    score = (
        float(cfg.noc) * noc
        + float(cfg.dac) * dac
        + float(cfg.ddc) * ddc
        + torch.log(weighted_sum)
    )
    return score
