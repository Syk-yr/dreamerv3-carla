"""Shared World4Scorer scoring for rollout, replay and greedy evaluation."""
from typing import Dict

import torch
import torch.nn.functional as F

from discorl.cameras import differentiable_route_bonus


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
