"""V6-HD conditional objectives, HR-v3 trajectory targets and world-model diagnostics."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .geo_bev import EXT_X_RANGE, EXT_Y_MAX, xy_to_ext_bev_grid


# All groups share the same model, raw labels and augmentation. Only the teacher targets differ.
V6_GROUPS = {
    "A": (),
    "B": ("scene",),
    "C": ("scene", "future"),
    "D": ("scene", "future", "consequence"),
}


def conditional_bce(logits, gt):
    """Unnormalized conditional Bernoulli losses for [N, D|N, T|ND, E|ND].

    D is fractional. Use the true N*D as a weight, never a prediction or a hard DAC threshold.
    Averaging over proposals gives exactly zero contribution for undefined conditionals.
    """
    labels = gt[..., :4].detach().float()
    n, d = labels[..., 0], labels[..., 1]
    weights = torch.stack((torch.ones_like(n), n, n * d, n * d), dim=-1)
    loss = F.binary_cross_entropy_with_logits(logits.float(), labels, reduction="none")
    return (loss * weights).mean(dim=(0, 1))


@torch.no_grad()
def rasterize_obb(boxes, valid, hw, x_range=EXT_X_RANGE, y_max=EXT_Y_MAX):
    """Intersect oriented vehicle footprints with BEV cells by the separating axis test.

    boxes [B,T,A,5] = x,y,yaw,half-length,half-width in ego coordinates. Both axes
    descend to match grid_sample(align_corners=False). Broadcast over small agent chunks.
    """
    h, w = hw
    dx, dy = (x_range[1] - x_range[0]) / h, 2 * y_max / w
    xs = x_range[1] - (torch.arange(h, device=boxes.device, dtype=torch.float32) + .5) * dx
    ys = y_max - (torch.arange(w, device=boxes.device, dtype=torch.float32) + .5) * dy
    occ = torch.zeros((*boxes.shape[:2], h, w), device=boxes.device, dtype=torch.bool)
    for block, mask in zip(boxes.float().split(8, dim=2), valid.bool().split(8, dim=2)):
        mask = mask & torch.isfinite(block).all(-1) & (block[..., 3:5] > 0).all(-1)
        x, y, yaw, hl, hwid = (v[..., None, None] for v in block[..., :5].unbind(-1))
        c, s = yaw.cos(), yaw.sin()
        u, v = xs[:, None] - x, ys - y
        overlap = (u.abs() <= hl * c.abs() + hwid * s.abs() + dx / 2)
        overlap = overlap & (v.abs() <= hl * s.abs() + hwid * c.abs() + dy / 2)
        overlap &= (u * c + v * s).abs() <= hl + (dx * c.abs() + dy * s.abs()) / 2
        overlap &= (v * c - u * s).abs() <= hwid + (dx * s.abs() + dy * c.abs()) / 2
        occ |= (overlap & mask[..., None, None]).any(2)
    return occ.float()


@torch.no_grad()
def teacher_occupancy(future, cur, mask, hw):
    """HR-v3 future.npy already contains absolute poses in the current ego frame."""
    if future.shape != (*cur.shape[:2], 8, 3) or mask.shape != cur.shape[:2]:
        raise ValueError("Expected matching HR-v3 slots and eight future poses")
    ext = cur[..., None, 6:8].expand(-1, -1, 8, -1)
    boxes = torch.cat((future.float(), ext.float()), -1).transpose(1, 2)
    return rasterize_obb(boxes, mask[:, None].expand(-1, 8, -1), hw)


def occupancy_loss(logits, target):
    logits = logits.float()
    prob = logits.sigmoid()
    focal = ((prob - target).square() * F.binary_cross_entropy_with_logits(
        logits, target, reduction="none")).mean()
    dice = 1 - (2 * (prob * target).sum((-2, -1)) + 1) / (
        prob.sum((-2, -1)) + target.sum((-2, -1)) + 1)
    return focal + .5 * dice.mean()


def teacher_losses(out, batch, group):
    """Keep marginal teacher scores on a separate auxiliary head, never the conditional logits."""
    signals = V6_GROUPS[group]
    zero = out["conditional_logits"].new_zeros(())
    future_loss = consequence_loss = zero
    if "future" in signals:
        occ = out["teacher_occ_logits"]
        target = teacher_occupancy(batch["teacher_future"], batch["agent_cur"],
                                   batch["agent_mask"], occ.shape[-2:])
        future_loss = occupancy_loss(occ, target)
    if "consequence" in signals:
        # Near/far moving-object risk, static risk, off-road fraction, marginal NC and TTC.
        risk = batch["teacher_risk"].detach().float()
        safe = batch["teacher_logits_5"].detach().float()[..., [0, 2]].sigmoid()
        target = torch.cat((risk, safe), dim=-1)
        consequence_loss = F.binary_cross_entropy_with_logits(
            out["teacher_consequence_logits"].float(), target)
    return future_loss, consequence_loss


@torch.no_grad()
def moving_center_counts(occ_logits, boxes, mask):
    """Per-horizon recall of moving GT centers in the positive occupancy cells."""
    xy = boxes[..., :2].float()
    valid = mask.bool() & torch.isfinite(boxes).all(-1)
    moving = valid[:, 1:] & valid[:, :-1] & ((xy[:, 1:] - xy[:, :-1]).norm(dim=-1) > .25)
    grid = xy_to_ext_bev_grid(xy[:, 1:])
    moving &= (grid.abs() < 1).all(dim=-1)
    # Query a single prediction at the center of each in-range agent, not the whole background.
    pred = F.grid_sample(occ_logits[:, 1:].flatten(0, 1).float().unsqueeze(1),
                         grid.nan_to_num().flatten(0, 1).unsqueeze(2),
                         mode="nearest", align_corners=False).reshape_as(moving)
    return torch.stack(((moving & (pred > 0)).sum((0, 2)), moving.sum((0, 2))))


def summarize_future_metrics(intersection, union, moving_counts):
    """Accumulate over all examples before dividing, with undefined frames marked null."""
    hits, counts = moving_counts
    return dict(
        future_iou=[round(float(v), 5) if n else None for v, n in
                    zip(intersection / union.clamp_min(1), union)],
        moving_center_recall=[round(float(v), 5) if n else None for v, n in
                              zip(hits / counts.clamp_min(1), counts)],
        moving_center_count=counts.tolist(),
    )
