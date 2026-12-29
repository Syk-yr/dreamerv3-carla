"""Phase 0. Score arbitrary paths with the frozen v2 head plus a coordinate residual."""

import torch
from torch import nn
from torch.nn import functional as F

from agent.dino_drift_hr.physical_metrics import EGO_HL, EGO_HW, EGO_R2C, _rect_overlap


def densify(paths, origin):
    knots = torch.cat((origin, paths), -2)
    a, b = knots[..., :-1, :], knots[..., 1:, :]
    mid = (a + b) * 0.5
    dy = b[..., 2] - a[..., 2]
    mid[..., 2] = a[..., 2] + 0.5 * torch.atan2(dy.sin(), dy.cos())
    return torch.stack((mid, b), -2).flatten(-3, -2)


def grid(xy):
    """Map forward/left metres to HR-v3 128px BEV coordinates, align_corners=True."""
    x, y = xy.unbind(-1)
    return torch.stack((-5 * y / 127, (79 - 5 * x) / 127), -1)


def centers(paths):
    yaw = paths[..., 2]
    return paths[..., :2] + EGO_R2C * torch.stack((yaw.cos(), yaw.sin()), -1)


def risks(paths, future, cur, mask, bev):
    """Batched 0.25s OBB intersections, two time intervals, static and red raster."""
    p = densify(paths.float(), torch.zeros_like(paths[..., :1, :]).float())
    yaw = torch.atan2(cur[..., 3], cur[..., 2])
    origin = torch.cat((cur[..., :2], yaw.unsqueeze(-1)), -1)
    agents = densify(future.float(), origin.unsqueeze(-2)).transpose(1, 2)[:, None]
    c, y = centers(p).unsqueeze(-2), p[..., 2:3]
    ac, ay = agents[..., :2], agents[..., 2]
    margin = 0.20 + 0.25 * (cur[..., 9] > 0.5).float()
    ext = tuple((cur[..., k] + margin)[:, None, None] for k in (6, 7))
    overlap = _rect_overlap(c, y, (EGO_HL, EGO_HW), ac, ay, ext)
    forward = ((ac - c) * torch.stack((y.cos(), y.sin()), -1)).sum(-1)
    hit = (overlap & mask[:, None, None].bool() & (forward > -0.3)).any(-1)
    weights = paths.new_tensor(
        [1, 1, 1, 1, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25]
    )
    weighted = hit.float() * weights
    offsets = paths.new_tensor([-0.8, 0, 1.0])
    pts = c + torch.stack((y.cos(), y.sin()), -1) * offsets[:, None]
    raster = F.grid_sample(
        bev[:, [4, 5]].float(),
        grid(pts.flatten(2, 3)),
        mode="nearest",
        align_corners=True,
    ).amax(-1)
    return torch.stack(
        (
            weighted[..., :8].amax(-1),
            weighted[..., 8:].amax(-1),
            0.7 * raster[:, 0],
            raster[:, 1],
        ),
        -1,
    )


def features(out, paths, cur, mask, phys, imit):
    hazards = risks(paths, out["pred_agent_fut"], cur, mask, out["bev_float"])
    return torch.cat(
        (
            phys.float(),
            imit.float().unsqueeze(-1),
            hazards,
            paths.float().flatten(-2) / 20,
        ),
        -1,
    )


class Calibrator(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(34, 96), nn.SiLU(), nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, 6)
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, x):
        return x[..., :6] + self.head(x)


@torch.no_grad()
def query(model, bev, ego, cur, mask, proposals):
    """Interpolate the HR mode latent by path distance. Re-sample BEV for each new path."""
    context = {}

    def capture(module, args, kwargs):
        context.update(tokens=args[2], rule=args[3], kwargs=kwargs)

    handle = model.scorer.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        out = model.forward_core(bev, ego, cur, mask)
    finally:
        handle.remove()
    d = (
        (proposals[:, :, None, :, :2] - out["poses"][:, None, :, :, :2])
        .norm(dim=-1)
        .mean(-1)
    )
    modes = torch.softmax(-d / 0.35, -1) @ out["modes"].float()
    phys, imit, _ = model.scorer(
        modes, proposals, context["tokens"], context["rule"], **context["kwargs"]
    )
    paths = torch.cat((proposals, out["poses"]), 1)
    x = features(
        out,
        paths,
        cur,
        mask,
        torch.cat((phys, out["phys_logits"]), 1),
        torch.cat((imit, out["imit_logits"]), 1),
    )
    return x, paths, out, context["kwargs"]["bev_f16"]
