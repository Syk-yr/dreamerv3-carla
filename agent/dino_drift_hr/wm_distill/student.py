"""Camera-only scorer. Scene history is oldest first with left replication at clip start."""

import torch
from torch import nn
from torch.nn import functional as F

from agent.dino_drift_hr.physical_metrics import composite_physical_score

from .oracle import centers, grid


def utility(phys, imitation, risk, anchor=None):
    safe = composite_physical_score(phys.float())
    if anchor is not None:
        safe = torch.minimum(safe, composite_physical_score(anchor.float()))
    near, far, static, red = risk.float().unbind(-1)
    return (
        safe.clamp_min(1e-4).log()
        + 0.55 * imitation.float().log_softmax(-1)
        + 2.2 * torch.log1p(-0.95 * torch.maximum(near, far))
        + 2.5 * torch.log1p(-0.95 * static)
        + 0.5 * torch.log1p(-0.95 * red)
    )


def sample_timeline(frames, paths):
    """Sample x,y at each 0.5s knot with linear interpolation across whole seconds."""
    b, t, c, _h, _w = frames.shape
    g = grid(centers(paths.float()))
    values = F.grid_sample(
        frames.flatten(0, 1).float(), g.repeat_interleave(t, 0), align_corners=True
    ).view(b, t, c, paths.shape[1], 8)
    current = values[:, 0].permute(0, 2, 3, 1)
    # For each knot select just the matching one-second interval.
    k = torch.arange(8, device=paths.device)
    vals = values.permute(0, 3, 1, 4, 2)
    right = vals[:, :, k // 2 + 1, k]
    left = vals[:, :, k // 2, k]
    return current, torch.where((k % 2 == 0)[:, None], (left + right) * 0.5, right)


class Cam2STBEV(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.width = width
        self.project = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, width))
        self.ego = nn.Linear(13, width)
        self.register_buffer(
            "scale",
            torch.tensor(
                [1.0, 1.0, 1.0, 10.0, 10.0, 5.0, 5.0, 1.0, 1.0, 1.0, 1.0, 20.0, 20.0]
            ),
        )
        self.pos = nn.Linear(2, width)
        row, col = torch.meshgrid(
            torch.linspace(-1, 1, 16), torch.linspace(-1, 1, 16), indexing="ij"
        )
        self.register_buffer("coords", torch.stack((row, col), -1).reshape(256, 2))
        self.temporal = nn.Linear(4 * width, width)
        self.queries = nn.Parameter(0.1 * torch.randn(1, 256 + 16, width))
        self.attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.spatial = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1), nn.GroupNorm(8, width), nn.SiLU()
        )
        self.update = nn.Conv2d(width, 2 * width, 3, padding=1)
        self.next_state = nn.Conv2d(width, width, 3, padding=1)
        self.motion = nn.Linear(width, 8 * 3 + 1)
        self.aux_bev = nn.Conv2d(width, 192, 1)
        self.aux_occ = nn.Sequential(nn.Conv2d(width, 2 * 4, 1), nn.PixelShuffle(2))

    def forward(self, history, ego, aux=False, evolve=True):
        b = history.shape[0]
        tokens = self.project(history)
        if self.training:
            tokens = tokens + torch.randn_like(tokens) * 0.05
            tokens = tokens * F.dropout(torch.ones_like(tokens[..., :1]), 0.1, True)
        context = self.temporal(tokens.transpose(1, 2).flatten(-2)) + tokens[:, -1]
        q = (
            self.queries
            + F.pad(self.pos(self.coords), (0, 0, 0, 16))[None]
            + self.ego(ego / self.scale)[:, None]
        )
        query = self.norm(q + self.attn(q, context, context, need_weights=False)[0])
        dyn = query[:, 256:]
        raw = self.motion(dyn).float()
        motion = raw[..., :24].reshape(b, 16, 8, 3)
        x = query[:, :256].transpose(1, 2).reshape(b, self.width, 16, 16)
        x = x + self.spatial(x)
        states = [x]
        for _ in range(4):
            if evolve:
                reset, gate = self.update(x).sigmoid().chunk(2, 1)
                x = (1 - gate) * x + gate * self.next_state(x * reset).tanh()
            states.append(x)
        frames = torch.stack(states, 1)
        out = {"motion": motion, "presence": raw[..., 24]}
        if aux:
            out["bev"] = self.aux_bev(states[0])
            out["occ"] = self.aux_occ(frames[:, 1:].flatten(0, 1)).view(b, 4, 2, 32, 32)
        return frames, dyn, out


class STBEVScorer(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.world = Cam2STBEV(width)
        self.path = nn.Sequential(
            nn.Linear(width * 2 + 3, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.query = nn.Sequential(nn.Linear(8 * width, width), nn.LayerNorm(width))
        self.cross = nn.MultiheadAttention(width, 4, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(width * 2 + 8, 128), nn.SiLU(), nn.Linear(128, 10)
        )
        self.stop = nn.Linear(width, 1)

    def forward(self, history, ego, paths, *, aux=False, evolve=True):
        frames, dyn, out = self.world(history, ego, aux, evolve)
        current, future = sample_timeline(frames, paths)
        sampled = self.path(torch.cat((current, future, paths.float() / 20), -1))
        q = self.query(sampled.flatten(-2))
        z = self.cross(q, dyn, dyn, need_weights=False)[0]
        offset = (
            centers(paths.float())[:, :, None] / 20 - out["motion"][:, None, :, :, :2]
        )
        clearance = (
            offset.norm(dim=-1) + 2 * (-out["presence"][:, None, :, None]).sigmoid()
        ).amin(2)
        h = self.head(torch.cat((q, z, clearance), -1)).float()
        out.update(
            phys=h[..., :5],
            imit=h[..., 5],
            risk=h[..., 6:],
            stop=self.stop(frames[:, 0].mean((-2, -1))).float(),
        )
        return out
