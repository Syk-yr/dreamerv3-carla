"""Extended-range geometric spatio-temporal BEV world-model scorer (V4-HD / V5-HD / V6-HD).

Design invariants:
  1. Frozen Stage-1 Planner & FourViewEncoder (bit-exact same 20 candidate trajectories, oADE=0.4912m).
  2. ZERO Residual Stacking Leakage: trained standalone without adding or conditioning on Stage-1's
     overfitted train-split ``base_logits`` or ``scene.npy``. V5 jointly predicts safety and progress
     and computes comfort from the proposals. V4 checkpoints keep their original scoring modes.
  3. Exact 3D-to-2D Analytical Pinhole Pillar Super-Sampling (0.05px error across all 4 Bench2Drive
     cameras) from full-resolution ``48x82`` DINOv2 spatial patches onto an extended ``28x18`` metric
     BEV grid covering ``x in [-36, +42]m, y in [-24, +24]m`` (capturing the 27% rear-approaching
     overtaking vehicles in ``CAM_BACK`` plus 65x sharper front/side resolution), complemented by
     coarse ``6x10`` multi-height lifting & light cross-attention for sky/horizon/vertical context.
  4. Exact SE(2) 3-frame ego-motion alignment + 2-layer global BEV Self-Attention + 8-step future
     BEV rollout + physically-factorized 3-point ego-footprint hazard head (NC survival product law,
     exact +0.5s TTC shift, exact per-step mean DAC) for V4/V5. V6 decodes conditional physical
     value from time-aligned footprint samples, shifted samples, ego state and navigation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from agent.dino_drift_hr.config import HR_BEV_EV_TO_BOTTOM, HR_BEV_PPM, HR_BEV_SIZE
from agent.dino_drift_hr.physical_metrics import EGO_R2C, EP_SHORT_METERS, composite_physical_score, trajectory_comfort


def navigation_progress(candidates: torch.Tensor, ego: torch.Tensor) -> torch.Tensor:
    """Estimate progress from the current 20 m navigation target and the planner's proposals.

    The target defines direction only. The 90th percentile of projected travel is a
    per-scene reference robust to a single fast outlier among 20 modes. Keep EP neutral
    for short maneuvers or a missing direction. No future expert poses are inputs.
    """
    target = ego[:, 11:13].float()
    direction = F.normalize(target, dim=-1, eps=1e-3)
    distance = (candidates[:, :, -1, :2].float() * direction[:, None]).sum(-1).clamp_min(0)
    ref = torch.quantile(distance, 0.90, dim=1, keepdim=True)
    return torch.where(ref > 5.0, (distance / ref.clamp_min(1e-3)).clamp_max(1.0), torch.ones_like(distance))

# Exact Bench2Drive 4-camera extrinsics/intrinsics in CARLA ego-center frame (+x fwd, +y right, +z up)
B2D_CAMS_SPEC: Tuple[Tuple[str, float, float, float, float, float], ...] = (
    ("rgb_front",       0.80,  0.00, 1.60,   0.0,  70.0),
    ("rgb_back",       -2.00,  0.00, 1.60, 180.0, 110.0),
    ("rgb_front_left",  0.27, -0.55, 1.60, -55.0,  70.0),
    ("rgb_front_right", 0.27,  0.55, 1.60,  55.0,  70.0),
)

EXT_BEV_HW: Tuple[int, int] = (28, 18)
EXT_X_RANGE: Tuple[float, float] = (-36.0, 42.0)
EXT_Y_MAX: float = 24.0
EXT_HD_ZS: Tuple[float, ...] = (0.35, 0.90, 1.50)
EXT_COARSE_ZS: Tuple[float, ...] = (0.0, 0.85, 1.70)

EGO_NORM_SCALE_HD: Tuple[float, ...] = (
    1.0, 1.0, 1.0,
    10.0, 10.0,
    5.0, 5.0,
    1.0, 1.0, 1.0, 1.0,
    20.0, 20.0,
)


def xy_to_ext_bev_grid(
    xy: torch.Tensor,
    x_range: Tuple[float, float] = EXT_X_RANGE,
    y_max: float = EXT_Y_MAX,
) -> torch.Tensor:
    """Map ego-center math ``(x_fwd, y_lat)`` to ``grid_sample`` ``[-1, 1]`` ``(gx, gy)`` (``align_corners=False``)."""
    x_min, x_max = float(x_range[0]), float(x_range[1])
    ym = float(y_max)
    gy = ((x_max - xy[..., 0].float()) / (x_max - x_min)) * 2.0 - 1.0
    gx = ((ym - xy[..., 1].float()) / (2.0 * ym)) * 2.0 - 1.0
    return torch.stack([gx, gy], dim=-1)


def warp_ext_bev_to_current(
    bev_prev: torch.Tensor,
    rel_pose: torch.Tensor,
    x_range: Tuple[float, float] = EXT_X_RANGE,
    y_max: float = EXT_Y_MAX,
) -> torch.Tensor:
    """Exact SE(2) warp of past extended BEV map ``[B, D, H_g, W_g]`` into current ego frame."""
    B, _D, Hg, Wg = bev_prev.shape
    dev = bev_prev.device
    x_min, x_max = float(x_range[0]), float(x_range[1])
    ym = float(y_max)
    dx_c = (x_max - x_min) / Hg
    dy_c = (2.0 * ym) / Wg
    xs = torch.linspace(x_max - 0.5 * dx_c, x_min + 0.5 * dx_c, Hg, device=dev, dtype=torch.float32)
    ys = torch.linspace(ym - 0.5 * dy_c, -ym + 0.5 * dy_c, Wg, device=dev, dtype=torch.float32)
    x_cur, y_cur = torch.meshgrid(xs, ys, indexing="ij")

    rp = rel_pose.to(device=dev, dtype=torch.float32)
    dx = rp[:, 0].view(B, 1, 1)
    dy = rp[:, 1].view(B, 1, 1)
    c = torch.cos(rp[:, 2]).view(B, 1, 1)
    s = torch.sin(rp[:, 2]).view(B, 1, 1)

    x_prev = dx + c * x_cur.unsqueeze(0) - s * y_cur.unsqueeze(0)
    y_prev = dy + s * x_cur.unsqueeze(0) + c * y_cur.unsqueeze(0)
    grid = xy_to_ext_bev_grid(torch.stack([x_prev, y_prev], dim=-1), x_range=x_range, y_max=ym)
    warped = F.grid_sample(bev_prev.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return warped.to(bev_prev.dtype)


def build_vis_lr_perm(vis_mask: torch.Tensor) -> torch.Tensor:
    """Build exact involution index permutation ``[N_vis]`` mirroring visible BEV cells left-right."""
    vm = vis_mask.cpu()
    Hg, Wg = vm.shape
    idx_grid = torch.full((Hg, Wg), -1, dtype=torch.long)
    vis_flat = torch.nonzero(vm.reshape(-1), as_tuple=False).squeeze(-1)
    idx_grid.reshape(-1)[vis_flat] = torch.arange(len(vis_flat), dtype=torch.long)
    perm = idx_grid.flip(-1).reshape(-1)[vis_flat]
    if not bool((perm >= 0).all()):
        raise RuntimeError("Visible BEV mask is not left-right mirror symmetric")
    return perm


class GeoBEVPillarProjector(nn.Module):
    """Exact 3D-to-2D pinhole pillar super-sampler from full-res ``[B*4, H_p, W_p, C]`` -> ``[B, N_vis, C]``.

    Shared identically between offline cache extraction and online closed-loop CARLA inference.
    """

    def __init__(
        self,
        bev_hw: Tuple[int, int] = EXT_BEV_HW,
        x_range: Tuple[float, float] = EXT_X_RANGE,
        y_max: float = EXT_Y_MAX,
        zs: Tuple[float, ...] = EXT_HD_ZS,
        sub_grid: int = 2,
        img_wh: Tuple[float, float] = (1600.0, 900.0),
    ):
        super().__init__()
        Hg, Wg = int(bev_hw[0]), int(bev_hw[1])
        self.bev_hw = (Hg, Wg)
        self.x_range = (float(x_range[0]), float(x_range[1]))
        self.y_max = float(y_max)
        self.zs = tuple(float(z) for z in zs)
        self.sub_grid = int(sub_grid)

        x_min, x_max = self.x_range
        dx_c = (x_max - x_min) / Hg
        dy_c = (2.0 * self.y_max) / Wg
        xs = torch.linspace(x_max - 0.5 * dx_c, x_min + 0.5 * dx_c, Hg)
        ys = torch.linspace(self.y_max - 0.5 * dy_c, -self.y_max + 0.5 * dy_c, Wg)
        xg, yg = torch.meshgrid(xs, ys, indexing="ij")

        offs = [0.0] if sub_grid == 1 else torch.linspace(-0.5 + 0.5 / sub_grid, 0.5 - 0.5 / sub_grid, sub_grid).tolist()
        pts_x, pts_y, pts_z = [], [], []
        for ox in offs:
            for oy in offs:
                for z in self.zs:
                    pts_x.append(xg + ox * dx_c)
                    pts_y.append(yg + oy * dy_c)
                    pts_z.append(torch.full_like(xg, z))
        px = torch.stack(pts_x, dim=0)
        py_carla = -torch.stack(pts_y, dim=0)
        pz = torch.stack(pts_z, dim=0)
        P = px.shape[0]
        self.num_samples_per_cell = P

        W_img, H_img = float(img_wh[0]), float(img_wh[1])
        grids = torch.zeros(4, P, Hg, Wg, 2, dtype=torch.float32)
        valid = torch.zeros(4, P, Hg, Wg, dtype=torch.float32)
        for ci, (_nm, cx, cy, cz, cyaw_deg, fov) in enumerate(B2D_CAMS_SPEC):
            yaw = math.radians(cyaw_deg)
            c, s = math.cos(yaw), math.sin(yaw)
            fx = W_img / (2.0 * math.tan(math.radians(fov) / 2.0))
            dx, dy = px - cx, py_carla - cy
            xc = c * dx + s * dy
            yc = -s * dx + c * dy
            zc = pz - cz
            depth = xc.clamp(min=0.5)
            u = fx * (yc / depth) + W_img / 2.0
            v = fx * (-zc / depth) + H_img / 2.0
            vis = (xc > 0.5) & (u >= 0.0) & (u <= W_img - 1.0) & (v >= 0.0) & (v <= H_img - 1.0)
            grids[ci, ..., 0] = ((u / W_img) * 2.0 - 1.0).clamp(-1.5, 1.5)
            grids[ci, ..., 1] = ((v / H_img) * 2.0 - 1.0).clamp(-1.5, 1.5)
            valid[ci] = vis.float()

        vis_cell = valid.sum(dim=(0, 1)) > 0
        if not bool((vis_cell == vis_cell.flip(-1)).all()):
            raise RuntimeError("Projected visible BEV mask is not L-R mirror symmetric")
        vis_flat_idx = torch.nonzero(vis_cell.reshape(-1), as_tuple=False).squeeze(-1)
        self.num_vis = int(vis_flat_idx.numel())

        g_vis = grids.reshape(4, P, Hg * Wg, 2)[:, :, vis_flat_idx, :]
        v_vis = valid.reshape(4, P, Hg * Wg)[:, :, vis_flat_idx]
        w_sum = v_vis.sum(dim=(0, 1)).clamp_min(1.0)

        self.register_buffer("vis_mask", vis_cell, persistent=False)
        self.register_buffer("vis_flat_idx", vis_flat_idx, persistent=False)
        self.register_buffer("g_vis", g_vis, persistent=False)
        self.register_buffer("v_vis", v_vis, persistent=False)
        self.register_buffer("w_sum", w_sum, persistent=False)

    def forward(self, patch_norm: torch.Tensor) -> torch.Tensor:
        """Project full-res 4-view DINOv2 spatial patch features ``[B*4, H_p, W_p, C]`` -> ``[B, N_vis, C]``."""
        B4, Hp, Wp, C = patch_norm.shape
        B = B4 // 4
        P = self.num_samples_per_cell
        N_vis = self.num_vis
        feat = patch_norm.permute(0, 3, 1, 2).float()
        g = self.g_vis.to(device=feat.device, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1, -1, -1).reshape(B * 4, P, N_vis, 2)
        samp = F.grid_sample(feat, g, mode="bilinear", padding_mode="zeros", align_corners=False)
        samp = samp.view(B, 4, C, P, N_vis)
        v = self.v_vis.to(device=feat.device, dtype=torch.float32).view(1, 4, 1, P, N_vis)
        w = self.w_sum.to(device=feat.device, dtype=torch.float32).view(1, 1, N_vis)
        pooled = (samp * v).sum(dim=(1, 3)) / w
        return pooled.transpose(1, 2).to(dtype=patch_norm.dtype)

    def scatter_to_2d(self, vis_feats: torch.Tensor) -> torch.Tensor:
        B, _N_vis, C = vis_feats.shape
        Hg, Wg = self.bev_hw
        out = vis_feats.new_zeros((B, Hg * Wg, C))
        out[:, self.vis_flat_idx.to(vis_feats.device), :] = vis_feats
        return out.transpose(1, 2).reshape(B, C, Hg, Wg)


def build_ext_bev_projection(
    bev_hw: Tuple[int, int] = EXT_BEV_HW,
    x_range: Tuple[float, float] = EXT_X_RANGE,
    y_max: float = EXT_Y_MAX,
    zs_coarse: Tuple[float, ...] = EXT_COARSE_ZS,
    zs_hd: Tuple[float, ...] = EXT_HD_ZS,
    sub_grid: int = 2,
    W: float = 1600.0,
    H: float = 900.0,
):
    Hg, Wg = int(bev_hw[0]), int(bev_hw[1])
    x_min, x_max = float(x_range[0]), float(x_range[1])
    ym = float(y_max)
    dx_c = (x_max - x_min) / Hg
    dy_c = (2.0 * ym) / Wg
    xs = torch.linspace(x_max - 0.5 * dx_c, x_min + 0.5 * dx_c, Hg)
    ys = torch.linspace(ym - 0.5 * dy_c, -ym + 0.5 * dy_c, Wg)
    xg, yg = torch.meshgrid(xs, ys, indexing="ij")

    proj = GeoBEVPillarProjector(bev_hw=bev_hw, x_range=x_range, y_max=y_max, zs=zs_hd, sub_grid=sub_grid, img_wh=(W, H))

    K = len(zs_coarse)
    grids = torch.zeros(4, K, Hg, Wg, 2, dtype=torch.float32)
    valid = torch.zeros(4, K, Hg, Wg, dtype=torch.float32)
    py_c0 = -yg
    for ci, (_nm, cx, cy, cz, cyaw_deg, fov) in enumerate(B2D_CAMS_SPEC):
        yaw = math.radians(cyaw_deg)
        c, s = math.cos(yaw), math.sin(yaw)
        fx = W / (2.0 * math.tan(math.radians(fov) / 2.0))
        xc = c * (xg - cx) + s * (py_c0 - cy)
        yc = -s * (xg - cx) + c * (py_c0 - cy)
        for ki, z in enumerate(zs_coarse):
            zc = float(z) - cz
            u = fx * (yc / xc.clamp(min=0.5)) + W / 2.0
            v = fx * (-zc / xc.clamp(min=0.5)) + H / 2.0
            vis = (xc > 0.5) & (u >= 0.0) & (u <= W - 1.0) & (v >= 0.0) & (v <= H - 1.0)
            grids[ci, ki, ..., 0] = ((u / W) * 2.0 - 1.0).clamp(-1.5, 1.5)
            grids[ci, ki, ..., 1] = ((v / H) * 2.0 - 1.0).clamp(-1.5, 1.5)
            valid[ci, ki] = vis.float()

    bev_xy = torch.stack([xg / 42.0, yg / 24.0], dim=0)

    gy16, gx16 = torch.meshgrid(torch.linspace(-1.0, 1.0, 16), torch.linspace(-1.0, 1.0, 16), indexing="ij")
    Hb = float(HR_BEV_SIZE)
    x16 = ((Hb - 1.0 - HR_BEV_EV_TO_BOTTOM) - 0.5 * (gy16 + 1.0) * (Hb - 1.0)) / HR_BEV_PPM
    y16 = (0.5 * (Hb - 1.0) - 0.5 * (gx16 + 1.0) * (Hb - 1.0)) / HR_BEV_PPM
    hr16_grid = xy_to_ext_bev_grid(torch.stack([x16, y16], dim=-1), x_range=x_range, y_max=ym)

    return proj, grids, valid, bev_xy, hr16_grid


def _log_prob_to_logit(log_p: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    return torch.logit(log_p.exp().clamp(eps, 1.0 - eps))


def _gn_groups(channels: int, target: int = 8) -> int:
    for g in range(min(int(target), int(channels)), 0, -1):
        if channels % g == 0:
            return g
    return 1


class _BEVBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.15):
        super().__init__()
        gn = _gn_groups(dim, 8)
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(gn, dim),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(gn, dim),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.sa = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        x = x + self.conv(x)
        B, D, Hg, Wg = x.shape
        tok = x.flatten(2).transpose(1, 2)
        qkv = self.norm1(tok + pos)
        tok = tok + self.sa(qkv, qkv, qkv, need_weights=False)[0]
        tok = tok + self.ffn(self.norm2(tok))
        return tok.transpose(1, 2).reshape(B, D, Hg, Wg)


@dataclass
class GeoSTBEVConfig:
    arch: str = "geo_stbev_hd"
    version: int = 4
    bev_hw: Tuple[int, int] = EXT_BEV_HW
    x_range: Tuple[float, float] = EXT_X_RANGE
    y_max: float = EXT_Y_MAX
    zs_hd: Tuple[float, ...] = EXT_HD_ZS
    zs_coarse: Tuple[float, ...] = EXT_COARSE_ZS
    sub_grid: int = 2
    patch_pool_size: Tuple[int, int] = (6, 10)
    patch_dim: int = 384
    bev_dim: int = 128
    horizon_dim: int = 48
    num_frames: int = 3
    dropout: float = 0.15
    patch_noise_std: float = 0.05
    patch_token_dropout: float = 0.10
    use_coarse_patches: bool = True
    use_cross_attn_refine: bool = True
    # independent_safety and independent bypass Stage-1. Legacy solo keeps its EP/comfort.
    fusion_mode: Optional[str] = None
    fusion_weight: float = 0.50   # weight on GeoSTBEV logits for NC & TTC fusion

    def __post_init__(self) -> None:
        if self.version not in (4, 5, 6):
            raise ValueError(f"Unsupported GeoSTBEV version {self.version}")
        if self.fusion_mode is None:
            self.fusion_mode = "independent" if self.version >= 5 else "bl_sdac"
        if self.version >= 5 and self.fusion_mode != "independent":
            raise ValueError(f"V{self.version}-HD only supports independent scoring")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        for k in ("bev_hw", "x_range", "zs_hd", "zs_coarse", "patch_pool_size"):
            d[k] = list(d[k])
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "GeoSTBEVConfig":
        kw = dict(d)
        for k in ("bev_hw", "patch_pool_size"):
            if k in kw:
                kw[k] = tuple(int(x) for x in kw[k])
        for k in ("x_range", "zs_hd", "zs_coarse"):
            if k in kw:
                kw[k] = tuple(float(x) for x in kw[k])
        return cls(**kw)


class ProgressHead(nn.Module):
    """Predict one short-motion probability and one conditional distance for the entire scene."""

    def __init__(self, cfg: GeoSTBEVConfig):
        super().__init__()
        # The shared spatial attention sees ego-conditioned context. Preserve all eight time slots.
        self.attention = nn.Conv2d(cfg.bev_dim, 1, 1, bias=False)
        self.readout = nn.Sequential(
            nn.LayerNorm(cfg.bev_dim + 8 * cfg.horizon_dim + 13),
            nn.Linear(cfg.bev_dim + 8 * cfg.horizon_dim + 13, 128),
            nn.SiLU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(128, 2),
        )

    def forward(self, st_bev: torch.Tensor, fut_bev: torch.Tensor,
                ego_norm: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        attn = self.attention(st_bev).flatten(2).float().softmax(-1).transpose(1, 2)
        cur = torch.bmm(st_bev.flatten(2), attn.to(st_bev.dtype)).squeeze(-1)
        fut = torch.bmm(fut_bev.flatten(1, 2).flatten(2), attn.to(fut_bev.dtype)).squeeze(-1)
        raw = self.readout(torch.cat([cur, fut, ego_norm], dim=1)).float()
        # Conditional on long motion, the reference distance must exceed the label threshold.
        return raw[:, :1], EP_SHORT_METERS + 20.0 * F.softplus(raw[:, 1:])

    @staticmethod
    def project(candidates: torch.Tensor, target: torch.Tensor, short_logit: torch.Tensor,
                distance_m: torch.Tensor) -> torch.Tensor:
        """Expected EP under short/long motion, with no dependence on the other proposals."""
        target = target.float()
        direction = F.normalize(target, dim=-1, eps=1e-3)
        travel = (candidates[:, :, -1, :2].float() * direction[:, None]).sum(-1)
        long_ep = (travel / distance_m).clamp(0.0, 1.0)
        ep = torch.lerp(long_ep, torch.ones_like(long_ep), short_logit.sigmoid())
        return torch.where(target.norm(dim=1, keepdim=True) > 1e-3, ep, torch.ones_like(ep))


class TrajectoryValueDecoder(nn.Module):
    """One temporal decoder per proposal. No interaction across proposals or teacher inputs."""

    def __init__(self, step_dim: int, dropout: float):
        super().__init__()
        # Two footprint queries per knot: actual pose and the 0.5 s TTC look-ahead.
        self.project = nn.Sequential(nn.LayerNorm(step_dim), nn.Linear(step_dim, 64), nn.GELU())
        self.condition = nn.Linear(128 + 13 + 2, 128)
        self.norm = nn.LayerNorm(128)
        self.attention = nn.MultiheadAttention(128, 4, dropout=dropout, batch_first=True)
        self.readout = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 128), nn.GELU(), nn.Dropout(dropout))
        self.value = nn.Linear(128, 4)

    def forward(self, samples, ahead, poses, ego_norm):
        b, m, steps = samples.shape[:3]
        # Along/across the online 20 m navigation target. A missing target gives zeros.
        axis = F.normalize(ego_norm[:, 11:13].float(), dim=-1, eps=1e-4)
        side = torch.stack((-axis[:, 1], axis[:, 0]), dim=-1)
        xy = poses[..., :2].float() / 20.0
        nav = torch.stack([(xy * v[:, None, None]).sum(-1) for v in (axis, side)], dim=-1)
        state = ego_norm[:, None, None].expand(-1, m, steps, -1)
        x = torch.cat((self.project(samples), self.project(ahead), state, nav), dim=-1)
        x = self.condition(x).reshape(b * m, steps, 128)
        h = self.norm(x)
        x = x + self.attention(h, h, h, need_weights=False)[0]
        features = self.readout(x.mean(dim=1)).reshape(b, m, 128)
        return self.value(features).float(), features


class GeoSTBEVHDScorer(nn.Module):
    """V4 safety, V5 joint progress, or V6 conditional trajectory value."""

    def __init__(self, config: Optional[GeoSTBEVConfig] = None):
        super().__init__()
        self.config = config or GeoSTBEVConfig()
        cfg = self.config
        self.bev_hw = tuple(cfg.bev_hw)
        self.x_range = tuple(cfg.x_range)
        self.y_max = float(cfg.y_max)
        self.bev_dim = int(cfg.bev_dim)
        self.horizon_dim = int(cfg.horizon_dim)
        self.use_coarse_patches = bool(cfg.use_coarse_patches)
        self.use_cross_attn_refine = bool(cfg.use_cross_attn_refine and cfg.use_coarse_patches)

        geo_proj, grids, valid, bev_xy, hr16_grid = build_ext_bev_projection(
            bev_hw=self.bev_hw,
            x_range=self.x_range,
            y_max=self.y_max,
            zs_coarse=cfg.zs_coarse,
            zs_hd=cfg.zs_hd,
            sub_grid=cfg.sub_grid,
        )
        self.geo_projector = geo_proj
        self.num_vis = int(geo_proj.num_vis)
        self.register_buffer("vis_hd", geo_proj.vis_mask.clone(), persistent=False)
        self.register_buffer("vis_flat_idx", geo_proj.vis_flat_idx.clone(), persistent=False)
        self.register_buffer("proj_grids", grids, persistent=False)
        self.register_buffer("proj_valid", valid, persistent=False)
        self.register_buffer("bev_xy", bev_xy, persistent=False)
        self.register_buffer("hr16_grid", hr16_grid, persistent=False)
        self.register_buffer("ego_scale", torch.tensor(EGO_NORM_SCALE_HD, dtype=torch.float32), persistent=False)

        # Full-resolution 48x82 geometric BEV pillar stream
        hd_dim = 128
        self.hd_in = nn.Sequential(nn.LayerNorm(cfg.patch_dim), nn.Linear(cfg.patch_dim, hd_dim), nn.GELU())
        in_ch = hd_dim + 1 + 2

        if self.use_coarse_patches:
            lift_dim = 48
            self.patch_in: Optional[nn.Module] = nn.Sequential(
                nn.LayerNorm(cfg.patch_dim), nn.Linear(cfg.patch_dim, lift_dim), nn.GELU()
            )
            in_ch += len(cfg.zs_coarse) * lift_dim + len(cfg.zs_coarse)
        else:
            self.patch_in = None

        gn = _gn_groups(self.bev_dim, 8)
        self.pillar_fuse = nn.Sequential(
            nn.Conv2d(in_ch, self.bev_dim, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.bev_dim),
            nn.SiLU(inplace=True),
            nn.Conv2d(self.bev_dim, self.bev_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(gn, self.bev_dim),
            nn.SiLU(inplace=True),
        )
        self.ego_proj = nn.Sequential(
            nn.Linear(13, self.bev_dim), nn.LayerNorm(self.bev_dim), nn.SiLU(), nn.Linear(self.bev_dim, self.bev_dim)
        )
        self.bev_pos_proj = nn.Linear(2, self.bev_dim)

        if self.use_cross_attn_refine:
            n_tok = 4 * int(cfg.patch_pool_size[0]) * int(cfg.patch_pool_size[1])
            self.kv_proj: Optional[nn.Module] = nn.Linear(48, self.bev_dim)
            self.patch_pos: Optional[nn.Parameter] = nn.Parameter(torch.randn(1, n_tok, self.bev_dim) * 0.02)
            self.ca_q_norm: Optional[nn.Module] = nn.LayerNorm(self.bev_dim)
            self.ca_kv_norm: Optional[nn.Module] = nn.LayerNorm(self.bev_dim)
            self.ca: Optional[nn.Module] = nn.MultiheadAttention(self.bev_dim, 4, dropout=cfg.dropout, batch_first=True)
            self.ca_ffn_norm: Optional[nn.Module] = nn.LayerNorm(self.bev_dim)
            self.ca_ffn: Optional[nn.Module] = nn.Sequential(
                nn.Linear(self.bev_dim, self.bev_dim * 2),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(self.bev_dim * 2, self.bev_dim),
                nn.Dropout(cfg.dropout),
            )
        else:
            self.kv_proj = None
            self.patch_pos = None
            self.ca_q_norm = None
            self.ca_kv_norm = None
            self.ca = None
            self.ca_ffn_norm = None
            self.ca_ffn = None

        self.temporal_reduce = nn.Sequential(
            nn.Conv2d(self.bev_dim * int(cfg.num_frames), self.bev_dim, kernel_size=1, bias=False),
            nn.GroupNorm(gn, self.bev_dim),
            nn.SiLU(inplace=True),
        )
        self.bev_block1 = _BEVBlock(self.bev_dim, heads=4, dropout=cfg.dropout)
        self.bev_block2 = _BEVBlock(self.bev_dim, heads=4, dropout=cfg.dropout)

        gn_h = 8 * _gn_groups(self.horizon_dim, 4)
        self.fut_bev_proj = nn.Sequential(
            nn.Conv2d(self.bev_dim, 8 * self.horizon_dim, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(gn_h, 8 * self.horizon_dim),
            nn.SiLU(inplace=True),
            nn.Dropout2d(cfg.dropout),
            nn.Conv2d(8 * self.horizon_dim, 8 * self.horizon_dim, kernel_size=3, padding=1, groups=8, bias=False),
            nn.GroupNorm(gn_h, 8 * self.horizon_dim),
            nn.SiLU(inplace=True),
        )

        self.step_embed = nn.Embedding(8, 16)
        step_in = 3 * self.horizon_dim + self.bev_dim + 16 + 4
        self.value_decoder = None
        self.aux_consequence = None
        self.aux_teacher_occ = None
        if cfg.version == 6:
            self.value_decoder = TrajectoryValueDecoder(step_in, cfg.dropout)
            # Identical parameterization in all four V6 arms, stripped at deployment.
            self.aux_consequence = nn.Linear(128, 6)
            self.aux_teacher_occ = nn.Sequential(nn.Conv2d(self.horizon_dim, 4, 1), nn.PixelShuffle(2))
        else:
            self.step_hazard_head = nn.Sequential(
                nn.LayerNorm(step_in),
                nn.Linear(step_in, 128),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            nn.init.constant_(self.step_hazard_head[-1].bias, -3.5)

            self.nc_temp = nn.Parameter(torch.tensor(1.0))
            self.nc_bias = nn.Parameter(torch.tensor(0.0))
            self.ttc_temp = nn.Parameter(torch.tensor(1.0))
            self.ttc_bias = nn.Parameter(torch.tensor(0.0))

            self.dac_step_head = nn.Sequential(
                nn.LayerNorm(self.bev_dim),
                nn.Linear(self.bev_dim, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            nn.init.constant_(self.dac_step_head[-1].bias, 3.0)

        # Training-only auxiliary heads (stripped at inference)
        self.aux_bev_f16: Optional[nn.Module] = nn.Conv2d(self.bev_dim, 192, kernel_size=1)
        self.aux_occ_cur: Optional[nn.Module] = nn.Sequential(nn.Conv2d(self.bev_dim, 4, kernel_size=1), nn.PixelShuffle(2))
        self.aux_occ_fut: Optional[nn.Module] = nn.Sequential(nn.Conv2d(self.horizon_dim, 4, kernel_size=1), nn.PixelShuffle(2))
        self.aux_vel: Optional[nn.Module] = nn.Sequential(nn.Conv2d(self.bev_dim, 2 * 4, kernel_size=1), nn.PixelShuffle(2))
        self.aux_drivable: Optional[nn.Module] = nn.Sequential(nn.Conv2d(self.bev_dim, 4, kernel_size=1), nn.PixelShuffle(2))
        self.ep_head = ProgressHead(cfg) if cfg.version == 5 else None

    @property
    def patch_pool_size(self) -> Optional[Tuple[int, int]]:
        return tuple(self.config.patch_pool_size) if self.use_coarse_patches else None

    @property
    def num_frames(self) -> int:
        return int(self.config.num_frames)

    @property
    def independent_scoring(self) -> bool:
        return self.config.fusion_mode in ("independent_safety", "independent")

    def strip_training_heads(self) -> None:
        self.aux_consequence = None
        self.aux_teacher_occ = None
        self.aux_bev_f16 = None
        self.aux_occ_cur = None
        self.aux_occ_fut = None
        self.aux_vel = None
        self.aux_drivable = None

    def _regularize(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        if float(self.config.patch_noise_std) > 0.0:
            x = x + torch.randn_like(x) * float(self.config.patch_noise_std)
        if float(self.config.patch_token_dropout) > 0.0:
            keep = F.dropout(
                torch.ones((x.shape[0], x.shape[1], 1), device=x.device, dtype=x.dtype),
                p=float(self.config.patch_token_dropout),
                training=True,
            )
            x = x * keep
        return x

    def encode_frame(
        self,
        geo_bev_vis: torch.Tensor,
        ego: torch.Tensor,
        patches: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode one frame from full-res ``geo_bev_vis [B, N_vis, 384]`` (+ optional coarse patches)."""
        B = geo_bev_vis.shape[0]
        Hg, Wg = self.bev_hw
        ego_2d = ego[:, -1] if ego.ndim == 3 else ego

        hd_tok = self.hd_in(self._regularize(geo_bev_vis.float()))
        C_hd = hd_tok.shape[-1]
        hd_2d = hd_tok.new_zeros((B, Hg * Wg, C_hd))
        hd_2d[:, self.vis_flat_idx, :] = hd_tok
        hd_2d = hd_2d.transpose(1, 2).reshape(B, C_hd, Hg, Wg)
        vis_hd = self.vis_hd.to(dtype=hd_2d.dtype).view(1, 1, Hg, Wg).expand(B, -1, -1, -1)
        xy = self.bev_xy.to(dtype=hd_2d.dtype).unsqueeze(0).expand(B, -1, -1, -1)
        parts = [hd_2d, vis_hd, xy]

        feat_tok = None
        if self.use_coarse_patches:
            if patches is None or self.patch_in is None:
                raise ValueError("GeoSTBEVHDScorer(use_coarse_patches=True) requires pooled patches")
            ph, pw = self.config.patch_pool_size
            K = len(self.config.zs_coarse)
            feat_tok = self.patch_in(self._regularize(patches.float()))
            C_l = feat_tok.shape[-1]
            feat_2d = feat_tok.view(B, 4, ph, pw, C_l).permute(0, 1, 4, 2, 3).reshape(B * 4, C_l, ph, pw)
            g = self.proj_grids.to(device=feat_2d.device, dtype=feat_2d.dtype)
            g_exp = g.unsqueeze(0).expand(B, -1, -1, -1, -1, -1).reshape(B * 4, K * Hg, Wg, 2)
            samp = F.grid_sample(feat_2d, g_exp, mode="bilinear", padding_mode="zeros", align_corners=False)
            samp = samp.view(B, 4, C_l, K, Hg, Wg)
            vis = self.proj_valid.to(device=feat_2d.device, dtype=feat_2d.dtype)
            vis_sum = vis.sum(dim=0).clamp_min(1.0)
            pillar = (samp * vis.view(1, 4, 1, K, Hg, Wg)).sum(dim=1) / vis_sum.view(1, 1, K, Hg, Wg)
            pillar = pillar.reshape(B, C_l * K, Hg, Wg)
            vis_any = (vis.sum(dim=0) > 0).to(dtype=hd_2d.dtype).unsqueeze(0).expand(B, -1, -1, -1)
            parts.extend([pillar.to(dtype=hd_2d.dtype), vis_any])

        bev = self.pillar_fuse(torch.cat(parts, dim=1))
        ego_norm = (ego_2d.float() / self.ego_scale.to(device=ego_2d.device)).clamp(-5.0, 5.0)
        bev = bev + self.ego_proj(ego_norm).to(dtype=bev.dtype)[:, :, None, None]

        if self.use_cross_attn_refine and feat_tok is not None:
            assert (
                self.kv_proj is not None
                and self.patch_pos is not None
                and self.ca_q_norm is not None
                and self.ca_kv_norm is not None
                and self.ca is not None
                and self.ca_ffn_norm is not None
                and self.ca_ffn is not None
            )
            kv = self.kv_proj(feat_tok) + self.patch_pos.to(dtype=feat_tok.dtype)
            pos = self.bev_pos_proj(self.bev_xy.flatten(1).T.to(dtype=bev.dtype)).unsqueeze(0)
            q = bev.flatten(2).transpose(1, 2)
            q = q + self.ca(self.ca_q_norm(q + pos), self.ca_kv_norm(kv), kv, need_weights=False)[0]
            q = q + self.ca_ffn(self.ca_ffn_norm(q))
            bev = q.transpose(1, 2).reshape(B, self.bev_dim, Hg, Wg)
        return bev

    def _sample_footprint(self, st_bev: torch.Tensor, fut_bev: torch.Tensor, poses: torch.Tensor) -> torch.Tensor:
        B, M, S, _ = poses.shape
        Hg, Wg = self.bev_hw
        pf = poses.float()
        ey = pf[..., 2]
        cy, sy = torch.cos(ey), torch.sin(ey)
        fwd_vec = torch.stack([cy, sy], dim=-1)
        ec = pf[..., :2] + EGO_R2C * fwd_vec

        offsets = pf.new_tensor([-1.4, 0.0, 1.4]).view(1, 1, 1, 3, 1)
        pts3 = ec.unsqueeze(3) + offsets * fwd_vec.unsqueeze(3)
        g3 = xy_to_ext_bev_grid(pts3, x_range=self.x_range, y_max=self.y_max)

        D_h = fut_bev.shape[2]
        fb_flat = fut_bev.float().reshape(B * S, D_h, Hg, Wg)
        g_flat = g3.permute(0, 2, 1, 3, 4).reshape(B * S, M, 3, 2)
        samp_fut = F.grid_sample(
            fb_flat, g_flat, mode="bilinear", padding_mode="zeros", align_corners=False
        ).view(B, S, D_h, M, 3).permute(0, 3, 1, 4, 2).reshape(B, M, S, 3 * D_h)

        g_c = g3[:, :, :, 1, :]
        samp_st = F.grid_sample(
            st_bev.float(), g_c, mode="bilinear", padding_mode="zeros", align_corners=False
        ).permute(0, 2, 3, 1)

        prev_xy = torch.cat([pf.new_zeros(B, M, 1, 2), pf[:, :, :-1, :2]], dim=2)
        step_disp = (pf[..., :2] - prev_xy).norm(dim=-1) / 10.0
        t_norm = torch.linspace(0.125, 1.0, S, device=pf.device).view(1, 1, S).expand(B, M, S)
        kin = torch.stack([cy, sy, step_disp, t_norm], dim=-1)
        s_emb = self.step_embed.weight.float().view(1, 1, S, -1).expand(B, M, S, -1)

        feat = torch.cat([samp_fut, samp_st, s_emb, kin], dim=-1)
        return feat.to(dtype=st_bev.dtype)

    def _eval_step_hazards(self, st_bev, fut_bev, poses):
        return self.step_hazard_head(self._sample_footprint(st_bev, fut_bev, poses)).squeeze(-1).float()

    def _conditional_value(self, st_bev, fut_bev, poses, ego, return_aux):
        pf = poses.float()
        ahead = torch.cat((pf[:, :, 1:], pf[:, :, -1:]), dim=2)
        logits, features = self.value_decoder(
            self._sample_footprint(st_bev, fut_bev, pf),
            self._sample_footprint(st_bev, fut_bev, ahead),
            pf, (ego.float() / self.ego_scale).clamp(-5, 5),
        )
        yaw = pf[..., 2]
        center = pf[..., :2] + EGO_R2C * torch.stack((yaw.cos(), yaw.sin()), dim=-1)
        comfort = trajectory_comfort(center, yaw)
        probs = torch.cat((logits.sigmoid(), comfort.unsqueeze(-1)), dim=-1)
        out = dict(conditional_logits=logits, safety_logits=logits[..., :3], phys_probs=probs,
                   expected_value=composite_physical_score(probs))
        if return_aux and self.aux_consequence is not None:
            out["teacher_consequence_logits"] = self.aux_consequence(features).float()
        if return_aux and self.aux_teacher_occ is not None:
            occ = self.aux_teacher_occ(fut_bev.flatten(0, 1))
            out["teacher_occ_logits"] = occ.unflatten(0, fut_bev.shape[:2]).squeeze(2).float()
        return out

    def fuse_with_stage1(
        self,
        safety_logits: torch.Tensor,
        base_logits: torch.Tensor,
        *,
        fusion_mode: Optional[str] = None,
        fusion_weight: Optional[float] = None,
    ) -> torch.Tensor:
        """Clean non-leaking inference fusion between standalone GeoSTBEV safety logits and frozen Stage-1."""
        if self.independent_scoring:
            raise ValueError("Independent scorer cannot fuse with Stage-1 scores")
        mode = self.config.fusion_mode if fusion_mode is None else str(fusion_mode)
        w = float(self.config.fusion_weight if fusion_weight is None else fusion_weight)
        bl = base_logits.float()
        sl = safety_logits.float()
        out = bl.clone()
        if mode == "solo":
            out[..., :3] = sl
        elif mode == "bl50":
            out[..., :3] = (1.0 - w) * bl[..., :3] + w * sl
        elif mode == "bl_sdac":
            out[..., 0] = (1.0 - w) * bl[..., 0] + w * sl[..., 0]
            out[..., 1] = sl[..., 1]
            out[..., 2] = (1.0 - w) * bl[..., 2] + w * sl[..., 2]
        else:
            raise ValueError(f"Unknown fusion_mode: {mode}")
        return out

    def score_from_bev_history(
        self,
        bev_hist: torch.Tensor,
        rel_poses: torch.Tensor,
        candidates: torch.Tensor,
        base_logits: Optional[torch.Tensor] = None,
        *,
        ego: Optional[torch.Tensor] = None,
        return_aux: bool = False,
        future_ablation: str = "none",
    ) -> Dict[str, torch.Tensor]:
        """Fast online/offline scoring directly from a ``[B, T, D, 28, 18]`` BEV history queue."""
        if self.independent_scoring:
            if base_logits is not None:
                raise ValueError("Independent scorer does not accept base_logits")
            if self.config.fusion_mode == "independent" and (ego is None or ego.shape != (bev_hist.shape[0], 13)):
                raise ValueError("Independent scorer requires current ego [B, 13]")
        B, T = bev_hist.shape[:2]
        Hg, Wg = self.bev_hw
        if T != int(self.config.num_frames):
            raise ValueError(f"Expected {self.config.num_frames} BEV frames, got {T}")
        cur_bev = bev_hist[:, -1]
        aligned = [cur_bev]
        for k in range(T - 2, -1, -1):
            aligned.append(
                warp_ext_bev_to_current(bev_hist[:, k], rel_poses[:, k], x_range=self.x_range, y_max=self.y_max)
            )
        st_bev = cur_bev + self.temporal_reduce(torch.cat(aligned, dim=1))

        pos = self.bev_pos_proj(self.bev_xy.flatten(1).T.to(dtype=st_bev.dtype)).unsqueeze(0)
        st_bev = self.bev_block1(st_bev, pos)
        st_bev = self.bev_block2(st_bev, pos)

        fut_bev = self.fut_bev_proj(st_bev).view(B, 8, self.horizon_dim, Hg, Wg)

        if future_ablation != "none":
            if self.training or self.value_decoder is None:
                raise ValueError("Future ablations require V6 in eval mode")
            if future_ablation == "freeze":
                fut_bev = fut_bev[:, :1].expand_as(fut_bev)
            elif future_ablation == "shuffle":
                # Fixed derangement for comparable paired evaluations across batches and devices.
                fut_bev = fut_bev[:, [4, 6, 0, 5, 2, 7, 1, 3]]
            else:
                raise ValueError(f"Unknown future ablation: {future_ablation}")

        if self.value_decoder is not None:
            out = self._conditional_value(st_bev, fut_bev, candidates, ego, return_aux)
        else:
            out = self._legacy_scores(st_bev, fut_bev, candidates, ego, base_logits)

        if return_aux:
            if self.aux_bev_f16 is not None:
                g16 = self.hr16_grid.to(device=st_bev.device, dtype=torch.float32).unsqueeze(0).expand(B, -1, -1, -1)
                st_hr16 = F.grid_sample(st_bev.float(), g16, mode="bilinear", padding_mode="zeros", align_corners=False)
                out["pred_bev_f16"] = self.aux_bev_f16(st_hr16.to(dtype=st_bev.dtype)).float()
            if self.aux_occ_cur is not None and self.aux_occ_fut is not None:
                occ_cur = self.aux_occ_cur(st_bev).float()
                occ_fut = self.aux_occ_fut(fut_bev.reshape(B * 8, self.horizon_dim, Hg, Wg)).float().view(B, 8, 2 * Hg, 2 * Wg)
                out["pred_occ"] = torch.cat([occ_cur, occ_fut], dim=1)
            if self.aux_vel is not None:
                out["pred_vel"] = self.aux_vel(st_bev).float()
            if self.aux_drivable is not None:
                out["pred_drivable"] = self.aux_drivable(st_bev).float().squeeze(1)
        return out

    def _legacy_scores(self, st_bev, fut_bev, candidates, ego, base_logits):
        z_nc_step = self._eval_step_hazards(st_bev, fut_bev, candidates)
        logit_nc = self.nc_temp * _log_prob_to_logit(F.logsigmoid(-z_nc_step).sum(dim=-1)) + self.nc_bias

        cand_ttc = torch.cat([candidates[:, :, 1:], candidates[:, :, -1:]], dim=2)
        z_ttc_step = self._eval_step_hazards(st_bev, fut_bev, cand_ttc)
        logit_ttc = self.ttc_temp * _log_prob_to_logit(F.logsigmoid(-z_ttc_step).sum(dim=-1)) + self.ttc_bias

        pf = candidates.float()
        ey = pf[..., 2]
        ec = pf[..., :2] + EGO_R2C * torch.stack([torch.cos(ey), torch.sin(ey)], dim=-1)
        g_c = xy_to_ext_bev_grid(ec, x_range=self.x_range, y_max=self.y_max)
        samp_dac = F.grid_sample(
            st_bev.float(), g_c, mode="bilinear", padding_mode="zeros", align_corners=False
        ).permute(0, 2, 3, 1)
        z_dac_step = self.dac_step_head(samp_dac.to(dtype=st_bev.dtype)).squeeze(-1).float()
        p_dac = torch.sigmoid(z_dac_step).mean(dim=-1).clamp(1e-5, 1.0 - 1e-5)
        logit_dac = torch.logit(p_dac)

        safety_logits = torch.stack([logit_nc, logit_dac, logit_ttc], dim=-1)
        out: Dict[str, torch.Tensor] = {
            "safety_logits": safety_logits,
            "z_nc_step": z_nc_step,
            "z_ttc_step": z_ttc_step,
            "z_dac_step": z_dac_step,
        }
        if self.config.fusion_mode == "independent_safety":
            # Neutralize both untrained channels in the unchanged physical composite.
            # Only NC, DAC and TTC vary among proposals. Ones are not predicted values.
            neutral = torch.ones_like(safety_logits[..., :2])
            out["phys_probs"] = torch.cat([safety_logits.sigmoid(), neutral], dim=-1)
        elif self.independent_scoring:
            if self.ep_head is not None:
                ego_norm = (ego.float() / self.ego_scale).clamp(-5.0, 5.0)
                short_logit, distance_m = self.ep_head(st_bev, fut_bev, ego_norm)
                ep = self.ep_head.project(pf, ego[:, 11:13], short_logit, distance_m)
                out.update(ep_short_logit=short_logit, ep_distance_m=distance_m, ep=ep)
            else:
                ep = navigation_progress(pf, ego)
            comfort = trajectory_comfort(ec, ey)
            out["phys_probs"] = torch.cat([safety_logits.sigmoid(), ep[..., None], comfort[..., None]], dim=-1)
        elif base_logits is not None:
            out["phys_logits"] = self.fuse_with_stage1(safety_logits, base_logits)

        return out

    def forward(
        self,
        geo_bev_hist: torch.Tensor,
        ego_hist: torch.Tensor,
        rel_poses: torch.Tensor,
        candidates: torch.Tensor,
        base_logits: Optional[torch.Tensor] = None,
        *,
        patches_hist: Optional[torch.Tensor] = None,
        return_aux: bool = False,
        future_ablation: str = "none",
    ) -> Dict[str, torch.Tensor]:
        B, T = geo_bev_hist.shape[:2]
        flat_p = patches_hist.reshape(B * T, *patches_hist.shape[2:]) if patches_hist is not None else None
        flat_bev = self.encode_frame(
            geo_bev_hist.reshape(B * T, *geo_bev_hist.shape[2:]),
            ego_hist.reshape(B * T, *ego_hist.shape[2:]),
            patches=flat_p,
        )
        bev_hist = flat_bev.reshape(B, T, *flat_bev.shape[1:])
        return self.score_from_bev_history(
            bev_hist, rel_poses, candidates, base_logits, ego=ego_hist[:, -1], return_aux=return_aux,
            future_ablation=future_ablation,
        )
