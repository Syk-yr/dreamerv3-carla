"""Minimal HR-v3 distilled spatio-temporal BEV scorer on top of a frozen Stage-1 planner.

Design invariants (Phase 1 v2):
  1. Stage-1 FourViewEncoder + DinoDriftHead stay 100% frozen (bit-exact same 20 candidate
     trajectories between un-distilled and distilled scorer).
  2. Reads already-computed 4-view DINOv2 dense spatial patch tokens pooled to ``(6, 10)``
     per view (240 tokens) concatenated with Stage-1's full-resolution 64 register scene
     tokens (304 visual tokens/frame, zero extra DINOv2 backbone compute).
  3. Lifts each frame independently to a ``16x16`` metric BEV map via 1-layer Cross-Attention,
     warps the previous 2 frames (``t-1.0s, t-0.5s``) into the current ego frame using exact
     SE(2) ego odometry, refines locally with a 2-conv block, and applies 1-layer ``16x16``
     BEV Self-Attention for full ``50.8m`` global intersection receptive field.
  4. Predicts 4 time-aligned future BEV feature maps (``0.5-1s, 1.5-2s, 2.5-3s, 3.5-4s``,
     directly supervised by matching ``+1..+4s`` occupancy) and samples each candidate pose
     from its matching horizon BEV map, emitting a zero-initialized, smoothly bounded residual
     strictly on safety channels ``(NC, DAC, TTC)`` while locking ``EP`` and ``Comfort``
     identically to frozen Stage-1 (exact Stage-1 parity at step 0; zero DAC_rc leakage,
     zero HR-v3 Comfort contamination, zero ranking-loss calibration drift).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from agent.dino_drift_hr.config import HR_BEV_EV_TO_BOTTOM, HR_BEV_PPM, HR_BEV_SIZE
from agent.dino_drift_hr.physical_metrics import EGO_R2C, PHYS_METRIC_NAMES
from agent.dino_drift_hr.planner.head import DEFAULT_XY_NORM_BOUNDS, normalize_xy

EGO_NORM_SCALE: Tuple[float, ...] = (
    1.0, 1.0, 1.0,       # local pose (zeros)
    10.0, 10.0,          # vx, vy
    5.0, 5.0,            # ax, ay
    1.0, 1.0, 1.0, 1.0,  # command onehot
    20.0, 20.0,          # 20m target point
)


def wrap_angle_rad(angle: float) -> float:
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def relative_pose_2d(
    prev_pose: Union[np.ndarray, Tuple[float, float, float]],
    cur_pose: Union[np.ndarray, Tuple[float, float, float]],
) -> np.ndarray:
    """Express ``cur_pose`` in ``prev_pose``'s math frame: ``(dx, dy, dyaw)``.

    Matches Bench2Drive ``sidecar_route_tp.npz["fut"][prev, 0]`` to floating-point precision.
    """
    xp, yp, thp = float(prev_pose[0]), float(prev_pose[1]), float(prev_pose[2])
    xc, yc, thc = float(cur_pose[0]), float(cur_pose[1]), float(cur_pose[2])
    c, s = math.cos(thp), math.sin(thp)
    dx_w, dy_w = xc - xp, yc - yp
    dx = c * dx_w + s * dy_w
    dy = -s * dx_w + c * dy_w
    dyaw = wrap_angle_rad(thc - thp)
    return np.array([dx, dy, dyaw], dtype=np.float32)


def compose_se2(
    t1: Union[np.ndarray, torch.Tensor],
    t2: Union[np.ndarray, torch.Tensor],
) -> Union[np.ndarray, torch.Tensor]:
    """Compose two planar SE(2) relative transforms ``t1 (A->B)`` and ``t2 (B->C)`` -> ``(A->C)``."""
    if isinstance(t1, torch.Tensor):
        t2_t = t2.to(device=t1.device, dtype=t1.dtype)
        c1, s1 = torch.cos(t1[..., 2]), torch.sin(t1[..., 2])
        dx = t1[..., 0] + c1 * t2_t[..., 0] - s1 * t2_t[..., 1]
        dy = t1[..., 1] + s1 * t2_t[..., 0] + c1 * t2_t[..., 1]
        dyaw = torch.atan2(torch.sin(t1[..., 2] + t2_t[..., 2]), torch.cos(t1[..., 2] + t2_t[..., 2]))
        return torch.stack([dx, dy, dyaw], dim=-1)
    a1 = np.asarray(t1, dtype=np.float64)
    a2 = np.asarray(t2, dtype=np.float64)
    c1, s1 = np.cos(a1[..., 2]), np.sin(a1[..., 2])
    dx = a1[..., 0] + c1 * a2[..., 0] - s1 * a2[..., 1]
    dy = a1[..., 1] + s1 * a2[..., 0] + c1 * a2[..., 1]
    dyaw = (a1[..., 2] + a2[..., 2] + math.pi) % (2.0 * math.pi) - math.pi
    return np.stack([dx, dy, dyaw], axis=-1).astype(np.float32)


def probs_to_safe_logits(probs: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Invert probabilities to numerically safe finite logits."""
    return torch.logit(probs.float().clamp(float(eps), 1.0 - float(eps)))


def xy_to_bev_grid(
    xy: torch.Tensor,
    *,
    bev_size: int = HR_BEV_SIZE,
    ppm: float = HR_BEV_PPM,
    ev_to_bottom: int = HR_BEV_EV_TO_BOTTOM,
) -> torch.Tensor:
    """Map ego-frame metric ``(x_fwd, y_lat)`` to ``grid_sample`` ``[-1, 1]`` ``(gx, gy)`` (align_corners=True).

    Exact match to ``HRv3ScorerHeadV2._poses_to_norm_grid`` and ``BEVResNetEncoder``.
    """
    H = float(bev_size)
    row = (H - 1.0 - float(ev_to_bottom)) - xy[..., 0].float() * float(ppm)
    col = 0.5 * (H - 1.0) - xy[..., 1].float() * float(ppm)
    gx = (col / (H - 1.0)) * 2.0 - 1.0
    gy = (row / (H - 1.0)) * 2.0 - 1.0
    return torch.stack([gx, gy], dim=-1)


def poses_to_bev_grid(
    poses: torch.Tensor,
    *,
    bev_size: int = HR_BEV_SIZE,
    ppm: float = HR_BEV_PPM,
    ev_to_bottom: int = HR_BEV_EV_TO_BOTTOM,
) -> torch.Tensor:
    """Map rear-axle candidate poses ``[..., 3]`` to ego-center BEV ``grid_sample`` coords ``[..., 2]``."""
    pf = poses.float()
    ey = pf[..., 2]
    ec = pf[..., :2] + EGO_R2C * torch.stack([torch.cos(ey), torch.sin(ey)], dim=-1)
    return xy_to_bev_grid(ec, bev_size=bev_size, ppm=ppm, ev_to_bottom=ev_to_bottom)


def warp_bev_to_current(
    bev_prev: torch.Tensor,
    rel_pose: torch.Tensor,
    *,
    bev_size: int = HR_BEV_SIZE,
    ppm: float = HR_BEV_PPM,
    ev_to_bottom: int = HR_BEV_EV_TO_BOTTOM,
) -> torch.Tensor:
    """Warp a past metric BEV map ``bev_prev [B, D, G, G]`` into the current ego frame.

    ``rel_pose [B, 3] = (dx, dy, dyaw)`` gives the current ego pose expressed in the past ego's
    math frame (``+x`` forward, ``+y`` left, ``+yaw`` CCW). For every cell ``(x_cur, y_cur)`` in
    the current BEV grid, its coordinates in the past frame are::

        x_prev = dx + cos(dyaw) * x_cur - sin(dyaw) * y_cur
        y_prev = dy + sin(dyaw) * x_cur + cos(dyaw) * y_cur

    Static obstacles align pixel-for-pixel across time; moving agents exhibit a sharp displacement.
    """
    B, _D, Gh, Gw = bev_prev.shape
    dev = bev_prev.device
    H = float(bev_size)

    gy_1d = torch.linspace(-1.0, 1.0, Gh, device=dev, dtype=torch.float32)
    gx_1d = torch.linspace(-1.0, 1.0, Gw, device=dev, dtype=torch.float32)
    gy_grid, gx_grid = torch.meshgrid(gy_1d, gx_1d, indexing="ij")  # [Gh, Gw]

    # Exact inverse of xy_to_bev_grid
    row_cur = 0.5 * (gy_grid + 1.0) * (H - 1.0)
    col_cur = 0.5 * (gx_grid + 1.0) * (H - 1.0)
    x_cur = ((H - 1.0 - float(ev_to_bottom)) - row_cur) / float(ppm)  # [Gh, Gw]
    y_cur = (0.5 * (H - 1.0) - col_cur) / float(ppm)                  # [Gh, Gw]

    rp = rel_pose.to(device=dev, dtype=torch.float32)
    dx = rp[:, 0].view(B, 1, 1)
    dy = rp[:, 1].view(B, 1, 1)
    c = torch.cos(rp[:, 2]).view(B, 1, 1)
    s = torch.sin(rp[:, 2]).view(B, 1, 1)

    x_prev = dx + c * x_cur.unsqueeze(0) - s * y_cur.unsqueeze(0)
    y_prev = dy + s * x_cur.unsqueeze(0) + c * y_cur.unsqueeze(0)
    grid = xy_to_bev_grid(
        torch.stack([x_prev, y_prev], dim=-1),
        bev_size=bev_size,
        ppm=ppm,
        ev_to_bottom=ev_to_bottom,
    )  # [B, Gh, Gw, 2]
    warped = F.grid_sample(
        bev_prev.float(), grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )
    return warped.to(bev_prev.dtype)


def _gn_groups(channels: int, target: int = 8) -> int:
    for g in range(min(int(target), int(channels)), 0, -1):
        if channels % g == 0:
            return g
    return 1


@dataclass
class DistilledScorerConfig:
    version: int = 2
    patch_pool_size: Tuple[int, int] = (6, 10)
    num_views: int = 4
    patch_dim: int = 384
    use_scene_tokens: bool = True
    scene_dim: int = 256
    num_scene_tokens: int = 64
    ego_dim: int = 13
    bev_dim: int = 128
    bev_grid_size: int = 16
    bev_size: int = HR_BEV_SIZE
    bev_ppm: float = HR_BEV_PPM
    bev_ev_to_bottom: int = HR_BEV_EV_TO_BOTTOM
    num_frames: int = 3
    num_heads: int = 4
    hidden_dim: int = 192
    use_bev_self_attn: bool = True
    num_bev_horizons: int = 4
    horizon_dim: int = 64
    safety_only_residual: bool = True
    delta_bound: float = 2.5
    dropout: float = 0.15
    bev_dropout: float = 0.15
    patch_noise_std: float = 0.05
    patch_token_dropout: float = 0.10
    xy_norm_bounds: Tuple[float, float, float, float] = DEFAULT_XY_NORM_BOUNDS
    teacher_bev_dim: int = 192
    occ_horizons: int = 5  # t=0s, +1.0s, +2.0s, +3.0s, +4.0s (legacy v1 uses 3)

    @property
    def num_patch_tokens(self) -> int:
        return int(self.num_views) * int(self.patch_pool_size[0]) * int(self.patch_pool_size[1])

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["patch_pool_size"] = list(self.patch_pool_size)
        d["xy_norm_bounds"] = list(self.xy_norm_bounds)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DistilledScorerConfig":
        kw = dict(d)
        if "version" not in kw and "num_bev_horizons" not in kw:
            # Preserve exact backward compatibility with Phase-0 / Exp1 checkpoints
            kw.setdefault("version", 1)
            kw.setdefault("use_scene_tokens", False)
            kw.setdefault("use_bev_self_attn", False)
            kw.setdefault("num_bev_horizons", 1)
            kw.setdefault("safety_only_residual", False)
            kw.setdefault("delta_bound", 0.0)
        if "patch_pool_size" in kw:
            kw["patch_pool_size"] = tuple(int(x) for x in kw["patch_pool_size"])
        if "xy_norm_bounds" in kw:
            kw["xy_norm_bounds"] = tuple(float(x) for x in kw["xy_norm_bounds"])
        return cls(**kw)


class TemporalBEVScorer(nn.Module):
    """Lightweight ego-motion-aligned 3-frame spatio-temporal BEV residual scorer (HR-v3 distilled)."""

    def __init__(self, config: Optional[DistilledScorerConfig] = None):
        super().__init__()
        self.config = config or DistilledScorerConfig()
        cfg = self.config
        D = int(cfg.bev_dim)
        G = int(cfg.bev_grid_size)
        H_dim = int(cfg.hidden_dim)
        T = int(cfg.num_frames)
        N_tok = cfg.num_patch_tokens
        H_bev = int(cfg.num_bev_horizons)
        D_h = int(cfg.horizon_dim)
        if H_bev not in (1, 2, 4, 8):
            raise ValueError(f"num_bev_horizons must divide 8 (got {H_bev})")

        self.register_buffer(
            "ego_scale", torch.tensor(EGO_NORM_SCALE, dtype=torch.float32), persistent=False
        )
        row, col = torch.meshgrid(
            torch.linspace(-1.0, 1.0, G), torch.linspace(-1.0, 1.0, G), indexing="ij"
        )
        self.register_buffer(
            "bev_coords", torch.stack((col, row), dim=-1).reshape(G * G, 2), persistent=False
        )

        # Single-frame 4-view DINOv2 pooled patches (+ optional 64 Stage-1 scene tokens) -> 16x16 BEV
        self.patch_proj = nn.Sequential(nn.LayerNorm(cfg.patch_dim), nn.Linear(cfg.patch_dim, D))
        self.patch_pos_embed = nn.Parameter(torch.randn(1, N_tok, D) * 0.02)
        if cfg.use_scene_tokens:
            self.scene_proj: Optional[nn.Module] = nn.Sequential(
                nn.LayerNorm(int(cfg.scene_dim)), nn.Linear(int(cfg.scene_dim), D)
            )
            self.scene_pos_embed: Optional[nn.Parameter] = nn.Parameter(
                torch.randn(1, int(cfg.num_scene_tokens), D) * 0.02
            )
        else:
            self.scene_proj = None
            self.scene_pos_embed = None
        self.ego_proj = nn.Sequential(
            nn.Linear(cfg.ego_dim, D), nn.LayerNorm(D), nn.SiLU(), nn.Linear(D, D)
        )
        self.bev_queries = nn.Parameter(torch.randn(1, G * G, D) * 0.02)
        self.bev_pos = nn.Linear(2, D)
        self.bev_q_norm = nn.LayerNorm(D)
        self.bev_kv_norm = nn.LayerNorm(D)
        self.bev_attn = nn.MultiheadAttention(
            D, int(cfg.num_heads), dropout=float(cfg.dropout), batch_first=True
        )
        self.bev_ffn_norm = nn.LayerNorm(D)
        self.bev_ffn = nn.Sequential(
            nn.Linear(D, D * 2),
            nn.GELU(),
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(D * 2, D),
            nn.Dropout(float(cfg.dropout)),
        )

        # Ego-motion-aligned T-frame BEV temporal fusion (2-conv local residual + optional global SA)
        gn_d = _gn_groups(D, 8)
        self.temporal_reduce = nn.Sequential(
            nn.Conv2d(D * T, D, kernel_size=1, bias=False),
            nn.GroupNorm(gn_d, D),
            nn.SiLU(inplace=True),
        )
        self.temporal_refine = nn.Sequential(
            nn.Conv2d(D, D, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(gn_d, D),
            nn.SiLU(inplace=True),
            nn.Dropout2d(float(cfg.bev_dropout)),
            nn.Conv2d(D, D, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(gn_d, D),
        )

        if cfg.use_bev_self_attn:
            self.bev_sa_norm: Optional[nn.Module] = nn.LayerNorm(D)
            self.bev_sa: Optional[nn.Module] = nn.MultiheadAttention(
                D, int(cfg.num_heads), dropout=float(cfg.dropout), batch_first=True
            )
            self.bev_sa_ffn_norm: Optional[nn.Module] = nn.LayerNorm(D)
            self.bev_sa_ffn: Optional[nn.Module] = nn.Sequential(
                nn.Linear(D, D * 2),
                nn.GELU(),
                nn.Dropout(float(cfg.dropout)),
                nn.Linear(D * 2, D),
                nn.Dropout(float(cfg.dropout)),
            )
        else:
            self.bev_sa_norm = None
            self.bev_sa = None
            self.bev_sa_ffn_norm = None
            self.bev_sa_ffn = None

        # Multi-horizon time-aligned future BEV rollout (4 horizons: 0.5-1s, 1.5-2s, 2.5-3s, 3.5-4s)
        if H_bev > 1:
            gn_h = H_bev * _gn_groups(D_h, 4)
            self.horizon_bev_proj: Optional[nn.Module] = nn.Sequential(
                nn.Conv2d(D, H_bev * D_h, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(gn_h, H_bev * D_h),
                nn.SiLU(inplace=True),
                nn.Dropout2d(float(cfg.bev_dropout)),
                nn.Conv2d(H_bev * D_h, H_bev * D_h, kernel_size=3, padding=1, groups=H_bev, bias=False),
                nn.GroupNorm(gn_h, H_bev * D_h),
                nn.SiLU(inplace=True),
            )
            path_in = (H_bev + 1) * D_h + D * 3 + 16 + len(PHYS_METRIC_NAMES)
        else:
            self.horizon_bev_proj = None
            path_in = D * 4 + D + 16 + len(PHYS_METRIC_NAMES)

        # Trajectory scoring residual MLP (zero-init; safety-only locks EP & Comfort to Stage-1)
        out_dim = 3 if cfg.safety_only_residual else len(PHYS_METRIC_NAMES)
        self.score_head = nn.Sequential(
            nn.LayerNorm(path_in),
            nn.Linear(path_in, H_dim),
            nn.GELU(),
            nn.Dropout(float(cfg.dropout)),
            nn.Linear(H_dim, H_dim),
            nn.GELU(),
            nn.Linear(H_dim, out_dim),
        )
        nn.init.zeros_(self.score_head[-1].weight)
        nn.init.zeros_(self.score_head[-1].bias)

        # Training-only auxiliary heads (stripped before inference whenever return_aux=False)
        self.aux_bev_f16: Optional[nn.Module] = nn.Conv2d(D, int(cfg.teacher_bev_dim), kernel_size=1)
        if H_bev > 1:
            self.aux_occ: Optional[nn.Module] = None
            self.aux_occ_cur: Optional[nn.Module] = nn.Sequential(
                nn.Conv2d(D, 2 * 4, kernel_size=1),
                nn.PixelShuffle(2),  # 16x16 -> 32x32 at t=0s
            )
            self.aux_occ_fut: Optional[nn.Module] = nn.Sequential(
                nn.Conv2d(D_h, 2 * 4, kernel_size=1),
                nn.PixelShuffle(2),  # 16x16 -> 32x32 per future horizon (+1..+4s)
            )
        else:
            self.aux_occ = nn.Sequential(
                nn.Conv2d(D, int(cfg.occ_horizons) * 2 * 4, kernel_size=1),
                nn.PixelShuffle(2),  # 16x16 -> 32x32
            )
            self.aux_occ_cur = None
            self.aux_occ_fut = None

    @property
    def patch_pool_size(self) -> Tuple[int, int]:
        return tuple(self.config.patch_pool_size)

    @property
    def num_frames(self) -> int:
        return int(self.config.num_frames)

    def strip_training_heads(self) -> None:
        self.aux_bev_f16 = None
        self.aux_occ = None
        self.aux_occ_cur = None
        self.aux_occ_fut = None

    def _regularize_tokens(self, x: torch.Tensor) -> torch.Tensor:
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
        patches: torch.Tensor,
        ego: torch.Tensor,
        scene: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Lift a single frame's 4-view DINOv2 patches (+ optional Stage-1 scene tokens) to ``[B, D, G, G]``."""
        B = patches.shape[0]
        G = int(self.config.bev_grid_size)
        ego_2d = ego[:, -1] if ego.ndim == 3 else ego

        x = self._regularize_tokens(patches.float())
        kv = self.patch_proj(x)
        kv = kv + self.patch_pos_embed.to(dtype=kv.dtype)

        if self.config.use_scene_tokens:
            if scene is None:
                raise ValueError(
                    "TemporalBEVScorer(use_scene_tokens=True) requires Stage-1 scene tokens [B, 64, 256]"
                )
            assert self.scene_proj is not None and self.scene_pos_embed is not None
            s = self._regularize_tokens(scene.float())
            kv_s = self.scene_proj(s)
            kv_s = kv_s + self.scene_pos_embed.to(dtype=kv_s.dtype)
            kv = torch.cat([kv, kv_s.to(dtype=kv.dtype)], dim=1)

        ego_norm = (ego_2d.float() / self.ego_scale.to(device=ego_2d.device)).clamp(-5.0, 5.0)
        ego_tok = self.ego_proj(ego_norm).unsqueeze(1).to(dtype=kv.dtype)  # [B, 1, D]

        q = (
            self.bev_queries.to(dtype=kv.dtype)
            + self.bev_pos(self.bev_coords.to(dtype=kv.dtype)).unsqueeze(0)
            + ego_tok
        ).expand(B, -1, -1)

        q = q + self.bev_attn(
            self.bev_q_norm(q), self.bev_kv_norm(kv), kv, need_weights=False
        )[0]
        q = q + self.bev_ffn(self.bev_ffn_norm(q))
        return q.transpose(1, 2).reshape(B, int(self.config.bev_dim), G, G)

    def fuse_temporal_bev(
        self, bev_hist: torch.Tensor, rel_poses: torch.Tensor
    ) -> torch.Tensor:
        """Align ``T`` BEV maps ``[B, T, D, G, G]`` (oldest->newest) to current ego frame and fuse."""
        T = bev_hist.shape[1]
        if T != int(self.config.num_frames):
            raise ValueError(f"Expected {self.config.num_frames} BEV frames, got {T}")
        aligned = []
        # Newest frame first (index T-1, identity transform), then older frames warped to current
        cur_bev = bev_hist[:, -1]
        aligned.append(cur_bev)
        for k in range(T - 2, -1, -1):
            aligned.append(
                warp_bev_to_current(
                    bev_hist[:, k],
                    rel_poses[:, k],
                    bev_size=self.config.bev_size,
                    ppm=self.config.bev_ppm,
                    ev_to_bottom=self.config.bev_ev_to_bottom,
                )
            )
        fused = self.temporal_reduce(torch.cat(aligned, dim=1))
        st_bev = cur_bev + self.temporal_refine(fused)

        if self.config.use_bev_self_attn:
            assert (
                self.bev_sa_norm is not None
                and self.bev_sa is not None
                and self.bev_sa_ffn_norm is not None
                and self.bev_sa_ffn is not None
            )
            B, D, G, _ = st_bev.shape
            tok = st_bev.flatten(2).transpose(1, 2)  # [B, G*G, D]
            pos = self.bev_pos(self.bev_coords.to(dtype=tok.dtype)).unsqueeze(0)
            qkv = self.bev_sa_norm(tok + pos)
            tok = tok + self.bev_sa(qkv, qkv, qkv, need_weights=False)[0]
            tok = tok + self.bev_sa_ffn(self.bev_sa_ffn_norm(tok))
            st_bev = tok.transpose(1, 2).reshape(B, D, G, G)
        return st_bev

    def predict_horizon_bev(self, st_bev: torch.Tensor) -> Optional[torch.Tensor]:
        """Project globalized ``st_bev [B, D, G, G]`` into ``[B, H_bev, D_h, G, G]`` horizon BEV maps."""
        if int(self.config.num_bev_horizons) <= 1 or self.horizon_bev_proj is None:
            return None
        B, _D, Gh, Gw = st_bev.shape
        return self.horizon_bev_proj(st_bev).view(
            B, int(self.config.num_bev_horizons), int(self.config.horizon_dim), Gh, Gw
        )

    def score_candidates(
        self,
        st_bev: torch.Tensor,
        candidates: torch.Tensor,
        base_logits: torch.Tensor,
        *,
        h_bev: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Score ``M`` candidate trajectories ``[B, M, 8, 3]`` via time-aligned BEV sampling residual."""
        B, M, S = candidates.shape[:3]
        grid = poses_to_bev_grid(
            candidates,
            bev_size=self.config.bev_size,
            ppm=self.config.bev_ppm,
            ev_to_bottom=self.config.bev_ev_to_bottom,
        )  # [B, M, 8, 2]
        sampled_st = F.grid_sample(
            st_bev.float(), grid.float(), mode="bilinear", padding_mode="zeros", align_corners=True
        ).permute(0, 2, 3, 1)  # [B, M, 8, D]

        global_feat = st_bev.float().mean(dim=(-2, -1))[:, None].expand(B, M, -1)  # [B, M, D]
        xy_norm = normalize_xy(candidates[..., :2].float(), self.config.xy_norm_bounds).flatten(-2)
        base_probs = torch.sigmoid(base_logits.float())

        H_bev = int(self.config.num_bev_horizons)
        if H_bev > 1:
            if h_bev is None:
                h_bev = self.predict_horizon_bev(st_bev)
            assert h_bev is not None
            if S % H_bev != 0:
                raise ValueError(f"Candidate steps ({S}) must be divisible by num_bev_horizons ({H_bev})")
            steps_per_h = S // H_bev
            D_h = h_bev.shape[2]
            Gh, Gw = h_bev.shape[-2:]
            h_flat = h_bev.float().reshape(B * H_bev, D_h, Gh, Gw)
            g_flat = (
                grid.float()
                .view(B, M, H_bev, steps_per_h, 2)
                .permute(0, 2, 1, 3, 4)
                .reshape(B * H_bev, M, steps_per_h, 2)
            )
            sampled_h = (
                F.grid_sample(h_flat, g_flat, mode="bilinear", padding_mode="zeros", align_corners=True)
                .view(B, H_bev, D_h, M, steps_per_h)
                .permute(0, 3, 1, 4, 2)
            )  # [B, M, H_bev, steps_per_h, D_h]
            h_max = sampled_h.amax(dim=3).reshape(B, M, H_bev * D_h)
            h_mean = sampled_h.mean(dim=(2, 3))
            st_feat = torch.cat([sampled_st.mean(dim=2), sampled_st.amax(dim=2)], dim=-1)  # [B, M, 2D]
            feat = torch.cat([h_max, h_mean, st_feat, global_feat, xy_norm, base_probs], dim=-1)
        else:
            near = sampled_st[:, :, :4]   # 0.5s - 2.0s
            far = sampled_st[:, :, 4:]    # 2.5s - 4.0s
            near_feat = torch.cat([near.mean(dim=2), near.amax(dim=2)], dim=-1)  # [B, M, 2D]
            far_feat = torch.cat([far.mean(dim=2), far.amax(dim=2)], dim=-1)     # [B, M, 2D]
            feat = torch.cat([near_feat, far_feat, global_feat, xy_norm, base_probs], dim=-1)

        raw_delta = self.score_head(feat.to(dtype=st_bev.dtype)).float()
        if float(self.config.delta_bound) > 0.0:
            bound = float(self.config.delta_bound)
            raw_delta = bound * torch.tanh(raw_delta / bound)
        if self.config.safety_only_residual:
            # Channels 3 (EP) and 4 (Comfort) stay strictly locked to frozen Stage-1
            zeros_ec = raw_delta.new_zeros((B, M, len(PHYS_METRIC_NAMES) - 3))
            delta = torch.cat([raw_delta, zeros_ec], dim=-1)
        else:
            delta = raw_delta
        logits = base_logits.float() + delta
        return logits, delta

    def score_from_bev_history(
        self,
        bev_hist: torch.Tensor,
        rel_poses: torch.Tensor,
        candidates: torch.Tensor,
        base_logits: torch.Tensor,
        *,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Fast online/offline scoring directly from a ``[B, T, D, 16, 16]`` BEV history queue."""
        st_bev = self.fuse_temporal_bev(bev_hist, rel_poses)
        h_bev = self.predict_horizon_bev(st_bev)
        logits, delta = self.score_candidates(st_bev, candidates, base_logits, h_bev=h_bev)
        out: Dict[str, torch.Tensor] = {
            "phys_logits": logits,
            "delta_logits": delta,
        }
        if return_aux:
            if self.aux_bev_f16 is not None:
                out["pred_bev_f16"] = self.aux_bev_f16(st_bev).float()
            if int(self.config.num_bev_horizons) > 1:
                if self.aux_occ_cur is not None and self.aux_occ_fut is not None and h_bev is not None:
                    B, H_b, D_h, Gh, Gw = h_bev.shape
                    occ_cur = self.aux_occ_cur(st_bev).float().unsqueeze(1)  # [B, 1, 2, 32, 32]
                    occ_fut = (
                        self.aux_occ_fut(h_bev.reshape(B * H_b, D_h, Gh, Gw))
                        .float()
                        .view(B, H_b, 2, 32, 32)
                    )
                    out["pred_occ"] = torch.cat([occ_cur, occ_fut], dim=1)  # [B, 1+H_b, 2, 32, 32]
            elif self.aux_occ is not None:
                occ = self.aux_occ(st_bev).float()  # [B, H*2, 32, 32]
                out["pred_occ"] = occ.view(
                    st_bev.shape[0], int(self.config.occ_horizons), 2, 32, 32
                )
        return out

    def forward(
        self,
        patches_hist: torch.Tensor,
        ego_hist: torch.Tensor,
        rel_poses: torch.Tensor,
        candidates: torch.Tensor,
        base_logits: torch.Tensor,
        *,
        scene_hist: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Batched forward over ``T``-frame patch sequences ``[B, T, N_tok, 384]`` (+ optional scene)."""
        B, T = patches_hist.shape[:2]
        flat_scene = (
            scene_hist.reshape(B * T, *scene_hist.shape[2:])
            if scene_hist is not None
            else None
        )
        flat_bev = self.encode_frame(
            patches_hist.reshape(B * T, *patches_hist.shape[2:]),
            ego_hist.reshape(B * T, *ego_hist.shape[2:]),
            scene=flat_scene,
        )
        bev_hist = flat_bev.reshape(B, T, *flat_bev.shape[1:])
        return self.score_from_bev_history(
            bev_hist, rel_poses, candidates, base_logits, return_aux=return_aux
        )


def load_distilled_scorer(
    ckpt_path: str,
    device: Union[str, torch.device] = "cpu",
    *,
    use_ema: bool = True,
    include_training_heads: bool = False,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Strictly load a GeoSTBEVHDScorer (v4/v5/v6) or TemporalBEVScorer (v1/v2) checkpoint."""
    payload = torch.load(str(Path(ckpt_path)), map_location="cpu", weights_only=False)
    cfg_dict = payload.get("scorer_config") or payload.get("config") or {}
    if cfg_dict.get("arch") == "geo_stbev_hd" or int(cfg_dict.get("version", 0)) >= 4:
        from .geo_bev import GeoSTBEVConfig, GeoSTBEVHDScorer

        cfg_hd = GeoSTBEVConfig.from_dict(cfg_dict)
        scorer: nn.Module = GeoSTBEVHDScorer(cfg_hd)
    else:
        cfg = DistilledScorerConfig.from_dict(cfg_dict)
        scorer = TemporalBEVScorer(cfg)
    sd = dict(payload.get("state_dict", payload))
    if use_ema and isinstance(payload, dict) and payload.get("ema_state_dict"):
        sd.update(payload["ema_state_dict"])
    if not include_training_heads:
        scorer.strip_training_heads()
        aux_prefixes = (
            "aux_bev_f16.",
            "aux_occ.",
            "aux_consequence.",
            "aux_teacher_occ.",
            "aux_occ_cur.",
            "aux_occ_fut.",
            "aux_vel.",
            "aux_drivable.",
        )
        sd = {k: v for k, v in sd.items() if not k.startswith(aux_prefixes)}
    missing, unexpected = scorer.load_state_dict(sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(
            f"Distilled scorer weight mismatch in {ckpt_path}: "
            f"missing={missing[:5]} unexpected={unexpected[:5]}"
        )
    scorer = scorer.to(device).eval().requires_grad_(False)
    meta = {k: v for k, v in payload.items() if k not in ("state_dict", "ema_state_dict")}
    return scorer, meta
