"""HR-v3: Pure BEV-18 + Object-Centric Vector World Model & Multi-Modal Trajectory Planner.

STRICT MODALITY REDLINE:
  * ZERO RGB camera images, ZERO DINOv2, ZERO image encoders.
  * Inputs are strictly:
      1. ``bev``: 18-channel 42m semantic_v2 BEV raster ``[B, 18, 128, 128]`` (or bit-packed ``[B, 128, 128, 3]``)
      2. ``ego_status``: 13D ego kinematic + command + 20m route target vector ``[B, 13]``
      3. ``agent_cur``: 24 nearest surrounding vehicle/walker tokens within 50m ``[B, 24, 11]`` + ``agent_cur_mask [B, 24]``

Outputs:
  * ``poses``: ``[B, 20, 8, 3]`` multi-modal 4.0s candidate ego trajectories ``(x, y, yaw)`` @ 2Hz
  * ``pred_agent_fut``: ``[B, 24, 8, 3]`` Factorized World Model 4.0s future trajectories of all 24 surrounding agents
  * ``phys_logits``: ``[B, 20, 5]`` physical safety & driving subscores ``(NC, DAC, TTC, EP, Comfort)``
  * ``imit_logits``: ``[B, 20]`` expert-alignment preference logits across the 20 modes
  * ``stop_logit``: ``[B, 1]`` expert stopping probability (red light / stop sign / yielding / hazard)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from agent.dino_drift_hr.cliv_scorer import compute_physical_safety_gt
from agent.dino_drift_hr.physical_metrics import (
    PHYS_METRIC_NAMES,
    build_physical_positive_pool,
    composite_physical_score,
)
from agent.dino_drift_hr.planner.head import DEFAULT_XY_NORM_BOUNDS, DinoDriftHead, normalize_xy
from agent.dino_drift_hr.planner.loss import matched_trajectory_loss, pose_difference


def unpack_bev18_bits_torch(bev_bits: torch.Tensor) -> torch.Tensor:
    """Lossless GPU unpack: ``[B, 128, 128, 3]`` uint8 -> ``[B, 18, 128, 128]`` float32 in ``{0.0, 1.0}``."""
    shifts = torch.arange(7, -1, -1, device=bev_bits.device, dtype=torch.uint8)
    bits = ((bev_bits.unsqueeze(-1) >> shifts) & 1).flatten(-2)[..., :18]  # [B, 128, 128, 18]
    return bits.permute(0, 3, 1, 2).float()


def _wrap_angle_torch(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


@dataclass
class HRv3Config:
    # BEV geometry (exact match to birdview_v2.yaml)
    bev_channels: int = 18
    bev_size: int = 128
    bev_ppm: float = 2.5
    bev_ev_to_bottom: int = 24

    # Object-centric tokens & transformer
    max_agents: int = 24
    agent_feat_dim: int = 11
    scene_dim: int = 256
    ego_dim: int = 13
    fusion_layers: int = 2
    fusion_heads: int = 8
    fusion_dropout: float = 0.1
    bev_dropout: float = 0.0
    scorer_v2: bool = False
    label_smoothing: float = 0.0

    # Multi-modal 20-trajectory DinoDriftHead
    num_modes: int = 20
    hidden_dim: int = 192
    decoder_depth: int = 2
    num_heads: int = 6
    is_seg_decoder: bool = True
    action_len: int = 4
    action_overlap: int = 2
    condition_on_belief: bool = False
    hr_feat_dim: int = 1536
    xy_norm_bounds: Tuple[float, float, float, float] = DEFAULT_XY_NORM_BOUNDS
    anchor_path: Optional[str] = None

    # Loss weights
    rec_weight: float = 1.0
    drift_weight: float = 0.05
    overlap_weight: float = 0.1
    wm_agent_weight: float = 0.5
    phys_weight: float = 1.0
    imit_weight: float = 0.5
    stop_weight: float = 0.25
    imit_temp: float = 0.5
    ped_static_weight: float = 3.0
    use_bev_route_compliance: bool = True


class _ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c_out, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU(inplace=True)
        if stride != 1 or c_in != c_out:
            self.skip = nn.Sequential(
                nn.Conv2d(c_in, c_out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(c_out),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.act(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act(out + self.skip(x))


class BEVResNetEncoder(nn.Module):
    """CoordConv ResNet mapping 18ch 128x128 BEV -> 64 spatial tokens (8x8) + 16x16 high-res map."""

    def __init__(
        self,
        in_channels: int = 18,
        scene_dim: int = 256,
        bev_size: int = 128,
        ppm: float = 2.5,
        ev_to_bottom: int = 24,
        bev_dropout: float = 0.0,
    ):
        super().__init__()
        self.bev_size = int(bev_size)
        self.ppm = float(ppm)
        self.ev_to_bottom = int(ev_to_bottom)

        # Precompute exact metric CoordConv grid in ego math frame (+x fwd, +y left).
        rows = torch.arange(self.bev_size, dtype=torch.float32)
        cols = torch.arange(self.bev_size, dtype=torch.float32)
        fwd_m = ((self.bev_size - 1 - self.ev_to_bottom) - rows) / self.ppm  # [H]
        lat_m = (0.5 * (self.bev_size - 1) - cols) / self.ppm                # [W]
        grid_fwd = fwd_m[:, None].expand(self.bev_size, self.bev_size)
        grid_lat = lat_m[None, :].expand(self.bev_size, self.bev_size)
        coord = torch.stack([grid_fwd / 42.0, grid_lat / 26.0], dim=0).unsqueeze(0)  # [1, 2, H, W]
        self.register_buffer("coord_grid", coord, persistent=False)
        self.register_buffer("grid_fwd_m", grid_fwd, persistent=False)
        self.register_buffer("grid_lat_m", grid_lat, persistent=False)

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels + 2, 64, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.stage1 = nn.Sequential(_ResBlock(64, 64, 1), _ResBlock(64, 64, 1))       # 64x64
        self.stage2 = nn.Sequential(_ResBlock(64, 128, 2), _ResBlock(128, 128, 1))    # 32x32
        self.stage3 = nn.Sequential(_ResBlock(128, 192, 2), _ResBlock(192, 192, 1))   # 16x16
        self.stage4 = nn.Sequential(_ResBlock(192, scene_dim, 2), _ResBlock(scene_dim, scene_dim, 1))  # 8x8
        self.drop2d = nn.Dropout2d(float(bev_dropout)) if float(bev_dropout) > 0.0 else nn.Identity()
        self.pos_embed = nn.Parameter(torch.randn(1, 64, scene_dim) * 0.02)

    @torch.no_grad()
    def extract_bev_rule_vec(self, bev: torch.Tensor) -> torch.Tensor:
        """Deterministic 8D TL/Stop rule vector directly from BEV channels (100% train/eval parity).

        Channels: 1=route, 5=tl_red, 6=tl_yellow, 7=tl_green, 8=stop.
        Returns ``[B, 8]``: ``[has_red, red_dist/40, has_yel, yel_dist/40, has_grn, grn_dist/40, has_stop, stop_dist/40]``.
        """
        B = bev.shape[0]
        route_dil = F.max_pool2d((bev[:, 1:2] > 0.5).float(), kernel_size=7, stride=1, padding=3).squeeze(1) > 0.5
        fwd = self.grid_fwd_m.to(bev.device)
        lat = self.grid_lat_m.to(bev.device)
        corridor = (fwd >= -1.5) & (fwd <= 38.0) & ((lat.abs() <= 4.5) | route_dil)  # [B, H, W]

        feats = []
        fwd_b = fwd.unsqueeze(0).expand(B, -1, -1)
        for ch in (5, 6, 7, 8):
            m = (bev[:, ch] > 0.5) & corridor
            has_any = m.flatten(1).any(dim=1).float()
            d_min = torch.where(m, fwd_b.clamp_min(0.0), torch.full_like(fwd_b, 40.0)).flatten(1).amin(dim=1)
            feats.append(has_any)
            feats.append((d_min / 40.0).clamp(0.0, 1.0))
        return torch.stack(feats, dim=-1)  # [B, 8]

    def forward(self, bev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = bev.shape[0]
        rule_vec = self.extract_bev_rule_vec(bev)
        coord = self.coord_grid.to(device=bev.device, dtype=bev.dtype).expand(B, -1, -1, -1)
        x = torch.cat([bev, coord], dim=1)
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        f16 = self.drop2d(self.stage3(x))    # [B, 192, 16, 16]
        x = self.drop2d(self.stage4(f16))    # [B, D, 8, 8]
        tokens = x.flatten(2).transpose(1, 2) + self.pos_embed  # [B, 64, D]
        return tokens, rule_vec, f16


class AgentFutureWorldModelHead(nn.Module):
    """Factorized Multi-Agent World Model predicting 4.0s future poses ``[B, 24, 8, 3]`` via CV-residual."""

    def __init__(self, scene_dim: int = 256, agent_feat_dim: int = 11, steps: int = 8):
        super().__init__()
        self.steps = int(steps)
        dt = torch.arange(1, self.steps + 1, dtype=torch.float32) * 0.5  # [0.5, 1.0, ..., 4.0]
        self.register_buffer("dt_vec", dt, persistent=False)
        self.mlp = nn.Sequential(
            nn.LayerNorm(scene_dim + agent_feat_dim),
            nn.Linear(scene_dim + agent_feat_dim, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
            nn.Linear(256, self.steps * 3),
        )
        # Small residual initialization so step 0 starts cleanly near the physical CV prior.
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, agent_fused: torch.Tensor, agent_cur_raw: torch.Tensor, agent_cur_norm: torch.Tensor) -> torch.Tensor:
        B, A, _ = agent_fused.shape
        delta = self.mlp(torch.cat([agent_fused, agent_cur_norm], dim=-1)).view(B, A, self.steps, 3)

        rx = agent_cur_raw[..., 0:1].float()       # [B, A, 1]
        ry = agent_cur_raw[..., 1:2].float()
        cy = agent_cur_raw[..., 2:3].float()
        sy = agent_cur_raw[..., 3:4].float()
        vx = agent_cur_raw[..., 4:5].float()
        vy = agent_cur_raw[..., 5:6].float()
        yaw0 = torch.atan2(sy, cy)                 # [B, A, 1]

        dt = self.dt_vec.to(device=agent_fused.device, dtype=torch.float32).view(1, 1, self.steps)
        cv_x = rx + vx * dt
        cv_y = ry + vy * dt
        cv_yaw = yaw0.expand(-1, -1, self.steps)

        pred_x = cv_x + delta[..., 0].float()
        pred_y = cv_y + delta[..., 1].float()
        pred_yaw = _wrap_angle_torch(cv_yaw + math.pi * torch.tanh(delta[..., 2].float()))
        return torch.stack([pred_x, pred_y, pred_yaw], dim=-1)  # [B, A, 8, 3]


class HRv3ScorerHead(nn.Module):
    """Dual Physical-Safety (NC/DAC/TTC/EP/Comfort) + Expert-Imitation Trajectory Scorer."""

    def __init__(self, hidden_dim: int = 192, scene_dim: int = 256, xy_norm_bounds=DEFAULT_XY_NORM_BOUNDS):
        super().__init__()
        self.xy_norm_bounds = xy_norm_bounds
        self.scene_proj = nn.Sequential(nn.LayerNorm(scene_dim * 2), nn.Linear(scene_dim * 2, hidden_dim))
        in_dim = hidden_dim * 2 + 16
        self.trunk = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.phys_out = nn.Linear(hidden_dim, len(PHYS_METRIC_NAMES))
        self.imit_out = nn.Linear(hidden_dim, 1)
        self.stop_head = nn.Sequential(
            nn.LayerNorm(scene_dim * 2),
            nn.Linear(scene_dim * 2, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        modes: torch.Tensor,
        poses: torch.Tensor,
        bev_tokens: torch.Tensor,
        rule_token: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, M = poses.shape[:2]
        global_ctx = torch.cat([bev_tokens.mean(dim=1), rule_token.squeeze(1)], dim=-1)  # [B, 2*D]
        scene_ctx = self.scene_proj(global_ctx)[:, None].expand(B, M, -1)
        xy_norm = normalize_xy(poses[..., :2], self.xy_norm_bounds).flatten(-2).to(modes.dtype)
        h = self.trunk(torch.cat([modes, scene_ctx, xy_norm], dim=-1))
        phys_logits = self.phys_out(h)             # [B, M, 5]
        imit_logits = self.imit_out(h).squeeze(-1) # [B, M]
        stop_logit = self.stop_head(global_ctx)    # [B, 1]
        return phys_logits, imit_logits, stop_logit


class HRv3ScorerHeadV2(nn.Module):
    """Path-Aligned BEV Grid-Sample + Agent Cross-Attention + Explicit Clearance Scorer (HR-v3 v2).

    Evaluates each of the M=20 candidate trajectories by:
      1. Bilinearly sampling the high-res 16x16 BEV feature map along all 8 candidate ego-centers.
      2. Cross-attending each candidate path descriptor to all valid 24 fused surrounding agent tokens.
      3. Concatenating explicit physical path cues (road/route/static/red-light occupancy + WM min-distance).
    """

    def __init__(
        self,
        hidden_dim: int = 192,
        scene_dim: int = 256,
        bev_f16_dim: int = 192,
        xy_norm_bounds=DEFAULT_XY_NORM_BOUNDS,
        ppm: float = 2.5,
        ev_to_bottom: int = 24,
        bev_size: int = 128,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.xy_norm_bounds = xy_norm_bounds
        self.ppm = float(ppm)
        self.ev_to_bottom = int(ev_to_bottom)
        self.bev_size = int(bev_size)

        self.scene_proj = nn.Sequential(nn.LayerNorm(scene_dim * 2), nn.Linear(scene_dim * 2, hidden_dim))
        self.path_bev_proj = nn.Sequential(nn.LayerNorm(bev_f16_dim * 2), nn.Linear(bev_f16_dim * 2, hidden_dim))
        self.agent_kv_proj = nn.Sequential(nn.LayerNorm(scene_dim), nn.Linear(scene_dim, hidden_dim))
        self.cand_q_norm = nn.LayerNorm(hidden_dim)
        self.agent_attn = nn.MultiheadAttention(hidden_dim, 4, dropout=dropout, batch_first=True)

        in_dim = hidden_dim * 4 + 16 + 6
        self.trunk = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.phys_out = nn.Linear(hidden_dim, len(PHYS_METRIC_NAMES))
        self.imit_out = nn.Linear(hidden_dim, 1)
        self.stop_head = nn.Sequential(
            nn.LayerNorm(scene_dim * 2),
            nn.Linear(scene_dim * 2, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def _poses_to_norm_grid(self, poses: torch.Tensor) -> torch.Tensor:
        """Map candidate ego-center poses ``[B, M, 8, 3]`` to ``grid_sample`` ``[-1, 1]`` ``(x_col, y_row)``."""
        pf = poses.float()
        ey = pf[..., 2]
        ec = pf[..., :2] + 1.35 * torch.stack([torch.cos(ey), torch.sin(ey)], dim=-1)  # [B, M, 8, 2]
        H = float(self.bev_size)
        row = (H - 1.0 - self.ev_to_bottom) - ec[..., 0] * self.ppm
        col = 0.5 * (H - 1.0) - ec[..., 1] * self.ppm
        gx = (col / (H - 1.0)) * 2.0 - 1.0
        gy = (row / (H - 1.0)) * 2.0 - 1.0
        return torch.stack([gx, gy], dim=-1)  # [B, M, 8, 2]

    @torch.no_grad()
    def _explicit_path_cues(
        self,
        poses: torch.Tensor,
        bev_float: torch.Tensor,
        pred_agent_fut: torch.Tensor,
        agent_mask: torch.Tensor,
        grid: torch.Tensor,
    ) -> torch.Tensor:
        """Compute 6 explicit physical cues per candidate: [road, route, static, tl_red, d_all, d_near]."""
        B, M = poses.shape[:2]
        sel_bev = bev_float[:, [0, 1, 4, 5]].float()  # [B, 4, 128, 128]: road, route, static, tl_red
        # Dilate static & tl_red by 3x3 so nearby cones/stoplines register cleanly.
        sel_bev = torch.cat([
            sel_bev[:, :2],
            F.max_pool2d(sel_bev[:, 2:], kernel_size=3, stride=1, padding=1),
        ], dim=1)
        sampled = F.grid_sample(sel_bev, grid.float(), mode="bilinear", padding_mode="zeros", align_corners=True)
        # sampled: [B, 4, M, 8] -> mean for road/route, max for static/tl_red
        c_road = sampled[:, 0].mean(dim=-1)
        c_route = sampled[:, 1].mean(dim=-1)
        c_static = sampled[:, 2].amax(dim=-1)
        c_red = sampled[:, 3].amax(dim=-1)

        pf = poses.detach().float()
        ey = pf[..., 2]
        ec = pf[..., :2] + 1.35 * torch.stack([torch.cos(ey), torch.sin(ey)], dim=-1)  # [B, M, 8, 2]
        af = pred_agent_fut.detach().float()[..., :2].transpose(1, 2)  # [B, 8, A, 2]
        dists = (ec.unsqueeze(3) - af.unsqueeze(1)).norm(dim=-1)  # [B, M, 8, A]
        dists = dists.masked_fill(~agent_mask.bool()[:, None, None, :], 30.0)
        d_all = (dists.amin(dim=(-2, -1)) / 20.0).clamp(0.0, 1.5)
        d_near = (dists[:, :, :4, :].amin(dim=(-2, -1)) / 20.0).clamp(0.0, 1.5)
        return torch.stack([c_road, c_route, c_static, c_red, d_all, d_near], dim=-1)  # [B, M, 6]

    def forward(
        self,
        modes: torch.Tensor,
        poses: torch.Tensor,
        bev_tokens: torch.Tensor,
        rule_token: torch.Tensor,
        *,
        bev_f16: torch.Tensor,
        bev_float: torch.Tensor,
        agent_fused: torch.Tensor,
        agent_mask: torch.Tensor,
        pred_agent_fut: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, M = poses.shape[:2]
        global_ctx = torch.cat([bev_tokens.mean(dim=1), rule_token.squeeze(1)], dim=-1)
        scene_ctx = self.scene_proj(global_ctx)[:, None].expand(B, M, -1)

        grid = self._poses_to_norm_grid(poses)  # [B, M, 8, 2]
        sampled_f = F.grid_sample(
            bev_f16.float(), grid.float(), mode="bilinear", padding_mode="zeros", align_corners=True
        )  # [B, 192, M, 8]
        sampled_f = sampled_f.permute(0, 2, 3, 1)  # [B, M, 8, 192]
        path_bev = self.path_bev_proj(
            torch.cat([sampled_f.mean(dim=2), sampled_f.amax(dim=2)], dim=-1).to(modes.dtype)
        )  # [B, M, hidden_dim]

        # Cross-attend candidates to valid surrounding agents (safely handle all-empty agent rows).
        kv = self.agent_kv_proj(agent_fused)  # [B, A, hidden_dim]
        has_any_agent = agent_mask.any(dim=1)  # [B]
        safe_pad = ~agent_mask.bool()
        safe_pad = torch.where(has_any_agent[:, None], safe_pad, torch.zeros_like(safe_pad))
        q = self.cand_q_norm(modes + path_bev)
        agent_ctx = self.agent_attn(q, kv, kv, key_padding_mask=safe_pad, need_weights=False)[0]
        agent_ctx = agent_ctx * has_any_agent[:, None, None].to(agent_ctx.dtype)

        cues = self._explicit_path_cues(poses, bev_float, pred_agent_fut, agent_mask, grid).to(modes.dtype)
        xy_norm = normalize_xy(poses[..., :2], self.xy_norm_bounds).flatten(-2).to(modes.dtype)
        h = self.trunk(torch.cat([modes, scene_ctx, path_bev, agent_ctx, xy_norm, cues], dim=-1))
        phys_logits = self.phys_out(h)
        imit_logits = self.imit_out(h).squeeze(-1)
        stop_logit = self.stop_head(global_ctx)
        return phys_logits, imit_logits, stop_logit


class HRv3BEVWorldModelPlanner(nn.Module):
    """End-to-end Pure BEV-18 + Object-Centric Vector World Model & Multi-Modal Planner (ZERO RGB)."""

    def __init__(self, config: HRv3Config):
        super().__init__()
        self.config = config
        D = int(config.scene_dim)

        self.bev_encoder = BEVResNetEncoder(
            in_channels=config.bev_channels,
            scene_dim=D,
            bev_size=config.bev_size,
            ppm=config.bev_ppm,
            ev_to_bottom=config.bev_ev_to_bottom,
            bev_dropout=config.bev_dropout,
        )
        self.agent_encoder = nn.Sequential(
            nn.Linear(config.agent_feat_dim, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, D),
            nn.LayerNorm(D),
        )
        self.rule_encoder = nn.Sequential(
            nn.Linear(config.ego_dim + 8, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, D),
            nn.LayerNorm(D),
        )
        self.modality_embed = nn.Embedding(3, D)  # 0=BEV, 1=Agent, 2=Rule+Ego

        enc_layer = nn.TransformerEncoderLayer(
            d_model=D,
            nhead=int(config.fusion_heads),
            dim_feedforward=D * 4,
            dropout=float(config.fusion_dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion = nn.TransformerEncoder(enc_layer, num_layers=int(config.fusion_layers))
        self.fusion_norm = nn.LayerNorm(D)

        self.world_model_head = AgentFutureWorldModelHead(scene_dim=D, agent_feat_dim=config.agent_feat_dim, steps=8)
        self.planner = DinoDriftHead(config)
        if bool(config.scorer_v2):
            self.scorer = HRv3ScorerHeadV2(
                hidden_dim=config.hidden_dim,
                scene_dim=D,
                bev_f16_dim=192,
                xy_norm_bounds=config.xy_norm_bounds,
                ppm=config.bev_ppm,
                ev_to_bottom=config.bev_ev_to_bottom,
                bev_size=config.bev_size,
                dropout=float(config.fusion_dropout),
            )
        else:
            self.scorer = HRv3ScorerHead(
                hidden_dim=config.hidden_dim,
                scene_dim=D,
                xy_norm_bounds=config.xy_norm_bounds,
            )

    @staticmethod
    def normalize_agent_cur(agent_cur: torch.Tensor, agent_cur_mask: torch.Tensor) -> torch.Tensor:
        """Scale 11D raw agent kinematics to O(1) range and zero out invalid slots."""
        scale = agent_cur.new_tensor([50.0, 50.0, 1.0, 1.0, 20.0, 20.0, 5.0, 2.0, 1.0, 1.0, 1.0])
        x = (agent_cur.float() / scale).clamp(-5.0, 5.0)
        return x * agent_cur_mask.unsqueeze(-1).float()

    def forward_core(
        self,
        bev: torch.Tensor,
        ego_status: torch.Tensor,
        agent_cur: torch.Tensor,
        agent_cur_mask: torch.Tensor,
        *,
        compute_overlap: bool = False,
    ) -> Dict[str, torch.Tensor]:
        """Pure BEV + Vector forward pass (ZERO RGB inputs)."""
        if bev.ndim == 4 and bev.shape[-1] == 3 and bev.dtype == torch.uint8:
            bev_f = unpack_bev18_bits_torch(bev)
        elif bev.ndim == 4 and bev.shape[-1] == self.config.bev_channels:
            bev_f = (bev.float() / 255.0) if bev.max() > 1.5 else bev.float()
            bev_f = bev_f.permute(0, 3, 1, 2).contiguous()
        else:
            bev_f = (bev.float() / 255.0) if bev.max() > 1.5 else bev.float()

        B = bev_f.shape[0]
        dev = bev_f.device
        ego_2d = ego_status[:, -1] if ego_status.ndim == 3 else ego_status

        bev_tokens, rule_vec, bev_f16 = self.bev_encoder(bev_f)  # [B, 64, D], [B, 8], [B, 192, 16, 16]
        agent_norm = self.normalize_agent_cur(agent_cur, agent_cur_mask).to(bev_tokens.dtype)
        agent_tokens = self.agent_encoder(agent_norm) * agent_cur_mask.unsqueeze(-1).to(bev_tokens.dtype)
        rule_in = torch.cat([ego_2d.to(bev_tokens.dtype), rule_vec.to(bev_tokens.dtype)], dim=-1)
        rule_token = self.rule_encoder(rule_in).unsqueeze(1)  # [B, 1, D]

        mod_ids = torch.cat([
            torch.zeros(64, device=dev, dtype=torch.long),
            torch.ones(agent_cur.shape[1], device=dev, dtype=torch.long),
            torch.full((1,), 2, device=dev, dtype=torch.long),
        ])
        tokens = torch.cat([bev_tokens, agent_tokens, rule_token], dim=1) + self.modality_embed(mod_ids)[None]

        pad_mask = torch.cat([
            torch.zeros((B, 64), device=dev, dtype=torch.bool),
            ~agent_cur_mask.bool(),
            torch.zeros((B, 1), device=dev, dtype=torch.bool),
        ], dim=1)

        fused = self.fusion_norm(self.fusion(tokens, src_key_padding_mask=pad_mask))
        bev_fused = fused[:, :64]
        agent_fused = fused[:, 64 : 64 + agent_cur.shape[1]] * agent_cur_mask.unsqueeze(-1).to(fused.dtype)
        rule_fused = fused[:, -1:]
        scene_for_planner = torch.cat([bev_fused, agent_fused, rule_fused], dim=1)

        pred_agent_fut = self.world_model_head(agent_fused, agent_cur, agent_norm)  # [B, 24, 8, 3]
        poses, modes, overlap_loss, prior = self.planner(
            scene_for_planner, ego_2d.to(fused.dtype), compute_overlap=compute_overlap
        )
        if bool(self.config.scorer_v2):
            phys_logits, imit_logits, stop_logit = self.scorer(
                modes,
                poses,
                bev_fused,
                rule_fused,
                bev_f16=bev_f16,
                bev_float=bev_f,
                agent_fused=agent_fused,
                agent_mask=agent_cur_mask,
                pred_agent_fut=pred_agent_fut,
            )
        else:
            phys_logits, imit_logits, stop_logit = self.scorer(modes, poses, bev_fused, rule_fused)
        phys_probs = torch.sigmoid(phys_logits.float())
        phys_scores = composite_physical_score(phys_probs)

        return {
            "poses": poses,
            "modes": modes,
            "prior": prior,
            "overlap_loss": overlap_loss,
            "pred_agent_fut": pred_agent_fut,
            "phys_logits": phys_logits,
            "phys_probs": phys_probs,
            "phys_scores": phys_scores,
            "imit_logits": imit_logits,
            "stop_logit": stop_logit,
            "rule_vec": rule_vec,
            "bev_float": bev_f,
        }

    def forward_train(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        bev_in = batch["bev_bits"] if "bev_bits" in batch else batch["bev"]
        ego = batch["ego_status"]
        gt_traj = batch["gt_trajectory"]          # [B, 8, 3]
        agent_cur = batch["agent_cur"]            # [B, 24, 11]
        agent_cur_mask = batch["agent_cur_mask"]  # [B, 24]
        agent_fut = batch["agent_fut"]            # [B, 24, 8, 3]
        agent_fut_mask = batch["agent_fut_mask"]  # [B, 24, 8]

        out = self.forward_core(bev_in, ego, agent_cur, agent_cur_mask, compute_overlap=True)
        poses = out["poses"]
        prior = out["prior"]
        pred_agent_fut = out["pred_agent_fut"]
        phys_logits = out["phys_logits"]
        imit_logits = out["imit_logits"]
        stop_logit = out["stop_logit"]
        bev_ch_last = out["bev_float"].permute(0, 2, 3, 1).contiguous()  # [B, 128, 128, 18]
        B = poses.shape[0]
        dev = poses.device

        # 1. Multi-modal 20-trajectory loss with physical multi-positive pool.
        positives, pos_weights, phys_mets = build_physical_positive_pool(
            gt_traj=gt_traj,
            candidates=poses.detach(),
            boxes=batch["boxes"],
            bmask=batch["bmask"],
            drive=batch["drivable"],
            max_extra=4,
        )
        loss_rec, loss_drift, _, gt_idx = matched_trajectory_loss(
            poses,
            positives,
            pos_weights,
            prior=prior,
            rec_weight=self.config.rec_weight,
            drift_weight=self.config.drift_weight,
        )
        loss_overlap = self.config.overlap_weight * out["overlap_loss"].float()

        # 2. Factorized Multi-Agent World Model loss (4.0s future agent trajectories).
        valid_f = agent_fut_mask.bool() & agent_cur_mask.bool().unsqueeze(-1)
        if valid_f.any():
            gt_af = agent_fut.float()
            xy_err = F.smooth_l1_loss(pred_agent_fut[..., :2], gt_af[..., :2], beta=0.5, reduction="none").sum(dim=-1)
            yaw_err = _wrap_angle_torch(pred_agent_fut[..., 2] - gt_af[..., 2]).abs()
            step_loss = xy_err + 0.5 * yaw_err  # [B, 24, 8]
            # Up-weight moving agents (2x) and walkers (3x) so dynamic hazards are sharp.
            is_walk = (agent_cur[..., 9] > 0.5).float()
            is_mov = (agent_cur[..., 10] > 0.5).float()
            a_wt = (1.0 + is_mov + 2.0 * is_walk).unsqueeze(-1)  # [B, 24, 1]
            w_mask = valid_f.float() * a_wt
            loss_wm = (step_loss * w_mask).sum() / w_mask.sum().clamp_min(1.0)
            with torch.no_grad():
                ade_all = (pred_agent_fut[..., :2] - gt_af[..., :2]).norm(dim=-1)
                wm_ade = (ade_all * valid_f.float()).sum() / valid_f.float().sum().clamp_min(1.0)
                mov_m = valid_f & (agent_cur[..., 10:11] > 0.5)
                wm_mov_ade = (ade_all * mov_m.float()).sum() / mov_m.float().sum().clamp_min(1.0) if mov_m.any() else wm_ade.new_zeros(())
        else:
            loss_wm = poses.new_zeros(())
            wm_ade = poses.new_zeros(())
            wm_mov_ade = poses.new_zeros(())

        # 3. Physical safety & driving scorer supervision (with BEV route compliance & 3x ped/static weight).
        gt_col, gt_off, col_w = compute_physical_safety_gt(
            poses.detach(),
            batch["boxes"],
            batch["bmask"],
            batch["drivable"],
            bev_image=bev_ch_last,
            gt_traj=gt_traj,
            use_bev_route_compliance=self.config.use_bev_route_compliance,
            ped_static_weight=self.config.ped_static_weight,
            return_weights=True,
        )
        gt_nc = (1.0 - gt_col).clamp(0.0, 1.0)
        gt_dac = torch.minimum(phys_mets["drivable_area_compliance"], (1.0 - gt_off).clamp(0.0, 1.0))
        tgt_phys = torch.stack(
            [
                gt_nc,
                gt_dac,
                phys_mets["time_to_collision_within_bound"],
                phys_mets["ego_progress"],
                phys_mets["comfort"],
            ],
            dim=-1,
        ).clamp(0.0, 1.0)
        eps_ls = float(self.config.label_smoothing)
        tgt_phys_ls = tgt_phys * (1.0 - eps_ls) + 0.5 * eps_ls if eps_ls > 0.0 else tgt_phys
        bce_phys = F.binary_cross_entropy_with_logits(phys_logits.float(), tgt_phys_ls, reduction="none")
        # Apply ped/static upweighting to collision (ch 0) & TTC (ch 2).
        phys_w = torch.ones_like(bce_phys)
        phys_w[..., 0] = col_w
        phys_w[..., 2] = col_w
        loss_phys = (bce_phys * phys_w).sum() / phys_w.sum().clamp_min(1.0)

        # 4. Expert-imitation soft-label preference loss across the 20 modes.
        with torch.no_grad():
            cand_ade = (poses.detach().float()[..., :2] - gt_traj.float()[:, None, :, :2]).norm(dim=-1).mean(dim=-1)  # [B, M]
            soft_tgt = F.softmax(-cand_ade / float(self.config.imit_temp), dim=-1)
        log_p = F.log_softmax(imit_logits.float(), dim=-1)
        loss_imit = -(soft_tgt * log_p).sum(dim=-1).mean()

        # 5. Expert stopping auxiliary head (gt displacement over 4s < 1.5m).
        gt_disp = gt_traj.float()[:, -1, :2].norm(dim=-1, keepdim=True)
        gt_stop = (gt_disp < 1.5).float()
        gt_stop_ls = gt_stop * (1.0 - eps_ls) + 0.5 * eps_ls if eps_ls > 0.0 else gt_stop
        loss_stop = F.binary_cross_entropy_with_logits(stop_logit.float(), gt_stop_ls)

        total = (
            loss_rec
            + loss_drift
            + loss_overlap
            + self.config.wm_agent_weight * loss_wm
            + self.config.phys_weight * loss_phys
            + self.config.imit_weight * loss_imit
            + self.config.stop_weight * loss_stop
        )

        with torch.no_grad():
            oracle_ade = cand_ade.min(dim=1).values.mean()
            # Combined inference score: log(phys) + 0.5 * log_softmax(imit)
            comb = torch.log(out["phys_scores"].clamp_min(1e-4)) + 0.5 * log_p
            sel_idx = comb.argmax(dim=1)
            b_idx = torch.arange(B, device=dev)
            sel_ade = cand_ade[b_idx, sel_idx].mean()
            sel_nc = gt_nc[b_idx, sel_idx].mean()
            sel_dac = gt_dac[b_idx, sel_idx].mean()
            stop_acc = ((torch.sigmoid(stop_logit.float()) > 0.5).float() == gt_stop).float().mean()

        metrics = {
            "total": total.detach(),
            "loss_rec": loss_rec.detach(),
            "loss_drift": loss_drift.detach(),
            "loss_overlap": loss_overlap.detach(),
            "loss_wm": loss_wm.detach(),
            "loss_phys": loss_phys.detach(),
            "loss_imit": loss_imit.detach(),
            "loss_stop": loss_stop.detach(),
            "wm_ade": wm_ade.detach(),
            "wm_mov_ade": wm_mov_ade.detach(),
            "oracle_ade": oracle_ade.detach(),
            "sel_ade": sel_ade.detach(),
            "sel_nc": sel_nc.detach(),
            "sel_dac": sel_dac.detach(),
            "stop_acc": stop_acc.detach(),
        }
        return total, metrics
