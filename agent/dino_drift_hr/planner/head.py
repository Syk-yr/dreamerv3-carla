"""One-step 20-mode segmented DinoDrift trajectory generator (zero World4Scorer dependency)."""
import math
from typing import Optional, Tuple

import torch
from torch import nn

from .blocks import assemble_segments, segment_starts, segmentize_full_modes
from .loss import pose_difference
from .prior import AnchorPrior
from .transformer import DriftTransformer, DriftTransformerSegMode

DEFAULT_XY_NORM_BOUNDS: Tuple[float, float, float, float] = (-1.1505, 46.6161, -24.3427, 49.5481)


def normalize_xy(xy: torch.Tensor, bounds: Tuple[float, float, float, float] = DEFAULT_XY_NORM_BOUNDS) -> torch.Tensor:
    x_min, x_span, y_min, y_span = bounds
    return torch.stack(
        ((xy[..., 0] - x_min) * (2.0 / x_span) - 1.0, (xy[..., 1] - y_min) * (2.0 / y_span) - 1.0),
        dim=-1,
    )


def compose_pose_residual(base_poses: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
    yaw = base_poses[..., 2:] + math.pi * residual[..., 2:].float().tanh()
    wrapped = torch.where(yaw.abs() <= math.pi, yaw, torch.atan2(yaw.sin(), yaw.cos()))
    return torch.cat((base_poses[..., :2] + residual[..., :2], wrapped), dim=-1)


class PriorSceneCrossAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        scene_dim = int(config.scene_dim)
        self.query = nn.Sequential(nn.Linear(16, scene_dim), nn.GELU(), nn.Linear(scene_dim, scene_dim))
        self.query_norm = nn.LayerNorm(scene_dim)
        self.scene_norm = nn.LayerNorm(scene_dim)
        self.attention = nn.MultiheadAttention(scene_dim, 4, batch_first=True)
        self.out = nn.Linear(scene_dim, int(config.hidden_dim))
        self.xy_norm_bounds = tuple(getattr(config, "xy_norm_bounds", DEFAULT_XY_NORM_BOUNDS))

    def forward(self, xy: torch.Tensor, scene: torch.Tensor) -> torch.Tensor:
        query = self.query(normalize_xy(xy, self.xy_norm_bounds).flatten(-2))
        scene = self.scene_norm(scene)
        attended = self.attention(self.query_norm(query), scene, scene, need_weights=False)[0]
        return self.out(query + attended)


class DinoDriftHead(nn.Module):
    """Generates 20 candidate 4.0s trajectories (8 poses @ 2Hz) conditioned on 64 scene tokens and 13D ego."""

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.xy_norm_bounds = tuple(getattr(config, "xy_norm_bounds", DEFAULT_XY_NORM_BOUNDS))
        self.prior = AnchorPrior(int(config.num_modes), getattr(config, "anchor_path", None))
        self.context = PriorSceneCrossAttention(config)
        self.scene_projection = nn.Linear(int(config.scene_dim), int(config.hidden_dim))
        self.ego_projection = nn.Linear(int(config.ego_dim), int(config.hidden_dim))
        self.condition_on_belief = bool(getattr(config, "condition_on_belief", True))
        if self.condition_on_belief:
            self.belief_projection = nn.Sequential(
                nn.LayerNorm(int(config.hr_feat_dim)),
                nn.Linear(int(config.hr_feat_dim), int(config.hidden_dim)),
            )
            nn.init.zeros_(self.belief_projection[-1].weight)
            nn.init.zeros_(self.belief_projection[-1].bias)
        else:
            self.belief_projection = None

        args = dict(
            depth=int(config.decoder_depth),
            hidden_dim=int(config.hidden_dim),
            heads=int(config.num_heads),
        )
        self.starts = segment_starts(8, int(config.action_len), int(config.action_overlap))
        if bool(config.is_seg_decoder):
            self.generator = DriftTransformerSegMode(
                **args,
                action_len=int(config.action_len),
                action_overlap=int(config.action_overlap),
                num_segments=len(self.starts),
            )
        else:
            self.generator = DriftTransformer(**args, output_dim=3)

    def forward(
        self,
        scene: torch.Tensor,
        ego: torch.Tensor,
        *,
        belief_feat: Optional[torch.Tensor] = None,
        compute_overlap: bool = False,
        prior_poses: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            scene: ``[B, 64, scene_dim]`` four-view DINOv2 scene tokens.
            ego: ``[B, ego_dim]`` (or ``[B, 1, ego_dim]``) ego status vector.
            belief_feat: Optional ``[B, 1536]`` RSSM belief feature for recurrent conditioning.
        Returns:
            poses: ``[B, M, 8, 3]`` candidate trajectories ``(x, y, yaw)`` in math frame.
            modes: ``[B, M, hidden_dim]`` per-mode latent descriptors.
            overlap_loss: scalar segment overlap consistency loss.
            prior: ``[B, M, 8, 3]`` sampled anchor prior poses.
        """
        if ego.ndim == 3:
            ego = ego[:, -1]
        cfg = self.config
        prior = self.prior.sample_poses(len(scene)) if prior_poses is None else prior_poses
        condition = self.context(prior[..., :2], scene)
        memory = self.scene_projection(scene)
        status = self.ego_projection(ego)
        if self.belief_projection is not None and belief_feat is not None:
            status = status + self.belief_projection(belief_feat.to(status.dtype))

        z = normalize_xy(prior[..., :2], self.xy_norm_bounds)
        overlap_loss = prior.new_zeros(())
        if bool(cfg.is_seg_decoder):
            segments = segmentize_full_modes(z, self.starts, int(cfg.action_len))
            residuals, modes = self.generator.forward_modes(segments, memory, status, condition, return_features=True)
            delta = assemble_segments(residuals, 8, int(cfg.action_len), int(cfg.action_overlap))
            if compute_overlap and len(self.starts) > 1 and int(cfg.action_overlap) > 0:
                prior_segments = segmentize_full_modes(prior, self.starts, int(cfg.action_len))
                segment_poses = compose_pose_residual(prior_segments, residuals)
                left = segment_poses[:, :, :-1, -int(cfg.action_overlap) :]
                right = segment_poses[:, :, 1:, : int(cfg.action_overlap)]
                overlap_loss = pose_difference(left, right).abs().mean()
        else:
            delta, modes = self.generator.forward_modes(z, memory, status, condition, return_features=True)
            delta = delta.reshape(*prior.shape[:-1], 3)

        poses = compose_pose_residual(prior, delta)
        return poses, modes, overlap_loss, prior
