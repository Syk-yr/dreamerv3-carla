"""Innovation 1: Multi-Rate Cross-Modal Belief Distillation (MR-CMBD).

Contains:
  * ``CameraToBeliefAdapter``: Lightweight 2-layer Cross-Attention translating 64 DINOv2 scene tokens
    + 13D ego status into the 8704D HR-v2 observation embedding ``e_cam`` (8192 spatial 4x4x512 + 512 state).
  * ``AuxBEVSemanticHead``: Training-only 32x32 BEV key semantic auxiliary decoder (stripped at inference).
  * ``MultiRateBeliefFilter``: Exact 5x 10Hz real-action prior rollouts (``img_step``) + 1x 2Hz visual
    Bayesian correction (``obs_step``) using the frozen HR-v2 RSSM.
  * ``MRCMBDLoss``: Mode-Covering forward KL ``KL(q_BEV || q_cam)`` + deterministic state alignment
    + embedding alignment + training-only 32x32 semantic BEV auxiliary loss.
"""
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from .hr_teacher import HRRSSM


class _CrossAttnBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, mlp_ratio: float = 2.0, dropout: float = 0.05):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_sa = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm_mlp = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )
        # Ego-conditioned FiLM modulation (zero-initialized residual).
        self.ego_film = nn.Linear(dim, 2 * dim)
        nn.init.zeros_(self.ego_film.weight)
        nn.init.zeros_(self.ego_film.bias)

    def forward(self, queries: torch.Tensor, scene: torch.Tensor, ego_cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.ego_film(ego_cond).chunk(2, dim=-1)
        q_mod = self.norm_q(queries) * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        kv = self.norm_kv(scene)
        queries = queries + self.cross_attn(q_mod, kv, kv, need_weights=False)[0]
        q_sa = self.norm_sa(queries)
        queries = queries + self.self_attn(q_sa, q_sa, q_sa, need_weights=False)[0]
        queries = queries + self.mlp(self.norm_mlp(queries))
        return queries


class AuxBEVSemanticHead(nn.Module):
    """Training-only lightweight 4x4 -> 32x32 semantic BEV decoder. Automatically dropped at inference."""

    def __init__(self, in_channels: int = 512, num_classes: int = 6):
        super().__init__()
        self.decoder = nn.Sequential(
            # 4x4 -> 8x8
            nn.ConvTranspose2d(in_channels, 192, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 192),
            nn.SiLU(),
            # 8x8 -> 16x16
            nn.ConvTranspose2d(192, 96, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            # 16x16 -> 32x32
            nn.ConvTranspose2d(96, 48, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, num_classes, kernel_size=3, padding=1),
        )

    def forward(self, spatial_4x4: torch.Tensor) -> torch.Tensor:
        return self.decoder(spatial_4x4)


class CameraToBeliefAdapter(nn.Module):
    """2-layer Cross-Attention mapping 64 scene tokens + 13D ego -> 8704D HR-v2 observation embedding.

    16 learned spatial queries align 1-to-1 with HR's ``ConvEncoder`` 4x4x512 feature map (8192D),
    plus 1 learned state query fused with ego MLP to match HR's 512D state embedding.
    """

    def __init__(
        self,
        *,
        scene_dim: int = 256,
        ego_dim: int = 13,
        belief_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 8,
        dropout: float = 0.05,
        cnn_channels: int = 512,
        state_embed_dim: int = 512,
        use_aux_bev_head: bool = True,
        aux_bev_channels: Sequence[int] = (0, 1, 4, 5, 13, 17),
    ):
        super().__init__()
        self.belief_dim = int(belief_dim)
        self.cnn_channels = int(cnn_channels)
        self.state_embed_dim = int(state_embed_dim)
        self.out_dim = 16 * self.cnn_channels + self.state_embed_dim  # 8192 + 512 = 8704
        self.aux_bev_channels = tuple(int(c) for c in aux_bev_channels)

        self.scene_in = nn.Linear(scene_dim, belief_dim) if scene_dim != belief_dim else nn.Identity()
        self.ego_encoder = nn.Sequential(
            nn.Linear(ego_dim, belief_dim),
            nn.LayerNorm(belief_dim),
            nn.SiLU(),
            nn.Linear(belief_dim, belief_dim),
            nn.LayerNorm(belief_dim),
        )
        # 16 spatial queries (4x4 BEV cells) + 1 global ego-state query = 17 queries.
        self.queries = nn.Parameter(torch.randn(1, 17, belief_dim) * 0.02)
        self.blocks = nn.ModuleList(
            [_CrossAttnBlock(belief_dim, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.spatial_proj = nn.Sequential(
            nn.LayerNorm(belief_dim),
            nn.Linear(belief_dim, cnn_channels),
            nn.SiLU(),
            nn.LayerNorm(cnn_channels, eps=1e-3),
        )
        self.state_proj = nn.Sequential(
            nn.LayerNorm(belief_dim * 2),
            nn.Linear(belief_dim * 2, state_embed_dim),
            nn.SiLU(),
            nn.LayerNorm(state_embed_dim, eps=1e-3),
        )
        self.aux_bev_head: Optional[AuxBEVSemanticHead] = (
            AuxBEVSemanticHead(cnn_channels, len(self.aux_bev_channels)) if use_aux_bev_head else None
        )

    def strip_aux_head(self) -> None:
        """Remove training-only 32x32 BEV semantic decoder for zero-overhead deployment."""
        self.aux_bev_head = None

    def forward(
        self,
        scene_tokens: torch.Tensor,
        ego_status: torch.Tensor,
        *,
        return_aux: bool = False,
        force_aux: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            scene_tokens: ``[B, 64, scene_dim]``
            ego_status: ``[B, 13]`` (or ``[B, 1, 13]``)
        Returns:
            embed: ``[B, 8704]`` HR-v2 observation embedding ``e_cam``
            aux_bev_logits: ``[B, K_aux, 32, 32]`` if ``return_aux and self.training and aux_bev_head is not None`` else ``None``
        """
        if ego_status.ndim == 3:
            ego_status = ego_status[:, -1]
        B = scene_tokens.shape[0]
        scene = self.scene_in(scene_tokens)
        ego_cond = self.ego_encoder(ego_status.float().to(scene.dtype))
        q = self.queries.expand(B, -1, -1).to(scene.dtype)
        for blk in self.blocks:
            q = blk(q, scene, ego_cond)

        spatial_tokens = self.spatial_proj(q[:, :16])  # [B, 16, 512]
        # Match HR ConvEncoder flatten order: [B, C=512, H=4, W=4] -> reshape(B, 8192).
        spatial_4x4 = spatial_tokens.transpose(1, 2).reshape(B, self.cnn_channels, 4, 4)
        cnn_embed = spatial_4x4.reshape(B, -1)

        state_in = torch.cat([q[:, 16], ego_cond], dim=-1)
        state_embed = self.state_proj(state_in)  # [B, 512]
        embed = torch.cat([cnn_embed, state_embed], dim=-1)  # [B, 8704]

        aux_logits = None
        if return_aux and (self.training or force_aux) and self.aux_bev_head is not None:
            aux_logits = self.aux_bev_head(spatial_4x4)
        return embed, aux_logits


class MultiRateBeliefFilter(nn.Module):
    """Multi-rate Bayesian filter bridging 10Hz RSSM dynamics and 2Hz visual observations.

    Over a 0.5s interval with 5 executed 10Hz real actions ``a_{t-5}, ..., a_{t-1}``:
      * 4 intermediate prior predictions: ``s <- img_step(s, a_k)`` for ``k = 0..3``
      * 1 visual Bayesian update: ``post_t, prior_t = obs_step(s, a_4, e_cam_t, is_first)``
      (which executes the 5th ``img_step`` internally with ``a_4`` and fuses ``e_cam_t``).
    Total: 5 exact 10Hz ``img_step`` transitions + 1 exact 2Hz ``obs_step`` correction.
    """

    def __init__(self, substeps: int = 5):
        super().__init__()
        if substeps < 1:
            raise ValueError(f"substeps must be >= 1, got {substeps}")
        self.substeps = int(substeps)

    def propagate_prior(
        self,
        dynamics: HRRSSM,
        prev_state: Dict[str, torch.Tensor],
        actions_10hz: torch.Tensor,
        *,
        sample: bool = False,
        straight_through: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Pure-action prior rollout for ``actions_10hz`` of shape ``[B, K, 2]``."""
        state = prev_state
        for k in range(actions_10hz.shape[1]):
            state = dynamics.img_step(state, actions_10hz[:, k], sample=sample, straight_through=straight_through)
        return state

    def step(
        self,
        dynamics: HRRSSM,
        prev_state: Optional[Dict[str, torch.Tensor]],
        actions_10hz: Optional[torch.Tensor],
        embed_2hz: torch.Tensor,
        is_first: torch.Tensor,
        *,
        sample: bool = False,
        straight_through: bool = True,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Execute one 2Hz multi-rate filter cycle (5x 10Hz real actions + 1x 2Hz visual correction).

        Args:
            dynamics: Frozen HR-v2 ``HRRSSM``.
            prev_state: Belief state at ``t - 5`` (or ``None`` on first frame).
            actions_10hz: ``[B, 5, 2]`` executed 10Hz real actions ``[acc, steer]`` between
                ``t - 5`` and ``t`` (or ``[B, 2]`` single-step / ``None`` on first frame).
            embed_2hz: ``[B, 8704]`` visual observation embedding ``e_cam_t``.
            is_first: ``[B]`` float/bool tensor marking episode starts.
        Returns:
            ``(post_t, prior_t)`` RSSM state dicts.
        """
        B = embed_2hz.shape[0]
        dev = embed_2hz.device
        first = is_first.to(device=dev, dtype=embed_2hz.dtype).reshape(B)

        if prev_state is None:
            prev_state = dynamics.initial(B, device=dev)
            first = torch.ones_like(first)

        if actions_10hz is None:
            last_action = torch.zeros((B, 2), device=dev, dtype=embed_2hz.dtype)
            return dynamics.obs_step(
                prev_state, last_action, embed_2hz, first, sample=sample, straight_through=straight_through
            )

        if actions_10hz.ndim == 2:
            return dynamics.obs_step(
                prev_state, actions_10hz, embed_2hz, first, sample=sample, straight_through=straight_through
            )

        K = actions_10hz.shape[1]
        state = prev_state
        # For samples with is_first=1, reset before intermediate prior steps as well.
        if torch.any(first > 0):
            init = dynamics.initial(B, device=dev)
            state = {}
            for key, val in prev_state.items():
                fr = first.reshape(B, *([1] * (val.ndim - 1)))
                state[key] = val * (1.0 - fr) + init[key] * fr

        # Run K - 1 intermediate 10Hz prior steps (4 steps when K=5), masked on is_first.
        if K > 1:
            keep = (1.0 - first).reshape(B, 1)
            for k in range(K - 1):
                a_k = actions_10hz[:, k] * keep
                next_s = dynamics.img_step(state, a_k, sample=sample, straight_through=straight_through)
                if torch.any(first > 0):
                    state = {
                        key: next_s[key] * (1.0 - first.reshape(B, *([1] * (next_s[key].ndim - 1))))
                        + state[key] * first.reshape(B, *([1] * (state[key].ndim - 1)))
                        for key in next_s
                    }
                else:
                    state = next_s

        # 5th step: obs_step runs the K-th img_step with actions_10hz[:, -1] AND applies visual correction.
        last_action = actions_10hz[:, -1]
        return dynamics.obs_step(
            state, last_action, embed_2hz, first, sample=sample, straight_through=straight_through
        )


def mode_covering_forward_kl(
    teacher_logit: torch.Tensor,
    student_logit: torch.Tensor,
    *,
    unimix_ratio: float = 0.01,
    free_nats: float = 0.0,
) -> torch.Tensor:
    """Mode-Covering Forward KL: ``KL(q_BEV(z | h, e_BEV) || q_cam(z | h_hat, e_cam))``.

    Minimizing forward KL forces the camera posterior to cover every probability mode supported by
    the privileged BEV posterior (crucial under occlusion / partial observability).
    """
    t_probs = F.softmax(teacher_logit.detach().float(), dim=-1)
    s_probs = F.softmax(student_logit.float(), dim=-1)
    if unimix_ratio > 0.0:
        K = t_probs.shape[-1]
        t_probs = t_probs * (1.0 - unimix_ratio) + unimix_ratio / K
        s_probs = s_probs * (1.0 - unimix_ratio) + unimix_ratio / K
    kl_per_sample = (t_probs * (t_probs.clamp_min(1e-8).log() - s_probs.clamp_min(1e-8).log())).sum(dim=(-2, -1))
    if free_nats > 0.0:
        kl_per_sample = torch.clamp(kl_per_sample, min=float(free_nats))
    return kl_per_sample.mean()


class MRCMBDLoss(nn.Module):
    """Joint MR-CMBD belief distillation loss."""

    def __init__(
        self,
        *,
        unimix_ratio: float = 0.01,
        free_nats: float = 0.5,
        kl_weight: float = 1.0,
        deter_weight: float = 1.0,
        embed_weight: float = 0.5,
        aux_bev_weight: float = 0.5,
        aux_bev_channels: Sequence[int] = (0, 1, 4, 5, 13, 17),
        aux_bev_res: int = 32,
    ):
        super().__init__()
        self.unimix_ratio = float(unimix_ratio)
        self.free_nats = float(free_nats)
        self.kl_weight = float(kl_weight)
        self.deter_weight = float(deter_weight)
        self.embed_weight = float(embed_weight)
        self.aux_bev_weight = float(aux_bev_weight)
        self.aux_bev_channels = tuple(int(c) for c in aux_bev_channels)
        self.aux_bev_res = int(aux_bev_res)

    def _aux_bev_loss(self, aux_logits: torch.Tensor, bev_hwc_uint8: torch.Tensor) -> torch.Tensor:
        # bev_hwc_uint8: [B, H, W, 18] -> select key channels -> downsample to 32x32
        ch_idx = torch.as_tensor(self.aux_bev_channels, device=bev_hwc_uint8.device, dtype=torch.long)
        target = bev_hwc_uint8[..., ch_idx].float()
        if target.max() > 1.5:
            target = target / 255.0
        target = target.permute(0, 3, 1, 2).contiguous()  # [B, K, H, W]
        if target.shape[-2:] != (self.aux_bev_res, self.aux_bev_res):
            target = F.adaptive_max_pool2d(target, (self.aux_bev_res, self.aux_bev_res))
        target = (target > 0.5).float()

        bce = F.binary_cross_entropy_with_logits(aux_logits.float(), target)
        probs = torch.sigmoid(aux_logits.float())
        inter = (probs * target).sum(dim=(-2, -1))
        denom = probs.sum(dim=(-2, -1)) + target.sum(dim=(-2, -1))
        dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
        return bce + 0.5 * dice.mean()

    def forward(
        self,
        *,
        student_post: Dict[str, torch.Tensor],
        teacher_post: Dict[str, torch.Tensor],
        student_embed: torch.Tensor,
        teacher_embed: torch.Tensor,
        aux_bev_logits: Optional[torch.Tensor] = None,
        bev_hwc_target: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        l_kl = mode_covering_forward_kl(
            teacher_post["logit"],
            student_post["logit"],
            unimix_ratio=self.unimix_ratio,
            free_nats=self.free_nats,
        )
        t_deter = teacher_post["deter"].detach().float()
        s_deter = student_post["deter"].float()
        l_deter = F.smooth_l1_loss(s_deter, t_deter) + (1.0 - F.cosine_similarity(s_deter, t_deter, dim=-1).mean())

        t_emb = teacher_embed.detach().float()
        s_emb = student_embed.float()
        l_embed = F.smooth_l1_loss(s_emb, t_emb) + (1.0 - F.cosine_similarity(s_emb, t_emb, dim=-1).mean())

        l_aux = student_embed.new_zeros(())
        if aux_bev_logits is not None and bev_hwc_target is not None and self.aux_bev_weight > 0.0:
            l_aux = self._aux_bev_loss(aux_bev_logits, bev_hwc_target)

        total = (
            self.kl_weight * l_kl
            + self.deter_weight * l_deter
            + self.embed_weight * l_embed
            + self.aux_bev_weight * l_aux
        )
        metrics = {
            "mrcmbd_total": total.detach(),
            "mrcmbd_kl": l_kl.detach(),
            "mrcmbd_deter": l_deter.detach(),
            "mrcmbd_embed": l_embed.detach(),
            "mrcmbd_aux_bev": l_aux.detach(),
            "deter_cos": F.cosine_similarity(s_deter, t_deter, dim=-1).mean().detach(),
            "embed_cos": F.cosine_similarity(s_emb, t_emb, dim=-1).mean().detach(),
        }
        return total, metrics
