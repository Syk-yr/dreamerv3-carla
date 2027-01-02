"""Unified DinoDrift-HR Model (Stage-1 Zero-W4S + Stage-2 MR-CMBD & CLIV-Scorer + Closed-Loop Inference).

Zero World4Scorer dependency throughout.
"""
from typing import Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from .belief_adapter import CameraToBeliefAdapter, MRCMBDLoss, MultiRateBeliefFilter
from .cliv_scorer import CLIVScorer, compute_physical_safety_gt
from .config import DinoDriftHRConfig
from .encoder import FourViewEncoder, load_visual_backbone_weights
from .hr_teacher import HRv2WorldModelCore, load_hr_v2_teacher
from .physical_metrics import (
    PHYS_METRIC_NAMES,
    build_physical_positive_pool,
    composite_physical_score,
    label_candidates_physical,
)
from .planner import DinoDriftHead, matched_trajectory_loss, normalize_xy


def _unpack_bev18_bits_torch(bev_bits: torch.Tensor) -> torch.Tensor:
    """Bit-exact GPU equivalent of ``unpack_bev18_bits``: ``(..., 128, 128, 3)`` uint8 -> ``(..., 128, 128, 18)`` uint8 ``{0, 255}``."""
    shifts = torch.arange(7, -1, -1, device=bev_bits.device, dtype=torch.uint8)
    bits = ((bev_bits.unsqueeze(-1) >> shifts) & 1).flatten(-2)[..., :18]
    return bits * 255


class PhysSafetyScorerHead(nn.Module):
    """Lightweight Stage-1 built-in physical safety & driving scorer (zero W4S).

    Predicts 5 physical subscore logits ``(NC, DAC, TTC, EP, Comfort)`` for each of the M=20
    candidates from mode descriptors, candidate trajectory geometry, and pooled scene tokens.
    Enables Stage-1 standalone closed-loop evaluation as a zero-W4S CRZR baseline.
    """

    def __init__(self, hidden_dim: int = 192, scene_dim: int = 256, xy_norm_bounds=None):
        super().__init__()
        self.xy_norm_bounds = xy_norm_bounds
        self.scene_proj = nn.Sequential(nn.LayerNorm(scene_dim), nn.Linear(scene_dim, hidden_dim))
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2 + 16),
            nn.Linear(hidden_dim * 2 + 16, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(PHYS_METRIC_NAMES)),
        )

    def forward(self, modes: torch.Tensor, poses: torch.Tensor, scene: torch.Tensor) -> torch.Tensor:
        B, M = poses.shape[:2]
        xy_norm = normalize_xy(poses[..., :2], self.xy_norm_bounds).flatten(-2) if self.xy_norm_bounds else poses[..., :2].flatten(-2)
        scene_ctx = self.scene_proj(scene.mean(dim=1))[:, None].expand(B, M, -1)
        feat = torch.cat([modes, scene_ctx, xy_norm.to(modes.dtype)], dim=-1)
        return self.head(feat)


class DinoDriftHRModel(nn.Module):
    """End-to-end vision-only multi-modal planner grounded in 42m BEV geometry & HR-v2 latent dynamics."""

    def __init__(
        self,
        config: DinoDriftHRConfig,
        *,
        hr_teacher: Optional[HRv2WorldModelCore] = None,
        load_visual_warmstart: bool = False,
        use_hr_teacher: bool = True,
        use_phys_scorer: bool = True,
    ):
        super().__init__()
        config.validate()
        self.config = config
        self.use_hr_teacher = bool(use_hr_teacher)

        self.vision = FourViewEncoder(config, official_pretrained=False)
        if load_visual_warmstart and config.visual_warmstart_path:
            load_visual_backbone_weights(self.vision, config.visual_warmstart_path, strict=False)

        self.planner = DinoDriftHead(config)
        self.belief_adapter = CameraToBeliefAdapter(
            scene_dim=config.scene_dim,
            ego_dim=config.ego_dim,
            belief_dim=config.belief_dim,
            num_layers=config.belief_num_layers,
            num_heads=config.belief_num_heads,
            dropout=config.belief_dropout,
            cnn_channels=512,
            state_embed_dim=config.hr_embed_mlp_dim,
            use_aux_bev_head=config.use_aux_bev_head,
            aux_bev_channels=config.aux_bev_channels,
        )
        self.belief_filter = MultiRateBeliefFilter(substeps=config.multirate_substeps)
        self.cliv_scorer = CLIVScorer(
            horizon=config.cliv_horizon,
            discount=config.hr_discount,
            beta_epist=config.cliv_beta_epist,
            value_shift=config.cliv_value_shift,
            feat_dim=config.hr_feat_dim,
            wheelbase=config.cliv_wheelbase,
            max_steer_rad=config.cliv_max_steer_rad,
            max_accel=config.cliv_max_accel,
            max_decel=config.cliv_max_decel,
            use_kinematic_residual=config.cliv_use_kinematic_residual,
            b2d_horizons=config.hr_b2d_horizons,
            imag_latent_weight=config.cliv_imag_latent_weight,
            imag_q_weight=config.cliv_imag_q_weight,
            imag_b2d_weight=config.cliv_imag_b2d_weight,
            dual_gate_mode=config.cliv_dual_gate_mode,
        )
        # Lightweight Stage-1 built-in physical safety & driving scorer (NC/DAC/TTC/EP/Comfort).
        self.phys_scorer = PhysSafetyScorerHead(
            hidden_dim=config.hidden_dim,
            scene_dim=config.scene_dim,
            xy_norm_bounds=config.xy_norm_bounds,
        ) if use_phys_scorer else None
        # Stage-1 self-supervised +2s DINOv2 future feature predictor (training-only).
        self.future_dino_head: Optional[nn.Module] = nn.Sequential(
            nn.LayerNorm(config.scene_dim + config.hidden_dim),
            nn.Linear(config.scene_dim + config.hidden_dim, 384),
            nn.GELU(),
            nn.Linear(384, config.future_dino_dim),
        )

        # Frozen HR-v2 world model core (optional during standalone Stage-1 zero-W4S training).
        if hr_teacher is not None:
            self.hr_teacher: Optional[HRv2WorldModelCore] = hr_teacher
        elif self.use_hr_teacher:
            self.hr_teacher = load_hr_v2_teacher(
                ckpt_path=config.hr_ckpt_path,
                config_path=config.hr_config_path,
                freeze=True,
            )
        else:
            self.hr_teacher = None
        self.freeze_hr_teacher()

        self.mrcmbd_loss = MRCMBDLoss(
            free_nats=config.kl_free_nats,
            kl_weight=config.loss_kl_weight,
            deter_weight=config.loss_deter_weight,
            embed_weight=config.loss_embed_weight,
            aux_bev_weight=config.loss_aux_bev_weight,
            aux_bev_channels=config.aux_bev_channels,
            aux_bev_res=config.aux_bev_res,
        )

    def freeze_hr_teacher(self) -> None:
        if self.hr_teacher is not None:
            self.hr_teacher.eval().requires_grad_(False)

    def strip_training_heads(self) -> None:
        """Drop training-only 32x32 BEV semantic head and +2s DINO readout for zero-overhead inference."""
        self.belief_adapter.strip_aux_head()
        self.future_dino_head = None

    @staticmethod
    def _bev_aux_loss_from_target(aux_logits: torch.Tensor, target_32x32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """BCE + soft Dice loss on pre-pooled ``[B, K, 32, 32]`` binary BEV targets, plus mean IoU."""
        tgt = target_32x32.float()
        if tgt.max() > 1.5:
            tgt = tgt / 255.0
        tgt = (tgt > 0.5).float()
        logits = aux_logits.float()
        bce = F.binary_cross_entropy_with_logits(logits, tgt)
        probs = torch.sigmoid(logits)
        inter = (probs * tgt).sum(dim=(-2, -1))
        denom = probs.sum(dim=(-2, -1)) + tgt.sum(dim=(-2, -1))
        dice = 1.0 - (2.0 * inter + 1.0) / (denom + 1.0)
        with torch.no_grad():
            pred_bin = (probs > 0.5).float()
            i_hard = (pred_bin * tgt).sum(dim=(0, 2, 3))
            u_hard = ((pred_bin + tgt) > 0.5).float().sum(dim=(0, 2, 3))
            valid = u_hard > 0
            mean_iou = (i_hard[valid] / u_hard[valid]).mean() if valid.any() else probs.new_zeros(())
        return bce + 0.5 * dice.mean(), mean_iou

    def forward_stage1(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Stage-1 training step (ZERO World4Scorer, standalone or HR-teacher-assisted).

        Supervises:
          1. Multi-modal trajectory generation via physical-safety multi-positive pool (GT + safe
             distinct modes from ``boxes_sidecar + drivable_sidecar``) + ``matched_trajectory_loss``
             (``loss_rec`` + ``loss_drift`` + ``loss_overlap``).
          2. Real 42m BEV geometry auxiliary supervision (``AuxBEVSemanticHead`` -> 32x32 6-ch BEV,
             ``loss_bev_aux``, training-only zero inference overhead).
          3. Self-supervised ``+2s`` DINOv2 future feature regularization (``b2d_bank_f2s.pt``,
             ``loss_future_2s``).
          4. Lightweight built-in physical safety & driving scorer ``PhysSafetyScorerHead`` predicting
             ``(NC, DAC, TTC, EP, Comfort)`` on the 20 candidates (``loss_phys_score``).
        """
        self.freeze_hr_teacher()
        images = batch["image"]               # [B, 4, 3, H, W]
        ego = batch["ego_status"]             # [B, 13] or [B, 1, 13]
        gt_traj = batch["gt_trajectory"]      # [B, 8, 3]
        ego_2d = ego[:, -1] if ego.ndim == 3 else ego
        ego_speed = ego_2d[:, 3]
        B = images.shape[0]
        dev = images.device

        scene = self.vision(images)
        cam_embed, aux_bev_logits = self.belief_adapter(scene, ego_2d, return_aux=True)

        # Optional HR teacher belief/embed alignment if hr_teacher + full bev_image are provided.
        teacher_embed = None
        belief_feat = None
        if self.hr_teacher is not None and "bev_image" in batch and "hr_state" in batch:
            with torch.no_grad():
                teacher_embed = self.hr_teacher.encode_bev(batch["bev_image"], batch["hr_state"])
            is_first = batch.get("is_first", torch.ones(B, device=dev))
            cam_post, _ = self.belief_filter.step(
                self.hr_teacher.dynamics,
                prev_state=None,
                actions_10hz=None,
                embed_2hz=cam_embed,
                is_first=is_first,
                sample=False,
                straight_through=True,
            )
            belief_feat = self.hr_teacher.dynamics.get_feat(cam_post)

        poses, modes, overlap_loss, prior = self.planner(
            scene, ego_2d, belief_feat=belief_feat, compute_overlap=True
        )

        # 1. Build zero-W4S physically safe multi-positive pool & exact physical candidate labels.
        has_phys = ("boxes" in batch) and ("bmask" in batch) and ("drivable" in batch)
        if has_phys:
            positives, pos_weights, phys_mets = build_physical_positive_pool(
                gt_traj=gt_traj,
                candidates=poses.detach(),
                boxes=batch["boxes"],
                bmask=batch["bmask"],
                drive=batch["drivable"],
                max_extra=4,
            )
        else:
            positives = gt_traj[:, None]
            pos_weights = torch.ones((B, 1), device=dev, dtype=torch.float32)
            phys_mets = None

        loss_rec, loss_drift, rec_info, gt_idx = matched_trajectory_loss(
            poses,
            positives,
            pos_weights,
            prior=prior,
            rec_weight=self.config.stage1_rec_weight,
            drift_weight=self.config.stage1_drift_weight,
            temperatures=self.config.stage1_temperatures,
        )

        # 2. +2s self-supervised DINOv2 future feature regularization.
        loss_f2s = poses.new_zeros(())
        if self.future_dino_head is not None and "future_dino_2s" in batch:
            scene_pool = scene.mean(dim=1)
            gt_mode_feat = modes[torch.arange(B, device=dev), gt_idx]
            pred_f2s = self.future_dino_head(torch.cat([scene_pool, gt_mode_feat], dim=-1))
            tgt_f2s = batch["future_dino_2s"].float()
            f_valid = batch.get("future_dino_valid", torch.ones(B, device=dev, dtype=torch.bool)).bool()
            if f_valid.any():
                cos = F.cosine_similarity(pred_f2s[f_valid].float(), tgt_f2s[f_valid], dim=-1)
                loss_f2s = (1.0 - cos).mean()

        # 3. Real 42m 32x32 6-channel BEV semantic auxiliary loss (train-only, zero inference overhead).
        loss_bev_aux = poses.new_zeros(())
        bev_aux_iou = poses.new_zeros(())
        if aux_bev_logits is not None:
            if "aux_bev_32x32" in batch:
                loss_bev_aux, bev_aux_iou = self._bev_aux_loss_from_target(aux_bev_logits, batch["aux_bev_32x32"])
            elif "bev_image" in batch:
                ch_idx = torch.as_tensor(self.config.aux_bev_channels, device=dev, dtype=torch.long)
                tgt = batch["bev_image"][..., ch_idx].float().permute(0, 3, 1, 2).contiguous()
                tgt = F.adaptive_max_pool2d(tgt, (self.config.aux_bev_res, self.config.aux_bev_res))
                loss_bev_aux, bev_aux_iou = self._bev_aux_loss_from_target(aux_bev_logits, tgt)

        # Optional HR-BEV embed alignment if hr_teacher active.
        loss_embed = poses.new_zeros(())
        if teacher_embed is not None:
            loss_embed = F.smooth_l1_loss(cam_embed.float(), teacher_embed.detach().float()) + (
                1.0 - F.cosine_similarity(cam_embed.float(), teacher_embed.detach().float(), dim=-1).mean()
            )

        # 4. Built-in physical safety & driving scorer loss (NC, DAC, TTC, EP, Comfort).
        loss_phys_score = poses.new_zeros(())
        phys_logits = self.phys_scorer(modes.detach(), poses.detach(), scene.detach())
        sel_score_probs = torch.sigmoid(phys_logits.float())
        sel_scores = composite_physical_score(sel_score_probs)
        if phys_mets is not None:
            tgt_5 = torch.stack([phys_mets[name] for name in PHYS_METRIC_NAMES], dim=-1).float()
            loss_phys_score = F.binary_cross_entropy_with_logits(phys_logits.float(), tgt_5)

        total = (
            loss_rec
            + loss_drift
            + self.config.stage1_overlap_weight * overlap_loss
            + self.config.stage1_future_dino_weight * loss_f2s
            + self.config.loss_aux_bev_weight * loss_bev_aux
            + self.config.stage1_embed_align_weight * loss_embed
            + 0.5 * loss_phys_score
        )

        with torch.no_grad():
            ade_all = (poses[..., :2].float() - gt_traj[:, None, :, :2].float()).norm(dim=-1).mean(dim=-1)  # [B, M]
            fde_all = (poses[:, :, -1, :2].float() - gt_traj[:, None, -1, :2].float()).norm(dim=-1)
            oracle_min_ade = ade_all.min(dim=1).values.mean()
            oracle_min_fde = fde_all.min(dim=1).values.mean()
            best_m = sel_scores.argmax(dim=1)
            b_idx = torch.arange(B, device=dev)
            selected_ade = ade_all[b_idx, best_m].mean()
            extra_pos_mean = (pos_weights[:, 1:] > 0).float().sum(dim=1).mean() if pos_weights.shape[1] > 1 else poses.new_zeros(())
            sel_nc = phys_mets["no_at_fault_collisions"][b_idx, best_m].mean() if phys_mets is not None else poses.new_ones(())
            sel_dac = phys_mets["drivable_area_compliance"][b_idx, best_m].mean() if phys_mets is not None else poses.new_ones(())
            sel_phys = phys_mets["phys_score"][b_idx, best_m].mean() if phys_mets is not None else poses.new_ones(())

        metrics = {
            "stage1_total": total.detach(),
            "loss_rec": loss_rec.detach(),
            "loss_drift": loss_drift.detach(),
            "loss_overlap": overlap_loss.detach(),
            "loss_future_2s": loss_f2s.detach(),
            "loss_bev_aux": loss_bev_aux.detach(),
            "loss_phys_score": loss_phys_score.detach(),
            "loss_embed": loss_embed.detach(),
            "oracle_ade": oracle_min_ade.detach(),
            "oracle_fde": oracle_min_fde.detach(),
            "selected_ade": selected_ade.detach(),
            "selected_nc": sel_nc.detach(),
            "selected_dac": sel_dac.detach(),
            "selected_phys": sel_phys.detach(),
            "bev_aux_iou": bev_aux_iou.detach(),
            "extra_pos_mean": extra_pos_mean.detach(),
        }
        return total, metrics

    @torch.no_grad()
    def infer_stage1(self, images: torch.Tensor, ego_status: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Standalone Stage-1 zero-W4S closed-loop inference using built-in ``PhysSafetyScorerHead``."""
        ego_2d = ego_status[:, -1] if ego_status.ndim == 3 else ego_status
        scene = self.vision(images)
        poses, modes, _, _ = self.planner(scene, ego_2d, belief_feat=None, compute_overlap=False)
        phys_logits = self.phys_scorer(modes, poses, scene)
        probs = torch.sigmoid(phys_logits.float())
        scores = composite_physical_score(probs)
        best_idx = torch.argmax(scores, dim=-1)
        best_traj = poses[torch.arange(len(poses), device=poses.device), best_idx]
        return {
            "best_trajectory": best_traj,
            "best_index": best_idx,
            "candidates": poses,
            "phys_scores": scores,
            "phys_probs": probs,
        }

    def forward_stage2(
        self,
        batch: Dict[str, torch.Tensor],
        *,
        compute_val_metrics: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Stage-2 MR-CMBD + CLIV-Scorer training step (supports both raw 4-Cam images and frozen Stage-1 cache)."""
        if self.hr_teacher is None:
            raise RuntimeError("Stage-2 requires an HR-v2 teacher (use_hr_teacher=True)")
        self.freeze_hr_teacher()
        ego = batch["ego_status"]             # [B, 13]
        bev_cur = batch["bev_image"]          # [B, 128, 128, 18]
        hr_state_cur = batch["hr_state"]      # [B, 10]
        ego_2d = ego[:, -1] if ego.ndim == 3 else ego
        B = ego_2d.shape[0]
        dev = ego_2d.device
        ego_speed = ego_2d[:, 3]
        is_first = batch.get("is_first", torch.ones(B, device=dev))

        seq_extra_metrics: Dict[str, torch.Tensor] = {}
        if "seq_scene" in batch and "seq_ego_status" in batch and "seq_actions_10hz" in batch:
            # Multi-step (L >= 2, e.g. L=4 / 2.0s) real multi-rate recurrent Bayesian filtering with truncated BPTT.
            seq_scene = batch["seq_scene"].to(device=dev, dtype=ego_2d.dtype)            # [B, L, 64, 256]
            if self.training and float(self.config.scene_noise_std) > 0.0:
                seq_scene = seq_scene + torch.randn_like(seq_scene) * float(self.config.scene_noise_std)
            seq_ego = batch["seq_ego_status"].to(device=dev, dtype=ego_2d.dtype)         # [B, L, 13]
            seq_hr_state = batch["seq_hr_state"].to(device=dev)                          # [B, L, 10]
            seq_actions = batch["seq_actions_10hz"].to(device=dev)                       # [B, L-1, 5, 2]
            L = seq_scene.shape[1]
            seq_is_first = batch.get(
                "seq_is_first",
                torch.cat([torch.ones((B, 1), device=dev), torch.zeros((B, L - 1), device=dev)], dim=1),
            ).to(device=dev, dtype=torch.float32)                                        # [B, L]
            seq_valid = batch.get("seq_valid", torch.ones((B, L), device=dev)).to(device=dev, dtype=torch.float32)
            if "seq_bev_image" in batch:
                seq_bev = batch["seq_bev_image"].to(device=dev)                          # [B, L, 128, 128, 18]
            elif "seq_bev_bits" in batch:
                seq_bev = _unpack_bev18_bits_torch(batch["seq_bev_bits"].to(device=dev)) # [B, L, 128, 128, 18]
            else:
                raise KeyError("Sequence Stage-2 batch requires 'seq_bev_bits' or 'seq_bev_image'")
            scene = seq_scene[:, -1]

            # 1. Frozen HR-v2 teacher L-step multi-rate rollout (strictly no_grad, zero teacher grad).
            with torch.no_grad():
                t_embeds = self.hr_teacher.encode_bev(
                    seq_bev.reshape(B * L, 128, 128, 18),
                    seq_hr_state.reshape(B * L, 10),
                ).reshape(B, L, -1)
                teacher_posts = []
                t_state = None
                for tau in range(L):
                    if tau == 0:
                        t_state, _ = self.belief_filter.step(
                            self.hr_teacher.dynamics,
                            None,
                            None,
                            t_embeds[:, 0],
                            torch.ones(B, device=dev),
                            sample=False,
                            straight_through=False,
                        )
                    else:
                        t_state, _ = self.belief_filter.step(
                            self.hr_teacher.dynamics,
                            t_state,
                            seq_actions[:, tau - 1],
                            t_embeds[:, tau],
                            seq_is_first[:, tau],
                            sample=False,
                            straight_through=False,
                        )
                    teacher_posts.append(t_state)
                teacher_post = teacher_posts[-1]
                teacher_embed = t_embeds[:, -1]

            # 2. Student belief_adapter batched over prefix frames + terminal frame with aux_bev head.
            if L > 1:
                prefix_embeds, _ = self.belief_adapter(
                    seq_scene[:, :-1].reshape(B * (L - 1), seq_scene.shape[2], seq_scene.shape[3]),
                    seq_ego[:, :-1].reshape(B * (L - 1), seq_ego.shape[2]),
                    return_aux=False,
                )
                prefix_embeds = prefix_embeds.reshape(B, L - 1, -1)
            else:
                prefix_embeds = None
            cam_embed, aux_bev_logits = self.belief_adapter(
                scene, ego_2d, return_aux=True, force_aux=compute_val_metrics
            )
            s_embeds = torch.cat([prefix_embeds, cam_embed.unsqueeze(1)], dim=1) if prefix_embeds is not None else cam_embed.unsqueeze(1)

            # 3. Student L-step multi-rate recurrent Bayesian filtering (truncated BPTT through frozen p_phi).
            student_posts = []
            s_state = None
            for tau in range(L):
                if tau == 0:
                    s_state, _ = self.belief_filter.step(
                        self.hr_teacher.dynamics,
                        None,
                        None,
                        s_embeds[:, 0],
                        torch.ones(B, device=dev),
                        sample=False,
                        straight_through=True,
                    )
                else:
                    s_state, _ = self.belief_filter.step(
                        self.hr_teacher.dynamics,
                        s_state,
                        seq_actions[:, tau - 1],
                        s_embeds[:, tau],
                        seq_is_first[:, tau],
                        sample=False,
                        straight_through=True,
                    )
                student_posts.append(s_state)
            student_post = student_posts[-1]

            # 4. Terminal-frame full MR-CMBD loss (100% apples-to-apples metrics with v2) + masked intermediate alignment.
            loss_mrcmbd_term, mrcmbd_metrics = self.mrcmbd_loss(
                student_post=student_post,
                teacher_post=teacher_post,
                student_embed=cam_embed,
                teacher_embed=teacher_embed,
                aux_bev_logits=aux_bev_logits,
                bev_hwc_target=bev_cur,
            )

            inter_w = float(self.config.seq_inter_weight)
            loss_inter = ego_2d.new_zeros(())
            if L > 1 and inter_w > 0.0:
                unimix = self.mrcmbd_loss.unimix_ratio
                free_nats = self.mrcmbd_loss.free_nats
                inter_num = ego_2d.new_zeros(())
                inter_den = ego_2d.new_zeros(())
                dcos_num = ego_2d.new_zeros(())
                dcos_den = ego_2d.new_zeros(())
                for tau in range(L - 1):
                    v_mask = seq_valid[:, tau]  # [B] in {0, 1}
                    if not torch.any(v_mask > 0.5):
                        continue
                    t_p = F.softmax(teacher_posts[tau]["logit"].detach().float(), dim=-1)
                    s_p = F.softmax(student_posts[tau]["logit"].float(), dim=-1)
                    if unimix > 0.0:
                        K_cls = t_p.shape[-1]
                        t_p = t_p * (1.0 - unimix) + unimix / K_cls
                        s_p = s_p * (1.0 - unimix) + unimix / K_cls
                    kl_ps = (t_p * (t_p.clamp_min(1e-8).log() - s_p.clamp_min(1e-8).log())).sum(dim=(-2, -1))
                    if free_nats > 0.0:
                        kl_ps = torch.clamp(kl_ps, min=float(free_nats))

                    t_d = teacher_posts[tau]["deter"].detach().float()
                    s_d = student_posts[tau]["deter"].float()
                    d_cos = F.cosine_similarity(s_d, t_d, dim=-1)
                    det_ps = F.smooth_l1_loss(s_d, t_d, reduction="none").mean(dim=-1) + (1.0 - d_cos)

                    t_e = t_embeds[:, tau].detach().float()
                    s_e = s_embeds[:, tau].float()
                    emb_ps = F.smooth_l1_loss(s_e, t_e, reduction="none").mean(dim=-1) + (
                        1.0 - F.cosine_similarity(s_e, t_e, dim=-1)
                    )

                    step_ps = (
                        self.mrcmbd_loss.kl_weight * kl_ps
                        + self.mrcmbd_loss.deter_weight * det_ps
                        + self.mrcmbd_loss.embed_weight * emb_ps
                    )
                    inter_num = inter_num + (step_ps * v_mask).sum()
                    inter_den = inter_den + v_mask.sum()
                    # Track intermediate deter_cos only on non-reset recurrent steps (tau >= 1 & is_first == 0).
                    rec_mask = v_mask * (1.0 - seq_is_first[:, tau])
                    if torch.any(rec_mask > 0.5):
                        dcos_num = dcos_num + (d_cos.detach() * rec_mask).sum()
                        dcos_den = dcos_den + rec_mask.sum()
                loss_inter = inter_num / inter_den.clamp_min(1.0)
                seq_extra_metrics["seq_inter_mrcmbd"] = loss_inter.detach()
                seq_extra_metrics["seq_valid_frac"] = seq_valid.mean().detach()
                if dcos_den.item() > 0:
                    seq_extra_metrics["seq_inter_deter_cos"] = (dcos_num / dcos_den).detach()

            loss_mrcmbd = loss_mrcmbd_term + inter_w * loss_inter
        else:
            if "scene" in batch:
                scene = batch["scene"].to(device=dev, dtype=ego_2d.dtype)
            else:
                scene = self.vision(batch["image"])
            cam_embed, aux_bev_logits = self.belief_adapter(
                scene, ego_2d, return_aux=True, force_aux=compute_val_metrics
            )

            with torch.no_grad():
                teacher_embed = self.hr_teacher.encode_bev(bev_cur, hr_state_cur)
                if "prev_bev_image" in batch and "prev_hr_state" in batch and "actions_10hz" in batch:
                    prev_t_embed = self.hr_teacher.encode_bev(batch["prev_bev_image"], batch["prev_hr_state"])
                    init0 = self.hr_teacher.dynamics.initial(B, device=dev)
                    zero_a = torch.zeros((B, 2), device=dev, dtype=prev_t_embed.dtype)
                    prev_teacher_state, _ = self.hr_teacher.dynamics.obs_step(
                        init0, zero_a, prev_t_embed, torch.ones(B, device=dev), sample=False, straight_through=False
                    )
                    actions_10hz = batch["actions_10hz"]
                    if "bev_seq_10hz" in batch and "hr_state_seq_10hz" in batch:
                        t_state = prev_teacher_state
                        for k in range(actions_10hz.shape[1]):
                            e_k = self.hr_teacher.encode_bev(batch["bev_seq_10hz"][:, k], batch["hr_state_seq_10hz"][:, k])
                            t_state, _ = self.hr_teacher.dynamics.obs_step(
                                t_state, actions_10hz[:, k], e_k, torch.zeros(B, device=dev), sample=False, straight_through=False
                            )
                        teacher_post = t_state
                    else:
                        teacher_post, _ = self.belief_filter.step(
                            self.hr_teacher.dynamics,
                            prev_teacher_state,
                            actions_10hz,
                            teacher_embed,
                            is_first,
                            sample=False,
                            straight_through=False,
                        )
                else:
                    prev_teacher_state = None
                    actions_10hz = None
                    teacher_post, _ = self.belief_filter.step(
                        self.hr_teacher.dynamics,
                        None,
                        None,
                        teacher_embed,
                        torch.ones(B, device=dev),
                        sample=False,
                        straight_through=False,
                    )

            prev_student_state = None
            if prev_teacher_state is not None:
                if "prev_scene" in batch and "prev_ego_status" in batch:
                    prev_scene = batch["prev_scene"].to(device=dev, dtype=ego_2d.dtype)
                    prev_cam_embed, _ = self.belief_adapter(prev_scene, batch["prev_ego_status"], return_aux=False)
                    prev_student_state, _ = self.belief_filter.step(
                        self.hr_teacher.dynamics,
                        None,
                        None,
                        prev_cam_embed,
                        torch.ones(B, device=dev),
                        sample=False,
                        straight_through=True,
                    )
                elif "prev_image" in batch and "prev_ego_status" in batch:
                    prev_scene = self.vision(batch["prev_image"])
                    prev_cam_embed, _ = self.belief_adapter(prev_scene, batch["prev_ego_status"], return_aux=False)
                    prev_student_state, _ = self.belief_filter.step(
                        self.hr_teacher.dynamics,
                        None,
                        None,
                        prev_cam_embed,
                        torch.ones(B, device=dev),
                        sample=False,
                        straight_through=True,
                    )
                else:
                    prev_student_state = {k: v.detach() for k, v in prev_teacher_state.items()}

            student_post, _ = self.belief_filter.step(
                self.hr_teacher.dynamics,
                prev_student_state,
                actions_10hz,
                cam_embed,
                is_first if prev_student_state is not None else torch.ones(B, device=dev),
                sample=False,
                straight_through=True,
            )

            loss_mrcmbd, mrcmbd_metrics = self.mrcmbd_loss(
                student_post=student_post,
                teacher_post=teacher_post,
                student_embed=cam_embed,
                teacher_embed=teacher_embed,
                aux_bev_logits=aux_bev_logits,
                bev_hwc_target=bev_cur,
            )

        if "candidates" in batch:
            candidates = batch["candidates"].to(device=dev, dtype=torch.float32)
        else:
            with torch.no_grad():
                belief_feat = self.hr_teacher.dynamics.get_feat(student_post).detach()
                candidates, _, _, _ = self.planner(scene.detach(), ego_2d, belief_feat=belief_feat, compute_overlap=False)

        cand_actions = self.cliv_scorer.kinematic_bridge(candidates, ego_speed=ego_speed)
        loss_imag, imag_metrics, imag_aux = self.cliv_scorer.counterfactual_imagination_loss(
            self.hr_teacher,
            student_post,
            teacher_post,
            cand_actions,
            return_aux=True,
        )

        # Reuse bit-exact detached student & teacher rollouts to avoid 2x redundant H=30 world-model unrolls.
        cliv_out = self.cliv_scorer.evaluate_rollout(
            self.hr_teacher,
            imag_aux["student_feats"],
            imag_aux["student_ent"],
            apply_safety_anchor=True,
        )
        loss_safety = ego_2d.new_zeros(())
        safety_metrics: Dict[str, torch.Tensor] = {}
        if "boxes" in batch and "bmask" in batch:
            gt_col, gt_off, col_w = compute_physical_safety_gt(
                candidates,
                batch["boxes"],
                batch["bmask"],
                batch.get("drivable"),
                bev_image=bev_cur,
                gt_traj=batch.get("gt_trajectory"),
                use_bev_route_compliance=self.config.cliv_use_bev_route_compliance,
                bev_route_gt_thresh=self.config.cliv_bev_route_gt_thresh,
                bev_route_cand_thresh=self.config.cliv_bev_route_cand_thresh,
                ped_static_weight=self.config.cliv_anchor_ped_static_weight,
                return_weights=True,
            )
            loss_safety, safety_metrics = self.cliv_scorer.physical_safety_anchor_loss(
                cliv_out, gt_col, gt_off, col_weights=col_w
            )

        # Temperature-scaled advantage ranking KL: aligns relative counterfactual Bellman advantage
        # without sending competing ranking gradients into safety_anchor_head.
        with torch.no_grad():
            teacher_cliv = imag_aux["teacher_eval"]
            t_q = teacher_cliv["q_h"].float() - self.cliv_scorer.beta_epist * teacher_cliv["u_epist"].float()
            t_adv = (t_q - t_q.mean(dim=-1, keepdim=True)) / t_q.std(dim=-1, keepdim=True).clamp_min(1.0)
            t_probs = F.softmax(t_adv, dim=-1)
        s_q = cliv_out["q_h"].float() - self.cliv_scorer.beta_epist * cliv_out["u_epist"].float()
        s_adv = (s_q - s_q.mean(dim=-1, keepdim=True)) / s_q.std(dim=-1, keepdim=True).clamp_min(1.0)
        s_log_probs = F.log_softmax(s_adv, dim=-1)
        loss_rank = F.kl_div(s_log_probs, t_probs, reduction="batchmean")

        total = (
            loss_mrcmbd
            + self.config.cliv_imag_loss_weight * loss_imag
            + self.config.cliv_safety_anchor_weight * loss_safety
            + self.config.cliv_ranking_weight * loss_rank
        )
        metrics = {
            "stage2_total": total.detach(),
            "stage2_rank_kl": loss_rank.detach(),
            "belief_deter_cos": mrcmbd_metrics["deter_cos"],
        }
        metrics.update(mrcmbd_metrics)
        metrics.update(seq_extra_metrics)
        metrics.update(imag_metrics)
        metrics.update(safety_metrics)

        with torch.no_grad():
            if aux_bev_logits is not None:
                ch_idx = torch.as_tensor(self.config.aux_bev_channels, device=dev, dtype=torch.long)
                tgt = bev_cur[..., ch_idx].float().permute(0, 3, 1, 2).contiguous()
                if tgt.shape[-2:] != (self.config.aux_bev_res, self.config.aux_bev_res):
                    tgt = F.adaptive_max_pool2d(tgt, (self.config.aux_bev_res, self.config.aux_bev_res))
                _, bev_aux_iou = self._bev_aux_loss_from_target(aux_bev_logits, tgt)
                metrics["bev_aux_iou"] = bev_aux_iou.detach()

            if compute_val_metrics:
                b_idx = torch.arange(B, device=dev)
                s_safe_cliv = cliv_out["s_safe_cliv"].float()
                pos_val = F.softplus(
                    cliv_out["q_h"].float() - self.cliv_scorer.beta_epist * cliv_out["u_epist"].float()
                    + self.cliv_scorer.value_shift
                )
                phys_probs = batch.get("phys_probs")
                if self.config.cliv_use_dual_safety_gate and phys_probs is not None:
                    pp = phys_probs.to(device=dev, dtype=torch.float32)
                    gate_s1 = (pp[..., 0] * pp[..., 1]).clamp(0.0, 1.0)
                    if self.config.cliv_dual_gate_mode == "geom":
                        s_safe_eval = torch.sqrt((s_safe_cliv * gate_s1).clamp_min(1e-8))
                    else:
                        s_safe_eval = torch.minimum(s_safe_cliv, gate_s1)
                else:
                    s_safe_eval = s_safe_cliv
                eval_utility = s_safe_eval * pos_val
                best_m = eval_utility.argmax(dim=-1)
                raw_best_m = cliv_out["utility"].float().argmax(dim=-1)

                metrics["cliv_selected_q"] = cliv_out["q_h"].float()[b_idx, best_m].mean().detach()
                metrics["cliv_selected_s_safe"] = s_safe_eval[b_idx, best_m].mean().detach()

                gt_traj = batch.get("gt_trajectory")
                if gt_traj is not None:
                    ade_all = (candidates[..., :2].float() - gt_traj[:, None, :, :2].float()).norm(dim=-1).mean(dim=-1)
                    metrics["oracle_ade"] = ade_all.min(dim=1).values.mean().detach()
                    metrics["cliv_selected_ade"] = ade_all[b_idx, best_m].mean().detach()
                    if "boxes" in batch and "bmask" in batch and "drivable" in batch:
                        phys_mets = label_candidates_physical(
                            pool=candidates.detach(),
                            boxes=batch["boxes"],
                            bmask=batch["bmask"],
                            gt=gt_traj,
                            drive=batch["drivable"],
                        )
                        metrics["cliv_selected_phys"] = phys_mets["phys_score"][b_idx, best_m].mean().detach()
                        metrics["cliv_selected_nc"] = phys_mets["no_at_fault_collisions"][b_idx, best_m].mean().detach()
                        metrics["cliv_selected_dac"] = phys_mets["drivable_area_compliance"][b_idx, best_m].mean().detach()
                        metrics["cliv_ungated_phys"] = phys_mets["phys_score"][b_idx, raw_best_m].mean().detach()
                        if phys_probs is not None:
                            s1_best_m = composite_physical_score(phys_probs.to(device=dev, dtype=torch.float32)).argmax(dim=-1)
                            metrics["s1_selected_phys"] = phys_mets["phys_score"][b_idx, s1_best_m].mean().detach()

        return total, metrics

    @torch.no_grad()
    def infer_step(
        self,
        images: torch.Tensor,
        ego_status: torch.Tensor,
        *,
        real_actions_10hz: Optional[torch.Tensor] = None,
        belief_state: Optional[Dict[str, torch.Tensor]] = None,
        is_first: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        """Single 2Hz closed-loop inference step (CLIV-Scorer if hr_teacher loaded, else Stage-1 PhysScorer)."""
        if self.hr_teacher is None:
            return self.infer_stage1(images, ego_status)
        B = images.shape[0]
        dev = images.device
        if is_first is None:
            is_first = torch.ones(B, device=dev) if belief_state is None else torch.zeros(B, device=dev)
        ego_2d = ego_status[:, -1] if ego_status.ndim == 3 else ego_status
        ego_speed = ego_2d[:, 3]

        scene = self.vision(images)
        cam_embed, _ = self.belief_adapter(scene, ego_2d, return_aux=False)
        post_state, _ = self.belief_filter.step(
            self.hr_teacher.dynamics,
            belief_state,
            real_actions_10hz,
            cam_embed,
            is_first,
            sample=False,
            straight_through=False,
        )
        belief_feat = self.hr_teacher.dynamics.get_feat(post_state)
        candidates, modes, _, _ = self.planner(scene, ego_2d, belief_feat=belief_feat, compute_overlap=False)
        phys_gate_s1 = None
        phys_scores = None
        if self.config.cliv_use_dual_safety_gate and getattr(self, "phys_scorer", None) is not None:
            phys_logits = self.phys_scorer(modes, candidates, scene)
            phys_probs = torch.sigmoid(phys_logits.float())
            # Conservative Stage-1 multiplicative safety gate P(NC) * P(DAC)
            phys_gate_s1 = (phys_probs[..., 0] * phys_probs[..., 1]).clamp(0.0, 1.0)
            phys_scores = composite_physical_score(phys_probs)
        cliv_out = self.cliv_scorer(
            self.hr_teacher,
            post_state,
            candidates,
            ego_speed=ego_speed,
            apply_safety_anchor=True,
            phys_gate_s1=phys_gate_s1,
        )
        best_idx = torch.argmax(cliv_out["utility"], dim=-1)
        best_traj = candidates[torch.arange(B, device=dev), best_idx]
        ret = {
            "best_trajectory": best_traj,
            "best_index": best_idx,
            "candidates": candidates,
            "utility": cliv_out["utility"],
            "s_safe": cliv_out["s_safe"],
            "s_safe_cliv": cliv_out["s_safe_cliv"],
            "p_col": cliv_out["p_col"],
            "p_off": cliv_out["p_off"],
            "q_h": cliv_out["q_h"],
            "u_epist": cliv_out["u_epist"],
            "belief_state": {k: v.detach() for k, v in post_state.items()},
            "belief_feat": belief_feat.detach(),
        }
        if phys_gate_s1 is not None:
            ret["phys_gate_s1"] = phys_gate_s1
            ret["phys_scores"] = phys_scores
        return ret
