#!/usr/bin/env python3
"""bench2drive/w4s_disco_model.py

In-place integration of World4Scorer (DrivoRModel) with DiscoRL (Disco103).
- Reuses DrivoRModel as the single unified Agent (zero external Actor/Critic networks).
- Maps the 64 dynamic trajectory proposals to Disco103's discrete action space (A = 64).
- Reuses SharedFuturePredictor's candidate states z_{t,i} (256-d) for Disco103 heads
  (logits, y, z, q, aux_pi) and a zero-initialized RL game-theoretic residual head Delta_RL.
- Exports checkpoints in dual format: top-level "state_dict" is 100% strict-compatible
  with original DrivoRModel and World4ScorerAgent._load(), while "disco_heads",
  "ref_generator", and "learner_state" store the full training state for exact resume.
"""
import copy
import os
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from navsim.agents.drivoR.drivor_model import DrivoRModel
from navsim.agents.drivoR.layers.image_encoder import grid_mask as _gm
from disco_rl.value_fns import value_utils

# Ensure GridMask handles non-contiguous tensors cleanly across PyTorch versions
_orig_gm_forward = _gm.GridMask.forward
_gm.GridMask.forward = lambda self, x: _orig_gm_forward(self, x.contiguous())

SUB_KEYS = [
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "time_to_collision_within_bound",
    "ego_progress",
    "comfort",
]


def build_truncated_behaviour_logits(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Return full 64-dim logits masked with -1e9 outside top_k so softmax/log_softmax
    over all 64 actions matches the exact Top-K sampling distribution used at collection.
    """
    k = min(max(1, int(top_k)), logits.shape[-1])
    if k >= logits.shape[-1]:
        return logits.clone()
    topk_vals, topk_idx = torch.topk(logits, k=k, dim=-1)
    truncated = torch.full_like(logits, -1e9)
    truncated.scatter_(-1, topk_idx, topk_vals)
    return truncated


class World4ScorerDiscoModel(nn.Module):
    """Unified World4Scorer + Disco103 In-Place Agent."""

    def __init__(
        self,
        cfg,
        base_ckpt_path: str = "",
        prediction_size: int = 600,
        num_bins: int = 601,
        max_abs_value: float = 300.0,
    ):
        super().__init__()
        self.cfg = cfg
        self.prediction_size = int(prediction_size)
        self.num_bins = int(num_bins)
        self.max_abs_value = float(max_abs_value)

        # 1. Core World4Scorer model (DrivoRModel)
        self.w4s = DrivoRModel(cfg)

        d_model = int(cfg.tf_d_model)       # 256
        n_cand = int(cfg.proposal_num)      # 64

        # 2. In-Place Disco103 isomorphic projection heads & RL residual head
        self.delta_rl_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        nn.init.zeros_(self.delta_rl_head[-1].weight)
        nn.init.zeros_(self.delta_rl_head[-1].bias)

        self.disco_y_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, self.prediction_size),
        )
        self.disco_z_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, self.prediction_size),
        )
        self.disco_q_head = nn.Sequential(
            nn.LayerNorm(d_model + len(SUB_KEYS) + 1),
            nn.Linear(d_model + len(SUB_KEYS) + 1, 256),
            nn.SiLU(),
            nn.Linear(256, self.num_bins),
        )
        nn.init.zeros_(self.disco_q_head[-1].weight)
        nn.init.zeros_(self.disco_q_head[-1].bias)

        self.disco_aux_pi_head = nn.Linear(d_model, n_cand)
        nn.init.normal_(self.disco_aux_pi_head.weight, std=1e-2)
        nn.init.zeros_(self.disco_aux_pi_head.bias)

        # 3. Frozen pretrained generator reference copy (~0.5M params) for dynamic
        # scene-conditional mode-slot trust region L_trust in Path B.
        # Created BEFORE loading a resumed checkpoint's ref_generator so it always holds
        # the original pretrained generator weights.
        self.ref_hist_encoding = copy.deepcopy(self.w4s.hist_encoding).eval().requires_grad_(False)
        self.ref_init_feature = copy.deepcopy(self.w4s.init_feature).eval().requires_grad_(False)
        self.ref_trajectory_decoder = copy.deepcopy(self.w4s.trajectory_decoder).eval().requires_grad_(False)
        self.ref_traj_head = copy.deepcopy(self.w4s.traj_head).eval().requires_grad_(False)

        self._loaded_learner_state: Optional[Dict[str, Any]] = None
        if base_ckpt_path and os.path.exists(base_ckpt_path):
            self.load_from_checkpoint(base_ckpt_path)

        # 4. Freeze DINOv2 + LoRA vision backbone during closed-loop RL fine-tuning
        for p in self.w4s.image_backbone.parameters():
            p.requires_grad_(False)
        self.w4s.scene_embeds.requires_grad_(False)
        self._enforce_frozen_eval_modules()

    def _enforce_frozen_eval_modules(self) -> None:
        """Keep vision backbone, reference generator, and online trajectory generator in
        deterministic `.eval()` mode (disabling Dropout/DropPath so neither reference nor
        online proposals jitter during `model.train()`, while keeping `requires_grad=True`
        on `gen_params` during Path B).
        """
        self.w4s.image_backbone.eval()
        self.w4s.hist_encoding.eval()
        self.w4s.trajectory_decoder.eval()
        self.w4s.traj_head.eval()
        self.ref_hist_encoding.eval()
        self.ref_init_feature.eval()
        self.ref_trajectory_decoder.eval()
        self.ref_traj_head.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self._enforce_frozen_eval_modules()
        return self

    def load_from_checkpoint(self, ckpt_path: str) -> None:
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        sd = {k: v for k, v in sd.items() if not k.startswith("realized_bank")}
        missing, _ = self.w4s.load_state_dict(sd, strict=False)
        assert not missing, f"Checkpoint {ckpt_path} missing DrivoRModel keys: {missing[:5]}"

        # If checkpoint contains saved reference generator (from a resumed run), restore it;
        # otherwise copy from the freshly loaded pretrained w4s generator.
        if isinstance(ck, dict) and "ref_generator" in ck:
            rg = ck["ref_generator"]
            self.ref_hist_encoding.load_state_dict(rg["ref_hist_encoding"], strict=True)
            self.ref_init_feature.load_state_dict(rg["ref_init_feature"], strict=True)
            self.ref_trajectory_decoder.load_state_dict(rg["ref_trajectory_decoder"], strict=True)
            self.ref_traj_head.load_state_dict(rg["ref_traj_head"], strict=True)
        else:
            self.ref_hist_encoding.load_state_dict(self.w4s.hist_encoding.state_dict(), strict=True)
            self.ref_init_feature.load_state_dict(self.w4s.init_feature.state_dict(), strict=True)
            self.ref_trajectory_decoder.load_state_dict(self.w4s.trajectory_decoder.state_dict(), strict=True)
            self.ref_traj_head.load_state_dict(self.w4s.traj_head.state_dict(), strict=True)

        if isinstance(ck, dict) and "disco_heads" in ck:
            dh = ck["disco_heads"]
            for name in ("delta_rl_head", "disco_y_head", "disco_z_head", "disco_q_head", "disco_aux_pi_head"):
                if name in dh:
                    getattr(self, name).load_state_dict(dh[name], strict=True)

        if isinstance(ck, dict) and "learner_state" in ck:
            self._loaded_learner_state = ck["learner_state"]
        self._enforce_frozen_eval_modules()

    def export_checkpoint_payload(self, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Export checkpoint payload where top-level 'state_dict' is 100% compatible with
        original DrivoRModel / World4ScorerAgent._load(strict=True).
        """
        payload = {
            "state_dict": {k: v.detach().cpu() for k, v in self.w4s.state_dict().items()},
            "cfg": dict(self.cfg),
            "disco_heads": {
                name: {k: v.detach().cpu() for k, v in getattr(self, name).state_dict().items()}
                for name in ("delta_rl_head", "disco_y_head", "disco_z_head", "disco_q_head", "disco_aux_pi_head")
            },
            "ref_generator": {
                name: {k: v.detach().cpu() for k, v in getattr(self, name).state_dict().items()}
                for name in ("ref_hist_encoding", "ref_init_feature", "ref_trajectory_decoder", "ref_traj_head")
            },
        }
        if extra:
            payload.update(extra)
        return payload

    @torch.no_grad()
    def extract_visual_cache(self, image: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run frozen DINOv2 image backbone once during rollout collection."""
        self.w4s.image_backbone.eval()
        prev_gm = self.w4s.image_backbone.use_grid_mask
        self.w4s.image_backbone.use_grid_mask = False
        try:
            B = image.shape[0]
            scene_tokens = self.w4s.scene_embeds.repeat(B, 1, 1, 1)
            scene_features = self.w4s.image_backbone(image, scene_tokens).detach()  # (B, 64, 256)

            front_img = image[:, 0]  # (B, 3, 672, 1148)
            vit = self.w4s.image_backbone.model.lora_vit
            front_feats = vit.forward_features(front_img, scene_tokens=None)
            front_dino = front_feats[:, 5:, :].mean(dim=1).detach()
        finally:
            self.w4s.image_backbone.use_grid_mask = prev_gm
        return scene_features, front_dino

    @torch.no_grad()
    def forward_ref_proposals(self, scene_features: torch.Tensor, ego_status: torch.Tensor) -> torch.Tensor:
        """Compute frozen pretrained generator's 64 deterministic reference proposals (N_b, 64, 8, 3)."""
        self._enforce_frozen_eval_modules()
        if ego_status.ndim == 3:
            ego_status = ego_status[:, -1]
        ego_tok = self.ref_hist_encoding(ego_status)[:, None]
        traj_tok = ego_tok + self.ref_init_feature.weight[None]
        tokens = self.ref_trajectory_decoder(traj_tok, scene_features)[-1]
        return self.ref_traj_head[-1](tokens).reshape(
            tokens.shape[0], self.cfg.proposal_num, self.cfg.num_poses, 3
        )

    @staticmethod
    def differentiable_route_bonus(
        proposals: torch.Tensor, route_pts: torch.Tensor, route_mask: torch.Tensor
    ) -> torch.Tensor:
        """Differentiable version of World4ScorerAgent._route_align_bonus.
        - Uses unbiased=False (ddof=0) to match NumPy's b.std() to < 1e-6.
        - Detaches pool mean and std so d(B_route_i)/d(tau_j) == 0 for all j != i.
        """
        w = proposals[:, :, :, :2].float()  # (N_b, 64, 8, 2)
        r = route_pts.float()               # (N_b, M_r, 2)
        diff = w.unsqueeze(3) - r.unsqueeze(1).unsqueeze(2)  # (N_b, 64, 8, M_r, 2)
        dist = torch.sqrt(diff.square().sum(dim=-1) + 1e-12)  # (N_b, 64, 8, M_r)
        dist = torch.where(route_mask[:, None, None, :], dist, torch.full_like(dist, 1e4))
        min_d = dist.amin(dim=-1)  # (N_b, 64, 8)
        tw = torch.linspace(0.5, 1.5, min_d.shape[-1], device=proposals.device, dtype=torch.float32)
        b = torch.exp(-(min_d * tw).sum(dim=-1) / tw.sum() / 4.0)  # (N_b, 64)
        # Detach pool statistics so candidate i's gradient never perturbs candidate j != i
        b_mean = b.mean(dim=-1, keepdim=True).detach()
        sd = b.std(dim=-1, unbiased=False, keepdim=True).detach()
        valid = (route_mask.sum(dim=-1, keepdim=True) >= 2) & (sd > 1e-3)
        norm_b = (b - b_mean) / sd.clamp_min(1e-3)
        return torch.where(valid, norm_b, torch.zeros_like(norm_b)).to(proposals.dtype)

    @staticmethod
    def differentiable_inertial_bonus(
        proposals: torch.Tensor, prev_plan_ego: torch.Tensor, has_prev: torch.Tensor
    ) -> torch.Tensor:
        """Differentiable cross-frame 3.5s (7-waypoint) kinematic overlap continuity bonus."""
        cur_xy = proposals[:, :, :7, :2].float()       # (N_b, 64, 7, 2)
        prev_xy = prev_plan_ego[:, None, :, :2].float()  # (N_b, 1, 7, 2)
        pos_err = (cur_xy - prev_xy).square().mean(dim=(-1, -2))  # (N_b, 64)
        vel_cur = (cur_xy[:, :, 1:] - cur_xy[:, :, :-1]) / 0.5
        vel_prev = (prev_xy[:, :, 1:] - prev_xy[:, :, :-1]) / 0.5
        vel_err = (vel_cur - vel_prev).square().mean(dim=(-1, -2))  # (N_b, 64)
        psi = -0.25 * (pos_err + 0.5 * vel_err)
        return torch.where(has_prev[:, None], psi, torch.zeros_like(psi)).to(proposals.dtype)

    def compute_stabilized_phys_score(self, pred_logit: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Numerically stabilized World4Scorer Eq.(2) physical score (avoids bf16 .sigmoid().log() -inf)."""
        noc = F.logsigmoid(pred_logit["no_at_fault_collisions"].float())
        dac = F.logsigmoid(pred_logit["drivable_area_compliance"].float())
        ddc = F.logsigmoid(pred_logit["driving_direction_compliance"].float())
        ttc = torch.sigmoid(pred_logit["time_to_collision_within_bound"].float())
        ep = torch.sigmoid(pred_logit["ego_progress"].float())
        comf = torch.sigmoid(pred_logit["comfort"].float())
        weighted_sum = (
            float(self.cfg.ttc) * ttc
            + float(self.cfg.ep) * ep
            + float(self.cfg.comfort) * comf
        ).clamp_min(1e-4)
        score = (
            float(self.cfg.noc) * noc
            + float(self.cfg.dac) * dac
            + float(self.cfg.ddc) * ddc
            + torch.log(weighted_sum)
        )
        return score

    def forward_flat(
        self,
        obs: Dict[str, torch.Tensor],
        detach_traj: bool = True,
        diag_grad_self_attn: bool = False,
        temperature: float = 1.0,
        route_align_weight: float = 4.0,
        inertial_weight: float = 0.0,
        executed_actions: Optional[torch.Tensor] = None,
        executed_trajs: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Forward pass on a flat batch [N_b, ...]. Supports both Path A and Path B.

        - In Path B (`detach_traj=False`), freezes `ego_token` entering scorer (`ego_token.detach()`)
          and sets `future_predictor`/`scorer` to deterministic `.eval()` so gradients flow
          exclusively and deterministically through trajectory coordinates `proposals`.
        - In Path A (`detach_traj=True`), if `executed_actions` and `executed_trajs` are provided,
          replaces the executed slot's trajectory coordinate input to `pos_embed` with the actual
          recorded trajectory from collection so off-policy Q(s_t, a_t) and z(s_t, a_t) are immune
          to generator coordinate drift.
        """
        ego_status = obs["ego_status"]
        if ego_status.ndim == 3:
            ego_status = ego_status[:, -1]

        ego_token = self.w4s.hist_encoding(ego_status)[:, None]  # (N_b, 1, 256)
        traj_tokens = ego_token + self.w4s.init_feature.weight[None]
        B = ego_status.shape[0]

        if "scene_features" in obs and obs["scene_features"] is not None:
            scene_features = obs["scene_features"]
        else:
            img = obs["image"]
            scene_tokens = self.w4s.scene_embeds.repeat(B, 1, 1, 1)
            scene_features = self.w4s.image_backbone(img, scene_tokens)

        if not detach_traj:
            # Path B: deterministic critic field (no random dropout noise on coordinate gradients)
            self.w4s.future_predictor.eval()
            self.w4s.scorer.eval()

        token_list = self.w4s.trajectory_decoder(traj_tokens, scene_features)
        tokens = token_list[-1]
        proposals = self.w4s.traj_head[-1](tokens).reshape(
            B, -1, self.w4s.poses_num, self.w4s.state_size
        )
        N = proposals.shape[1]

        if detach_traj:
            scored_proposals = proposals.detach().clone()
            if executed_actions is not None and executed_trajs is not None:
                batch_idx = torch.arange(B, device=proposals.device)
                scored_proposals[batch_idx, executed_actions.long()] = executed_trajs.to(
                    scored_proposals.dtype
                )
        else:
            scored_proposals = proposals
        traj_flat = scored_proposals.reshape(B, N, -1)

        embedded_traj = self.w4s.pos_embed(traj_flat)
        tr_out = self.w4s.future_predictor(
            embedded_traj, scene_features, diag_grad_self_attn=diag_grad_self_attn
        )
        # In Path B, detach ego_token entering z_w4s so hist_encoding cannot bypass trajectory coordinates
        ego_for_scorer = ego_token if detach_traj else ego_token.detach()
        z_w4s = tr_out + ego_for_scorer
        pred_logit = self.w4s.scorer(scored_proposals, z_w4s)[0]

        j_phys = self.compute_stabilized_phys_score(pred_logit)  # (N_b, 64) float32

        if "route_pts" in obs and "route_mask" in obs:
            b_route = self.differentiable_route_bonus(
                scored_proposals, obs["route_pts"], obs["route_mask"]
            ).float()
        else:
            b_route = torch.zeros_like(j_phys)

        if "prev_plan_ego" in obs and "has_prev" in obs:
            psi_inert = self.differentiable_inertial_bonus(
                scored_proposals, obs["prev_plan_ego"], obs["has_prev"]
            ).float()
        else:
            psi_inert = torch.zeros_like(j_phys)

        delta_rl = self.delta_rl_head(z_w4s).squeeze(-1).float()  # (N_b, 64)

        # Match World4ScorerAgent._replan: std with ddof=0 (unbiased=False) on j_phys
        score_std = j_phys.detach().std(dim=-1, unbiased=False, keepdim=True)
        score_std = torch.where(score_std > 1e-6, score_std, torch.zeros_like(score_std))
        # In Path A (detach_traj=True), detach j_phys/b_route/psi_inert in policy logits so
        # DiscoRL policy KL loss updates ONLY delta_rl (and future_predictor) without corrupting
        # the geometrically calibrated physical scorer head `self.w4s.scorer`.
        # In Path B (detach_traj=False), keep full differentiability w.r.t. trajectory coordinates.
        j_phys_for_util = j_phys.detach() if detach_traj else j_phys
        b_route_for_util = b_route.detach() if detach_traj else b_route
        psi_inert_for_util = psi_inert.detach() if detach_traj else psi_inert
        total_utility = (
            j_phys_for_util
            + float(route_align_weight) * score_std * b_route_for_util
            + float(inertial_weight) * psi_inert_for_util
            + delta_rl
        )
        logits = total_utility / float(temperature)

        # Disco103 5-tuple projections
        global_ctx = scene_features.mean(dim=1) + ego_for_scorer.squeeze(1)  # (N_b, 256)
        y = self.disco_y_head(global_ctx).float()                            # (N_b, 600)
        z = self.disco_z_head(z_w4s).float()                                 # (N_b, 64, 600)
        sub_logits_stack = torch.stack(
            [pred_logit[k].to(z_w4s.dtype) for k in SUB_KEYS], dim=-1
        )  # (N_b, 64, 5)
        sub_for_q = sub_logits_stack.detach() if detach_traj else sub_logits_stack
        q_in = torch.cat([z_w4s, sub_for_q, b_route_for_util.to(z_w4s.dtype).unsqueeze(-1)], dim=-1)
        q = self.disco_q_head(q_in).float()                                  # (N_b, 64, 601)
        aux_pi = self.disco_aux_pi_head(z_w4s).float()                       # (N_b, 64, 64)

        expected_q = value_utils.get_values_from_net_outs(
            q,
            categorical_value=True,
            max_abs_value=self.max_abs_value,
            nonlinear_transform=True,
        )  # (N_b, 64)

        return {
            "logits": logits,
            "y": y,
            "z": z,
            "q": q,
            "aux_pi": aux_pi,
            "proposals": proposals,
            "scored_proposals": scored_proposals,
            "scene_features": scene_features,
            "ego_token": ego_token,
            "z_w4s": z_w4s,
            "pred_logit": pred_logit,
            "j_phys": j_phys,
            "b_route": b_route,
            "psi_inert": psi_inert,
            "delta_rl": delta_rl,
            "total_utility": total_utility,
            "expected_q": expected_q,
            "pdm_score": j_phys,
        }

    def unroll(
        self,
        obs_seq: Dict[str, torch.Tensor],
        detach_traj: bool = True,
        diag_grad_self_attn: bool = False,
        temperature: float = 1.0,
        route_align_weight: float = 4.0,
        inertial_weight: float = 0.0,
        executed_actions: Optional[torch.Tensor] = None,
        executed_trajs: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Time-major sequence unroll [T+1, B, ...] required by DiscoUpdateRule."""
        T_plus_1, B = obs_seq["ego_status"].shape[:2]
        flat_obs = {k: v.reshape(T_plus_1 * B, *v.shape[2:]) for k, v in obs_seq.items()}
        flat_act = executed_actions.reshape(T_plus_1 * B) if executed_actions is not None else None
        flat_traj = executed_trajs.reshape(T_plus_1 * B, *executed_trajs.shape[2:]) if executed_trajs is not None else None
        flat_out = self.forward_flat(
            flat_obs,
            detach_traj=detach_traj,
            diag_grad_self_attn=diag_grad_self_attn,
            temperature=temperature,
            route_align_weight=route_align_weight,
            inertial_weight=inertial_weight,
            executed_actions=flat_act,
            executed_trajs=flat_traj,
        )
        out: Dict[str, Any] = {}
        for k, v in flat_out.items():
            if isinstance(v, dict):
                out[k] = {sk: sv.reshape(T_plus_1, B, *sv.shape[1:]) for sk, sv in v.items()}
            else:
                out[k] = v.reshape(T_plus_1, B, *v.shape[1:])
        return out
