#!/usr/bin/env python3
"""bench2drive/w4s_disco_model.py

The shared future predictor produces one 256-dimensional state per candidate.
The current proposal pool determines the action policy. On replay, the historical
plan is scored separately to train the action-conditioned outputs. Checkpoints
include a plain DrivoR state dict, the additional heads, the reference generator
and the learner state. Resuming does not reproduce simulation or buffer state.
"""
import copy
import os
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import w4s_policy

from navsim.agents.drivoR.drivor_model import DrivoRModel
from disco_rl.value_fns import value_utils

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
        if base_ckpt_path:
            cfg = copy.deepcopy(cfg)
            cfg.image_backbone.load_pretrained = False
        self.cfg = cfg
        self.residual_cap = 0.0
        self.joint_residual_gradient = False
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
        self.checkpoint_train_sha256 = None
        if base_ckpt_path:
            self.load_from_checkpoint(base_ckpt_path)

        # 4. Freeze DINOv2 + LoRA vision backbone during closed-loop RL fine-tuning
        for p in self.w4s.image_backbone.parameters():
            p.requires_grad_(False)
        self.w4s.scene_embeds.requires_grad_(False)
        self.w4s.hist_encoding.requires_grad_(False)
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
        self.w4s.load_state_dict(sd, strict=True)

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

        self.residual_cap = float(ck.get("policy_config", {}).get("residual_cap", 0.0))
        self._loaded_learner_state = ck.get("learner_state")
        self.checkpoint_train_sha256 = (ck.get("route_manifest") or {}).get("train_sha256")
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

    differentiable_route_bonus = staticmethod(w4s_policy.differentiable_route_bonus)
    differentiable_inertial_bonus = staticmethod(w4s_policy.differentiable_inertial_bonus)

    def compute_stabilized_phys_score(self, pred_logit):
        return w4s_policy.compute_stabilized_phys_score(self.cfg, pred_logit)

    def forward_flat(
        self,
        obs: Dict[str, torch.Tensor],
        detach_traj: bool = True,
        diag_grad_self_attn: bool = False,
        temperature: Union[float, torch.Tensor] = 1.0,
        route_align_weight: float = 4.0,
        inertial_weight: float = 0.0,
        executed_actions: Optional[torch.Tensor] = None,
        executed_trajs: Optional[torch.Tensor] = None,
        proposal_pool: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Forward pass on a flat batch [N_b, ...]. Supports both Path A and Path B.

        - In Path B (`detach_traj=False`), freezes `ego_token` entering scorer (`ego_token.detach()`)
          and sets `future_predictor`/`scorer` to deterministic `.eval()` so gradients flow
          exclusively and deterministically through trajectory coordinates `proposals`.
        - Path A scores the unmodified current pool for the policy and value
          expectation. A second scoring pass at the recorded action coordinates
          supplies supervised predictions. Both passes share the visual cache.
        - The EMA critic can reuse the online proposal_pool to evaluate the
          same current actions, even after the generator has moved.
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

        if proposal_pool is None:
            tokens = self.w4s.trajectory_decoder(traj_tokens, scene_features)[-1]
            proposals = self.w4s.traj_head[-1](tokens).reshape(
                B, -1, self.w4s.poses_num, self.w4s.state_size
            )
        else:
            if not detach_traj:
                raise ValueError("A supplied proposal pool is only valid for critic replay")
            proposals = proposal_pool.detach()
        if (executed_actions is None) != (executed_trajs is None):
            raise ValueError("Recorded actions and trajectories must be supplied together")
        coords = proposals.detach() if detach_traj else proposals
        ego_for_scorer = ego_token if detach_traj else ego_token.detach()
        current = self._score_pool(obs, coords, scene_features, ego_for_scorer,
                                   detach_traj, diag_grad_self_attn)
        z_w4s = current["z_w4s"]
        j_phys = self.compute_stabilized_phys_score(current["pred_logit"])
        b_route = current["b_route"]
        if "prev_plan_ego" in obs and "has_prev" in obs:
            psi_inert = self.differentiable_inertial_bonus(
                coords, obs["prev_plan_ego"], obs["has_prev"]
            ).float()
        else:
            psi_inert = torch.zeros_like(j_phys)

        raw_delta = self.delta_rl_head(z_w4s).squeeze(-1).float()
        delta_rl = w4s_policy.policy_residual(
            raw_delta, self.residual_cap, joint_gradient=detach_traj and self.joint_residual_gradient)

        # Path A: the policy KL updates the residual and shared predictor,
        # leaving the physical score heads to supervised calibration.
        total_utility = w4s_policy.total_utility(
            j_phys.detach() if detach_traj else j_phys, b_route, psi_inert, delta_rl,
            route_align_weight, inertial_weight,
        )
        temp = torch.as_tensor(temperature, dtype=torch.float32, device=total_utility.device)
        if temp.numel() not in (1, B):
            raise ValueError(f"Expected one temperature per decision, received shape {tuple(temp.shape)}")
        if not bool((torch.isfinite(temp) & (temp > 0)).all()):
            raise ValueError("Policy temperature must be finite and positive")
        logits = total_utility / temp.reshape(-1, 1)

        # Disco103 5-tuple projections
        global_ctx = scene_features.mean(dim=1) + ego_for_scorer.squeeze(1)  # (N_b, 256)
        y = self.disco_y_head(global_ctx).float()                            # (N_b, 600)
        q = current["q"]
        replay_coords = coords
        replay = current
        if executed_actions is not None:
            if not detach_traj:
                raise ValueError("Generator updates cannot use replay coordinates")
            replay_coords = coords.clone()
            replay_coords[torch.arange(B, device=coords.device), executed_actions.long()] = executed_trajs.detach().to(coords)
            # Self-attention and route normalization see the entire pool. Do
            # not feed this second pass back into policy logits or E_pi[Q].
            replay = self._score_pool(obs, replay_coords, scene_features, ego_for_scorer, True, False)

        expected_q = value_utils.get_values_from_net_outs(
            q,
            categorical_value=True,
            max_abs_value=self.max_abs_value,
            nonlinear_transform=True,
        )  # (N_b, 64)

        return {
            "logits": logits,
            "y": y,
            "z": current["z"],
            "q": q,
            "aux_pi": current["aux_pi"],
            "proposals": proposals,
            "scored_proposals": replay_coords,
            "replay_q": replay["q"],
            "replay_z": replay["z"],
            "replay_aux_pi": replay["aux_pi"],
            "replay_pred_logit": replay["pred_logit"],
            "replay_b_route": replay["b_route"],
            "scene_features": scene_features,
            "ego_token": ego_token,
            "z_w4s": z_w4s,
            "pred_logit": current["pred_logit"],
            "j_phys": j_phys,
            "b_route": b_route,
            "psi_inert": psi_inert,
            "delta_rl": delta_rl,
            "raw_delta_rl": raw_delta,
            "total_utility": total_utility,
            "expected_q": expected_q,
            "pdm_score": j_phys,
        }

    def _score_pool(self, obs, coords, scene_features, ego_token, detach_traj, diag_grad_self_attn):
        embeddings = self.w4s.pos_embed(coords.flatten(2))
        states = self.w4s.future_predictor(
            embeddings, scene_features, diag_grad_self_attn=diag_grad_self_attn
        ) + ego_token
        pred = self.w4s.scorer(coords, states)[0]
        if "route_pts" in obs and "route_mask" in obs:
            route = self.differentiable_route_bonus(coords, obs["route_pts"], obs["route_mask"]).float()
        else:
            route = coords.new_zeros(coords.shape[:2], dtype=torch.float32)
        sub = torch.stack([pred[k].to(states.dtype) for k in SUB_KEYS], dim=-1)
        q_in = torch.cat([states, sub.detach() if detach_traj else sub,
                          route.detach().to(states.dtype).unsqueeze(-1)], dim=-1)
        return {
            "z_w4s": states, "pred_logit": pred, "b_route": route,
            "q": self.disco_q_head(q_in).float(), "z": self.disco_z_head(states).float(),
            "aux_pi": self.disco_aux_pi_head(states).float(),
        }

    def unroll(
        self,
        obs_seq: Dict[str, torch.Tensor],
        detach_traj: bool = True,
        diag_grad_self_attn: bool = False,
        temperature: Union[float, torch.Tensor] = 1.0,
        route_align_weight: float = 4.0,
        inertial_weight: float = 0.0,
        executed_actions: Optional[torch.Tensor] = None,
        executed_trajs: Optional[torch.Tensor] = None,
        proposal_pool: Optional[torch.Tensor] = None,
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
            proposal_pool=proposal_pool.flatten(0, 1) if proposal_pool is not None else None,
        )
        out: Dict[str, Any] = {}
        for k, v in flat_out.items():
            if isinstance(v, dict):
                out[k] = {sk: sv.reshape(T_plus_1, B, *sv.shape[1:]) for sk, sv in v.items()}
            else:
                out[k] = v.reshape(T_plus_1, B, *v.shape[1:])
        return out
