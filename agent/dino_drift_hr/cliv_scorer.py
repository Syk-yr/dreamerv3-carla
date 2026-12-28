"""Innovation 2: Counterfactual Latent Imagination Value Scorer (CLIV-Scorer).

Contains:
  * ``DifferentiableKinematicBridge``: Smooth differentiable inverse kinematics converting 4.0s
    trajectories ``[B, M, 8, 3]`` (math frame, 0.5s knots) into 10Hz CARLA control sequences
    ``[B, M, H, 2]`` (``[acc, steer]``) for ``H in [15, 30]`` (default ``H=30``, 3.0s @ 10Hz).
  * ``CLIVScorer``:
      - Parallel counterfactual rollout of all M=20 candidates through frozen HR prior dynamics ``p_phi``
        with Straight-Through gradients back to ``CameraToBeliefAdapter`` (zero grad on ``p_phi``).
      - Unified Risk-Sensitive Bellman Utility:
        ``U = S_safe * [Q_H(r_hat, c_hat, V_psi) - beta * U_epist]``
        where Reward ``r_hat``, Continuation ``c_hat``, and Critic ``V_psi`` are 100% locked to the
        frozen HR closed-loop teacher.
      - Straight-Through multi-step counterfactual latent trajectory distillation loss ``L_imag``.
      - Physical Safety Ground-Truth Conjugate Anchoring (``boxes_sidecar + drivable_sidecar``)
        supervising ONLY the collision/drivable-area safety gate residual logits.
"""
import math
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from .hr_teacher import HRv2WorldModelCore


class DifferentiableKinematicBridge(nn.Module):
    """Differentiable inverse kinematics from 2Hz math-frame poses ``[B, M, 8, 3]`` to 10Hz CARLA ``[acc, steer]``.

    Math frame: ``+x`` forward, ``+y`` left, ``+yaw`` CCW.
    CARLA control: ``acc in [-1, 1]`` (``throttle - brake``), ``steer in [-1, 1]`` (``+steer`` = turn RIGHT,
    i.e. negative yaw rate in math frame!).
    """

    def __init__(
        self,
        *,
        horizon: int = 30,
        wheelbase: float = 2.875,
        max_steer_rad: float = 1.22,
        max_accel: float = 4.0,
        max_decel: float = 6.0,
        use_residual_calibrator: bool = False,
    ):
        super().__init__()
        if not (15 <= int(horizon) <= 30):
            raise ValueError(f"CLIV horizon H must be in [15, 30], got {horizon}")
        self.horizon = int(horizon)
        self.dt = 0.1
        self.wheelbase = float(wheelbase)
        self.max_steer_rad = float(max_steer_rad)
        self.max_accel = float(max_accel)
        self.max_decel = float(max_decel)

        # Precompute cubic Catmull-Rom / natural spline interpolation weights from 9 knots (t=0,0.5,...,4.0)
        # to H+1 samples at 10Hz (t=0.0, 0.1, ..., H*0.1). Linear + smooth quadratic-B-spline matrix [H+1, 9].
        t_knots = torch.linspace(0.0, 4.0, steps=9)
        t_query = torch.arange(self.horizon + 1, dtype=torch.float32) * self.dt  # 0.0 .. 3.0s
        basis = self._build_catmull_rom_matrix(t_knots, t_query)  # [H+1, 9]
        self.register_buffer("interp_basis", basis, persistent=False)

        self.residual_mlp: Optional[nn.Module] = None
        if use_residual_calibrator:
            self.residual_mlp = nn.Sequential(
                nn.Linear(6, 32),
                nn.SiLU(),
                nn.Linear(32, 2),
            )
            nn.init.zeros_(self.residual_mlp[-1].weight)
            nn.init.zeros_(self.residual_mlp[-1].bias)

    @staticmethod
    def _build_catmull_rom_matrix(t_knots: torch.Tensor, t_query: torch.Tensor) -> torch.Tensor:
        """Exact linear operator mapping 9 uniformly spaced knots (dt=0.5s) to smooth C1 samples."""
        n_knots = len(t_knots)
        M = torch.zeros((len(t_query), n_knots), dtype=torch.float32)
        dt_k = float(t_knots[1] - t_knots[0])
        for row, t in enumerate(t_query.tolist()):
            seg = min(max(int(math.floor(t / dt_k)), 0), n_knots - 2)
            u = (t - seg * dt_k) / dt_k
            u2, u3 = u * u, u * u * u
            # Standard centripetal-like Catmull-Rom basis with clamped boundary tangent indices.
            i0 = max(seg - 1, 0)
            i1 = seg
            i2 = seg + 1
            i3 = min(seg + 2, n_knots - 1)
            M[row, i0] += 0.5 * (-u + 2.0 * u2 - u3)
            M[row, i1] += 0.5 * (2.0 - 5.0 * u2 + 3.0 * u3)
            M[row, i2] += 0.5 * (u + 4.0 * u2 - 3.0 * u3)
            M[row, i3] += 0.5 * (-u2 + u3)
        return M

    def forward(
        self,
        poses: torch.Tensor,
        ego_speed: Optional[torch.Tensor] = None,
        *,
        horizon: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Args:
            poses: ``[B, M, 8, 3]`` (or ``[B, 8, 3]``) candidate trajectories ``(x, y, yaw)`` at 0.5s..4.0s.
            ego_speed: Optional ``[B]`` or ``[B, 1]`` current forward speed (m/s).
            horizon: Optional override ``H in [15, 30]``.
        Returns:
            actions: ``[B, M, H, 2]`` (or ``[B, H, 2]``) continuous ``[acc, steer]`` in ``[-1, 1]``.
        """
        squeeze_mode = poses.ndim == 3
        if squeeze_mode:
            poses = poses.unsqueeze(1)
        B, M, T, D = poses.shape
        if T != 8 or D != 3:
            raise ValueError(f"Expected poses [B, M, 8, 3], got {tuple(poses.shape)}")
        H = self.horizon if horizon is None else int(horizon)
        if not (15 <= H <= self.horizon):
            raise ValueError(f"Requested horizon H={H} must be in [15, {self.horizon}]")

        # Prepend ego origin (0, 0, 0) at t=0 -> 9 knots [B, M, 9, 2].
        origin = torch.zeros((B, M, 1, 2), device=poses.device, dtype=poses.dtype)
        xy_knots = torch.cat([origin, poses[..., :2]], dim=-2)  # [B, M, 9, 2]
        basis = self.interp_basis[: H + 1].to(device=poses.device, dtype=poses.dtype)  # [H+1, 9]
        xy_10hz = torch.einsum("tk,bmkd->bmtd", basis, xy_knots)  # [B, M, H+1, 2]

        # Velocities at 10Hz: [B, M, H, 2]
        dxy = (xy_10hz[:, :, 1:] - xy_10hz[:, :, :-1]) / self.dt
        speed = torch.sqrt((dxy ** 2).sum(dim=-1) + 1e-4)  # smooth positive norm

        # Heading along trajectory tangent (with smooth fallback to 0 when nearly stationary).
        # Blend with ego initial heading (0 rad) at low speed so stationary candidates yield zero steer.
        motion_gate = torch.sigmoid((speed - 0.35) / 0.15)
        raw_yaw = torch.atan2(dxy[..., 1], dxy[..., 0] + 1e-4)
        yaw = raw_yaw * motion_gate  # [B, M, H]

        # Initial velocity v0 from ego_speed if provided, else first step speed.
        if ego_speed is not None:
            v0 = ego_speed.reshape(B, 1, 1).to(device=poses.device, dtype=poses.dtype).expand(B, M, 1)
        else:
            v0 = speed[:, :, :1]
        speed_prev = torch.cat([v0, speed[:, :, :-1]], dim=-1)
        accel = (speed - speed_prev) / self.dt  # m/s^2

        # Longitudinal command mapping: positive accel -> throttle scale, negative -> brake scale.
        acc_pos = accel / self.max_accel
        acc_neg = accel / self.max_decel
        acc_raw = torch.where(accel >= 0.0, acc_pos, acc_neg)
        # If nearly stopped and wanting to remain stopped, gently hold brake.
        stop_hold = -0.35 * (1.0 - torch.sigmoid((speed - 0.25) / 0.1))
        acc_cmd = torch.tanh(acc_raw + stop_hold)

        # Lateral steering via bicycle model: yaw_rate = d(yaw)/dt, curvature kappa = yaw_rate / max(v, 0.5).
        yaw_prev = torch.cat([torch.zeros_like(yaw[:, :, :1]), yaw[:, :, :-1]], dim=-1)
        dyaw = torch.atan2(torch.sin(yaw - yaw_prev), torch.cos(yaw - yaw_prev))
        yaw_rate = dyaw / self.dt
        curvature = yaw_rate / speed.clamp_min(0.6)
        # Math frame CCW (+yaw_rate = left) -> CARLA steer (+steer = right) => negate!
        steer_rad = -torch.atan(self.wheelbase * curvature)
        steer_cmd = torch.tanh(steer_rad / self.max_steer_rad) * motion_gate

        actions = torch.stack([acc_cmd, steer_cmd], dim=-1)
        if self.residual_mlp is not None:
            feat = torch.stack([speed / 15.0, accel / 5.0, yaw_rate, curvature, acc_cmd, steer_cmd], dim=-1)
            actions = torch.clamp(actions + 0.2 * torch.tanh(self.residual_mlp(feat)), -1.0, 1.0)

        return actions.squeeze(1) if squeeze_mode else actions


def _bev_channel_lookup(
    bev_ch: torch.Tensor,
    ego_c: torch.Tensor,
    *,
    ppm: float = 2.5,
    ev_to_bottom: int = 24,
    dilate_ks: int = 3,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample a binary BEV channel ``[B, H, W]`` at ego-center points ``ego_c [B, ..., 2]`` (math frame: +x fwd, +y left).

    Returns ``(values, in_bounds)`` with the same leading shape as ``ego_c[..., 0]``.
    """
    B, H, W = bev_ch.shape
    mask = (bev_ch.float() > 0.5).float().unsqueeze(1)  # [B, 1, H, W]
    if dilate_ks > 1:
        mask = F.max_pool2d(mask, kernel_size=dilate_ks, stride=1, padding=dilate_ks // 2)
    mask = mask.squeeze(1)

    fwd = ego_c[..., 0]
    lat = ego_c[..., 1]
    row = torch.round((H - 1 - ev_to_bottom) - fwd * ppm).long()
    col = torch.round(0.5 * (W - 1) - lat * ppm).long()
    in_bounds = (row >= 0) & (row < H) & (col >= 0) & (col < W)
    row_c = row.clamp(0, H - 1)
    col_c = col.clamp(0, W - 1)

    lead_shape = fwd.shape
    b_idx = torch.arange(B, device=bev_ch.device).view(B, *([1] * (len(lead_shape) - 1))).expand_as(row_c)
    vals = mask[b_idx, row_c, col_c]
    return vals, in_bounds


def compute_physical_safety_gt(
    candidates: torch.Tensor,
    boxes: torch.Tensor,
    bmask: torch.Tensor,
    drivable_grid: Optional[torch.Tensor] = None,
    *,
    ego_half_len: float = 2.45,
    ego_half_wid: float = 0.92,
    bev_image: Optional[torch.Tensor] = None,
    gt_traj: Optional[torch.Tensor] = None,
    use_bev_route_compliance: bool = False,
    bev_route_gt_thresh: float = 0.85,
    bev_route_cand_thresh: float = 0.85,
    ped_static_weight: float = 1.0,
    return_weights: bool = False,
):
    """Compute binary physical safety ground truth ``(gt_collision, gt_offroad)`` for candidate poses.

    Uses exact Bench2Drive sidecar coordinates via ``physical_metrics.label_candidates_physical``
    (``EGO_R2C=1.35``, ``DRIVE_F0=-10.0, DRIVE_L0=-25.0, DRIVE_RES=0.5`` on ``(120, 100)`` raster).

    Optional upgrades:
      * ``use_bev_route_compliance=True`` with ``bev_image [B, 128, 128, 18]``: in non-borrowing /
        junction scenes (where expert ``gt_traj`` stays on ``ch 1: route`` >= ``bev_route_gt_thresh``),
        candidates leaving dilated ``ch 1: route`` are marked as ``gt_offroad = 1.0`` (route-lane
        compliance supervision without penalizing legitimate obstacle-borrowing maneuvers).
      * ``return_weights=True``: also returns ``col_weights [B, M]`` up-weighting pedestrian/cyclist
        and static-object collision negatives by ``ped_static_weight``.
    """
    from .physical_metrics import EGO_R2C, label_candidates_physical

    B, M, _, _ = candidates.shape
    dev = candidates.device
    dummy_gt = gt_traj if gt_traj is not None else candidates[:, 0]
    drive = (
        drivable_grid
        if drivable_grid is not None
        else torch.ones((B, 120, 100), device=dev, dtype=torch.uint8)
    )
    mets = label_candidates_physical(candidates, boxes, bmask, dummy_gt, drive)
    gt_collision = (1.0 - mets["no_at_fault_collisions"]).clamp(0.0, 1.0)
    gt_offroad = (
        (mets["drivable_area_compliance"] < 0.999).float()
        if drivable_grid is not None
        else torch.zeros((B, M), device=dev)
    )

    cand_f = candidates.float()
    ego_y = cand_f[..., 2]
    ego_c = cand_f[..., :2] + EGO_R2C * torch.stack([torch.cos(ego_y), torch.sin(ego_y)], dim=-1)

    if use_bev_route_compliance and bev_image is not None:
        bev_dev = bev_image.to(dev)
        route_ch = bev_dev[..., 1]  # [B, 128, 128]
        has_route = (route_ch.float() > 0.5).flatten(1).any(dim=1)  # [B]
        if gt_traj is not None:
            gt_f = gt_traj.to(dev).float()
            gt_y = gt_f[..., 2]
            gt_c = gt_f[..., :2] + EGO_R2C * torch.stack([torch.cos(gt_y), torch.sin(gt_y)], dim=-1)
            gt_vals, gt_ib = _bev_channel_lookup(route_ch, gt_c, dilate_ks=3)
            gt_on_route = torch.where(gt_ib, gt_vals, torch.ones_like(gt_vals)).mean(dim=-1)
            non_borrowing = has_route & (gt_on_route >= float(bev_route_gt_thresh))
        else:
            # Fallback when gt_traj is absent: enforce route mask if static obstacles do not overlap route.
            static_ch = bev_dev[..., 4]
            blocked_route = ((route_ch.float() > 0.5) & (static_ch.float() > 0.5)).flatten(1).any(dim=1)
            non_borrowing = has_route & (~blocked_route)

        cand_vals, cand_ib = _bev_channel_lookup(route_ch, ego_c, dilate_ks=3)
        cand_on_route = torch.where(cand_ib, cand_vals, torch.ones_like(cand_vals)).mean(dim=-1)  # [B, M]
        off_route_viol = ((cand_on_route < float(bev_route_cand_thresh)) & non_borrowing[:, None]).float()
        gt_offroad = torch.maximum(gt_offroad, off_route_viol)

    if not return_weights:
        return gt_collision, gt_offroad

    col_weights = torch.ones((B, M), device=dev, dtype=torch.float32)
    if float(ped_static_weight) > 1.0:
        is_ped_or_static = torch.zeros((B, M), device=dev, dtype=torch.bool)
        # 1. Check BEV static (ch 4) and current walker (ch 17) occupancy along colliding candidates.
        if bev_image is not None:
            bev_dev = bev_image.to(dev)
            ped_static_ch = ((bev_dev[..., 4].float() > 0.5) | (bev_dev[..., 17].float() > 0.5)).float()
            ps_vals, ps_ib = _bev_channel_lookup(ped_static_ch, ego_c, dilate_ks=3)
            hit_ps_bev = (torch.where(ps_ib, ps_vals, torch.zeros_like(ps_vals)) > 0.5).any(dim=-1)
            is_ped_or_static = is_ped_or_static | hit_ps_bev
        # 2. Small-footprint obstacle heuristic from boxes_sidecar (pedestrians / cyclists / cones: max half-extent < 1.2m).
        boxes_f = boxes.to(dev).float()
        bmask_b = bmask.to(dev).bool() & torch.isfinite(boxes_f).all(-1)
        small_box = (boxes_f[:, 1:, :, 3:5].amax(dim=-1) < 1.2) & bmask_b[:, 1:]  # [B, 8, A]
        if small_box.any():
            small_mask = small_box.any(dim=(1, 2))[:, None]  # [B, 1]
            is_ped_or_static = is_ped_or_static | (small_mask & (gt_collision > 0.5))
        boost_mask = (gt_collision > 0.5) & is_ped_or_static
        col_weights = torch.where(boost_mask, torch.full_like(col_weights, float(ped_static_weight)), col_weights)

    return gt_collision, gt_offroad, col_weights


class CLIVScorer(nn.Module):
    """Counterfactual Latent Imagination Value Scorer built directly on frozen HR-v2 dynamics + Critic.

    Design invariants:
      1. Frozen HR prior dynamics ``p_phi`` stays strictly frozen (zero parameter gradients), while
         Straight-Through differentiation propagates multi-step counterfactual gradients through ``p_phi``
         back to the belief state ``s_t`` and ``CameraToBeliefAdapter``.
      2. Reward ``r_hat``, Continuation ``c_hat``, and Critic ``V_psi`` are 100% locked to the frozen
         HR closed-loop teacher (NEVER overwritten by open-loop/sidecar labels).
      3. Physical safety GT (``boxes_sidecar + drivable_sidecar``) ONLY anchors the lightweight residual
         safety gate (``safety_anchor_head``) for collision & off-road probabilities.
    """

    def __init__(
        self,
        *,
        horizon: int = 30,
        discount: float = 0.997,
        beta_epist: float = 0.25,
        value_shift: float = 10.0,
        feat_dim: int = 1536,
        wheelbase: float = 2.875,
        max_steer_rad: float = 1.22,
        max_accel: float = 4.0,
        max_decel: float = 6.0,
        use_kinematic_residual: bool = False,
        b2d_horizons: Sequence[int] = (5, 10, 15, 30),
        imag_latent_weight: float = 1.0,
        imag_q_weight: float = 0.25,
        imag_b2d_weight: float = 0.15,
        dual_gate_mode: str = "min",
    ):
        super().__init__()
        if not (15 <= int(horizon) <= 30):
            raise ValueError(f"CLIV horizon must be in [15, 30], got {horizon}")
        if dual_gate_mode not in ("min", "geom"):
            raise ValueError(f"Unsupported dual_gate_mode={dual_gate_mode!r}; expected 'min' or 'geom'")
        self.horizon = int(horizon)
        self.discount = float(discount)
        self.beta_epist = float(beta_epist)
        self.value_shift = float(value_shift)
        self.b2d_horizons = tuple(int(h) for h in b2d_horizons)
        self.imag_latent_weight = float(imag_latent_weight)
        self.imag_q_weight = float(imag_q_weight)
        self.imag_b2d_weight = float(imag_b2d_weight)
        self.dual_gate_mode = str(dual_gate_mode)

        self.kinematic_bridge = DifferentiableKinematicBridge(
            horizon=self.horizon,
            wheelbase=wheelbase,
            max_steer_rad=max_steer_rad,
            max_accel=max_accel,
            max_decel=max_decel,
            use_residual_calibrator=use_kinematic_residual,
        )
        # Lightweight zero-initialized residual safety anchor (ONLY for [collision, offroad] logits).
        # Critic V_psi and Reward r_hat remain 100% locked to frozen HR teacher!
        self.safety_anchor_head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Linear(feat_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 2),
        )
        nn.init.zeros_(self.safety_anchor_head[-1].weight)
        nn.init.zeros_(self.safety_anchor_head[-1].bias)

    def rollout_counterfactual(
        self,
        hr_teacher: HRv2WorldModelCore,
        init_state: Dict[str, torch.Tensor],
        actions: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Parallel H-step counterfactual rollout through frozen HR prior dynamics ``p_phi``.

        Args:
            hr_teacher: Frozen ``HRv2WorldModelCore``.
            init_state: Belief state ``{deter: [B, 512], stoch: [B, 32, 32], logit: [B, 32, 32]}``.
            actions: ``[B, M, H, 2]`` candidate 10Hz control sequences.
        Returns:
            feats: ``[B, M, H, 1536]`` rolled-out latent features.
            prior_entropies: ``[B, M, H]`` normalized categorical entropies in ``[0, 1]`` for ``U_epist``.
        """
        B, M, H, A = actions.shape
        if A != 2:
            raise ValueError(f"Expected 2D actions [acc, steer], got dim {A}")
        # Expand init_state across M candidates: [B*M, ...]
        state = {
            k: v[:, None].expand(B, M, *v.shape[1:]).reshape(B * M, *v.shape[1:])
            for k, v in init_state.items()
        }
        flat_actions = actions.reshape(B * M, H, 2)

        feats = []
        entropies = []
        max_ent = float(hr_teacher.dynamics._stoch) * math.log(float(hr_teacher.dynamics._discrete))
        for t in range(H):
            state = hr_teacher.dynamics.img_step(
                state, flat_actions[:, t], sample=False, straight_through=True
            )
            feats.append(hr_teacher.dynamics.get_feat(state))
            probs = hr_teacher.dynamics._unimix_probs(state["logit"].float())
            ent = -(probs * probs.clamp_min(1e-8).log()).sum(dim=(-2, -1)) / max_ent
            entropies.append(ent)

        feats_t = torch.stack(feats, dim=1).reshape(B, M, H, -1)
        ent_t = torch.stack(entropies, dim=1).reshape(B, M, H)
        return feats_t, ent_t

    def evaluate_rollout(
        self,
        hr_teacher: HRv2WorldModelCore,
        feats: torch.Tensor,
        prior_entropies: torch.Tensor,
        *,
        apply_safety_anchor: bool = True,
        phys_gate_s1: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute Unified Risk-Sensitive Bellman Utility from rolled-out latent features.

        ``U = S_safe * [Q_H(r_hat, c_hat, V_psi) - beta * U_epist]``
        """
        B, M, H, Fdim = feats.shape
        flat_feats = feats.reshape(B * M, H, Fdim)

        # 1. Locked HR closed-loop Reward, Continuation, and Terminal Critic Value.
        rewards = hr_teacher.predict_reward(flat_feats).reshape(B, M, H)          # r_hat_1..H
        conts = hr_teacher.predict_cont(flat_feats).reshape(B, M, H)              # c_hat_1..H
        v_term = hr_teacher.predict_value(feats[:, :, -1]).reshape(B, M)          # V_psi(s_H)

        # Cumulative effective discount: prod_{j < k} (gamma * c_hat_j)
        gamma_c = self.discount * conts
        ones = torch.ones((B, M, 1), device=feats.device, dtype=gamma_c.dtype)
        cum_disc = torch.cumprod(torch.cat([ones, gamma_c[:, :, :-1]], dim=-1), dim=-1)  # [B, M, H]
        term_disc = cum_disc[:, :, -1] * gamma_c[:, :, -1]
        q_h = (cum_disc * rewards).sum(dim=-1) + term_disc * v_term               # [B, M]

        # 2. Epistemic uncertainty U_epist (mean normalized prior entropy across H steps).
        u_epist = prior_entropies.mean(dim=-1)                                    # [B, M]

        # 3. Safety Gate S_safe from HR B2D risk head + physical safety conjugate residual anchor.
        b2d_logits = hr_teacher.predict_b2d(flat_feats, return_logits=True, horizons=self.b2d_horizons)
        b2d_logits = b2d_logits.reshape(B, M, -1, 9)
        b2d_probs = torch.sigmoid(b2d_logits)
        # B2D risk channels: [0]=collision, [1]=red_light, [2]=stop_sign, [3]=off_route/blocked/stuck
        b2d_peak_logits = b2d_logits[..., :4].amax(dim=-2)                        # [B, M, 4]

        # Residual physical safety logits anchored ONLY on [collision (ch 0), offroad (ch 3)].
        feat_summary = 0.5 * (feats.mean(dim=2) + feats[:, :, -1])                # [B, M, 1536]
        anchor_delta = self.safety_anchor_head(feat_summary)                      # [B, M, 2]
        col_logit = b2d_peak_logits[..., 0] + (anchor_delta[..., 0] if apply_safety_anchor else 0.0)
        off_logit = b2d_peak_logits[..., 3] + (anchor_delta[..., 1] if apply_safety_anchor else 0.0)
        tl_prob = b2d_probs[..., 1].amax(dim=-1)
        stop_prob = b2d_probs[..., 2].amax(dim=-1)

        p_col = torch.sigmoid(col_logit)
        p_off = torch.sigmoid(off_logit)
        p_unsafe = torch.maximum(torch.maximum(p_col, p_off), torch.maximum(tl_prob, stop_prob))
        s_safe_cliv = (1.0 - p_unsafe).clamp(0.0, 1.0).square()                   # [B, M]

        # Optional conservative dual safety-gate fusion with Stage-1 PhysSafetyScorerHead gate.
        if phys_gate_s1 is not None:
            gate_s1 = phys_gate_s1.to(device=s_safe_cliv.device, dtype=s_safe_cliv.dtype).clamp(0.0, 1.0)
            if self.dual_gate_mode == "geom":
                s_safe = torch.sqrt((s_safe_cliv * gate_s1).clamp_min(1e-8))
            else:
                s_safe = torch.minimum(s_safe_cliv, gate_s1)
        else:
            s_safe = s_safe_cliv

        # 4. Risk-Sensitive Bellman Utility U = S_safe * [Q_H^+ - beta * U_epist].
        # Softplus shift guarantees positive Bellman utility scale before multiplicative S_safe gating
        # so higher crash risk NEVER inflates a negative Q_H.
        raw_net_value = q_h - self.beta_epist * u_epist
        positive_value = F.softplus(raw_net_value + self.value_shift)
        utility = s_safe * positive_value                                         # [B, M]

        return {
            "utility": utility,
            "q_h": q_h,
            "v_term": v_term,
            "rewards": rewards,
            "conts": conts,
            "u_epist": u_epist,
            "s_safe": s_safe,
            "s_safe_cliv": s_safe_cliv,
            "col_logit": col_logit,
            "off_logit": off_logit,
            "p_col": p_col,
            "p_off": p_off,
            "b2d_probs": b2d_probs,
            "feats": feats,
        }

    def forward(
        self,
        hr_teacher: HRv2WorldModelCore,
        init_state: Dict[str, torch.Tensor],
        candidates: torch.Tensor,
        *,
        ego_speed: Optional[torch.Tensor] = None,
        horizon: Optional[int] = None,
        apply_safety_anchor: bool = True,
        phys_gate_s1: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        actions = self.kinematic_bridge(candidates, ego_speed=ego_speed, horizon=horizon)
        feats, entropies = self.rollout_counterfactual(hr_teacher, init_state, actions)
        out = self.evaluate_rollout(
            hr_teacher,
            feats,
            entropies,
            apply_safety_anchor=apply_safety_anchor,
            phys_gate_s1=phys_gate_s1,
        )
        out["actions_10hz"] = actions
        return out

    def counterfactual_imagination_loss(
        self,
        hr_teacher: HRv2WorldModelCore,
        student_state: Dict[str, torch.Tensor],
        teacher_state: Dict[str, torch.Tensor],
        actions: torch.Tensor,
        *,
        return_aux: bool = False,
    ):
        """Straight-Through Multi-Step Counterfactual Latent Trajectory Distillation Loss ``L_imag``.

        Rolls out both ``student_state`` (from ``CameraToBeliefAdapter``, requires_grad=True) and
        ``teacher_state`` (from privileged 18ch BEV, no_grad) through frozen ``p_phi`` under the
        same counterfactual action sequences, pushing multi-step dynamics gradients straight through
        frozen ``p_phi`` back to ``CameraToBeliefAdapter``.
        """
        student_feats, student_ent = self.rollout_counterfactual(hr_teacher, student_state, actions)
        with torch.no_grad():
            t_state_det = {k: v.detach() for k, v in teacher_state.items()}
            teacher_feats, teacher_ent = self.rollout_counterfactual(hr_teacher, t_state_det, actions.detach())
            teacher_eval = self.evaluate_rollout(hr_teacher, teacher_feats, teacher_ent, apply_safety_anchor=False)

        student_eval = self.evaluate_rollout(hr_teacher, student_feats, student_ent, apply_safety_anchor=False)

        # Exponentially weighted multi-step latent trajectory alignment (early steps slightly higher weight).
        H = student_feats.shape[2]
        step_w = torch.linspace(1.2, 0.8, steps=H, device=student_feats.device, dtype=torch.float32)
        step_w = step_w / step_w.sum()

        l1_per_step = F.smooth_l1_loss(
            student_feats.float(), teacher_feats.detach().float(), reduction="none"
        ).mean(dim=(0, 1, 3))
        cos_per_step = (
            1.0 - F.cosine_similarity(student_feats.float(), teacher_feats.detach().float(), dim=-1)
        ).mean(dim=(0, 1))
        loss_latent = (step_w * (l1_per_step + cos_per_step)).sum()

        # Value & B2D risk consistency under counterfactual rollout (locked to frozen HR teacher heads).
        # Use symlog scaling on Q_H (matching HR-v2 symlog_disc critic) so raw Q magnitude (~50-100)
        # never swamps MR-CMBD latent / KL / BEV alignment losses.
        s_q_sym = torch.sign(student_eval["q_h"].float()) * torch.log1p(student_eval["q_h"].float().abs())
        t_q_sym = torch.sign(teacher_eval["q_h"].detach().float()) * torch.log1p(teacher_eval["q_h"].detach().float().abs())
        loss_q = F.smooth_l1_loss(s_q_sym, t_q_sym)
        loss_b2d = F.smooth_l1_loss(student_eval["b2d_probs"].float(), teacher_eval["b2d_probs"].detach().float())

        total = (
            self.imag_latent_weight * loss_latent
            + self.imag_q_weight * loss_q
            + self.imag_b2d_weight * loss_b2d
        )
        metrics = {
            "imag_total": total.detach(),
            "imag_latent": loss_latent.detach(),
            "imag_q_l1": loss_q.detach(),
            "imag_b2d_l1": loss_b2d.detach(),
            "imag_feat_cos": (1.0 - cos_per_step.mean()).detach(),
        }
        if return_aux:
            aux = {
                "student_feats": student_feats.detach(),
                "student_ent": student_ent.detach(),
                "teacher_eval": teacher_eval,
            }
            return total, metrics, aux
        return total, metrics

    def physical_safety_anchor_loss(
        self,
        cliv_out: Dict[str, torch.Tensor],
        gt_collision: torch.Tensor,
        gt_offroad: torch.Tensor,
        *,
        col_weights: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Physical Safety GT Conjugate Anchoring (ONLY collision & off-road safety logits)."""
        if col_weights is not None:
            w = col_weights.to(device=cliv_out["col_logit"].device, dtype=torch.float32).clamp_min(1e-6)
            l_col_elem = F.binary_cross_entropy_with_logits(
                cliv_out["col_logit"].float(), gt_collision.float(), reduction="none"
            )
            l_col = (l_col_elem * w).sum() / w.sum().clamp_min(1.0)
        else:
            l_col = F.binary_cross_entropy_with_logits(cliv_out["col_logit"].float(), gt_collision.float())
        l_off = F.binary_cross_entropy_with_logits(cliv_out["off_logit"].float(), gt_offroad.float())
        total = l_col + l_off
        return total, {
            "safety_anchor_total": total.detach(),
            "safety_anchor_col": l_col.detach(),
            "safety_anchor_off": l_off.detach(),
        }
