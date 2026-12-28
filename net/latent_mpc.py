"""Pure-HR test-time latent constrained MPC over the pretrained RSSM + B2D head.

Zero retraining required: uses only HR's own ``wm.dynamics``, ``wm.heads["reward"]``,
``wm.heads["b2d"]``, and ``_task_behavior.{actor, value}`` to roll out ``N`` candidate
action sequences in latent space and pick the safest high-utility maneuver.
"""
from __future__ import annotations

import numpy as np
import torch

import net.b2d as b2d_net
import utils.b2d as b2d_utils


def _build_primitive_prefixes(device: torch.device, dtype: torch.dtype, prefix_len: int = 10):
    """16 structured kinematic safety/maneuver prefixes of shape (16, prefix_len, 2)."""
    t = torch.arange(prefix_len, device=device, dtype=dtype)
    half = prefix_len // 2
    prims = []

    def const(acc: float, steer: float):
        a = torch.full((prefix_len, 2), 0.0, device=device, dtype=dtype)
        a[:, 0] = acc
        a[:, 1] = steer
        return a

    def s_curve(acc: float, steer: float):
        a = torch.zeros((prefix_len, 2), device=device, dtype=dtype)
        a[:, 0] = acc
        a[:half, 1] = steer
        a[half:, 1] = -0.75 * steer
        return a

    # 1..4: Longitudinal safety & braking
    prims.append(const(-1.00, 0.00))   # emergency full brake
    prims.append(const(-0.70, 0.00))   # hard brake
    prims.append(const(-0.40, 0.00))   # moderate brake
    prims.append(const(-0.10, 0.00))   # gentle coast/yield
    # 5..7: Longitudinal launch / creep / cruise
    prims.append(const(0.25, 0.00))    # gentle creep forward (deadlock breaker)
    prims.append(const(0.45, 0.00))    # steady launch
    prims.append(const(0.65, 0.00))    # cruise acceleration
    # 8..11: Left / right smooth obstacle detour S-curves
    prims.append(s_curve(0.25, -0.28))
    prims.append(s_curve(0.45, -0.28))
    prims.append(s_curve(0.25, 0.28))
    prims.append(s_curve(0.45, 0.28))
    # 12..13: Braking + evasive steering
    prims.append(const(-0.50, -0.32))
    prims.append(const(-0.50, 0.32))
    # 14..16: Turn / lane-change commitments
    prims.append(const(0.30, -0.38))
    prims.append(const(0.30, 0.38))
    prims.append(const(0.15, 0.00))    # very slow probe
    del t
    return torch.stack(prims, dim=0)  # (16, prefix_len, 2)


class LatentConstrainedMPC:
    """Constrained shooting planner in HR's learned RSSM latent space."""

    def __init__(
        self,
        policy,
        *,
        num_candidates: int = 32,
        horizon: int = 30,
        prefix_len: int = 10,
        w_coll: float = 8.0,
        w_red: float = 6.0,
        w_stop: float = 5.0,
        w_off: float = 3.0,
        w_ttc: float = 1.5,
        w_outside: float = 1.2,
        w_return: float = 0.65,
        w_progress: float = 1.20,
        w_comfort: float = 0.35,
        w_smooth: float = 0.25,
        actor_prior_bonus: float = 0.08,
        impasse_ticks: int = 30,
        impasse_speed_thresh: float = 0.25,
        impasse_progress_bonus: float = 0.55,
    ):
        self.policy = policy
        self.num_candidates = max(18, int(num_candidates))
        max_h = max(b2d_utils.HORIZONS) if hasattr(b2d_utils, "HORIZONS") else 30
        self.horizon = int(min(max(horizon, 15), max_h))
        self.prefix_len = int(min(prefix_len, self.horizon))
        self.w_coll = float(w_coll)
        self.w_red = float(w_red)
        self.w_stop = float(w_stop)
        self.w_off = float(w_off)
        self.w_ttc = float(w_ttc)
        self.w_outside = float(w_outside)
        self.w_return = float(w_return)
        self.w_progress = float(w_progress)
        self.w_comfort = float(w_comfort)
        self.w_smooth = float(w_smooth)
        self.actor_prior_bonus = float(actor_prior_bonus)
        self.impasse_ticks = int(impasse_ticks)
        self.impasse_speed_thresh = float(impasse_speed_thresh)
        self.impasse_progress_bonus = float(impasse_progress_bonus)
        self._prev_action = None
        self._stuck_ticks = 0
        self._prim_cache = {}
        self._noise_cache = {}

    def reset(self):
        self._prev_action = None
        self._stuck_ticks = 0

    def _get_primitives(self, device, dtype):
        key = (device, dtype)
        if key not in self._prim_cache:
            self._prim_cache[key] = _build_primitive_prefixes(device, dtype, self.prefix_len)
        return self._prim_cache[key]

    def _get_perturbation_bank(self, n_pert: int, device, dtype):
        """Deterministic temporally-smooth perturbation bank around the actor mode."""
        key = (n_pert, self.horizon, device, dtype)
        if key not in self._noise_cache:
            gen = torch.Generator(device="cpu").manual_seed(2026)
            # Temporally correlated AR(1) perturbations (rho=0.8) across H steps
            eps = torch.zeros((n_pert, self.horizon, 2), dtype=torch.float32)
            # First 4 perturbations are systematic longitudinal/lateral biases
            presets = [
                (-0.35, 0.00),
                (-0.65, 0.00),
                (0.25, 0.00),
                (0.00, -0.22),
                (0.00, 0.22),
            ]
            for idx, (da, ds) in enumerate(presets[:n_pert]):
                eps[idx, : self.prefix_len, 0] = da
                eps[idx, : self.prefix_len, 1] = ds
            # Remaining perturbations: AR(1) exploration around actor
            start_rand = min(len(presets), n_pert)
            if start_rand < n_pert:
                z = torch.zeros((n_pert - start_rand, 2), dtype=torch.float32)
                for t in range(self.horizon):
                    step_noise = torch.randn((n_pert - start_rand, 2), generator=gen)
                    z = 0.80 * z + 0.60 * step_noise
                    decay = 1.0 if t < self.prefix_len else 0.35
                    eps[start_rand:, t, 0] = z[:, 0] * 0.35 * decay
                    eps[start_rand:, t, 1] = z[:, 1] * 0.22 * decay
            self._noise_cache[key] = eps.to(device=device, dtype=dtype)
        return self._noise_cache[key]

    @torch.no_grad()
    def plan(self, latent: dict, ego_speed: float = 0.0):
        """Select the optimal action (shape [1, 2] tensor on policy device)."""
        wm = self.policy._wm
        dynamics = wm.dynamics
        actor = self.policy._task_behavior.actor
        value_head = self.policy._task_behavior.value
        device = next(actor.parameters()).device

        if ego_speed < self.impasse_speed_thresh:
            self._stuck_ticks += 1
        else:
            self._stuck_ticks = 0

        N = self.num_candidates
        H = self.horizon
        prims = self._get_primitives(device, torch.float32)  # (16, P, 2)
        n_prims = prims.shape[0]
        n_pert = N - 1 - n_prims  # idx 0 = pure actor, 1..n_pert = perturbed actor, rest = primitives
        pert_bank = self._get_perturbation_bank(n_pert, device, torch.float32)

        # Broadcast batch=1 posterior latent -> N candidates
        state = {k: v.expand(N, *v.shape[1:]).clone() for k, v in latent.items()}
        feats_list = []
        actions_list = []

        for t in range(H):
            feat_t = dynamics.get_feat(state)
            mode_act = actor(feat_t).mode()  # (N, 2)
            act = mode_act.clone()
            if n_pert > 0:
                act[1 : 1 + n_pert] = mode_act[1 : 1 + n_pert] + pert_bank[:, t]
            if t < self.prefix_len:
                act[1 + n_pert :] = prims[:, t]
            elif t < min(20, H):
                # Keep full emergency brake (prim index 0) engaged for 2.0s
                act[1 + n_pert] = prims[0, -1]
            act = act.clamp(-1.0, 1.0)
            actions_list.append(act)
            state = dynamics.img_step(state, act.clone(), sample=False)
            feats_list.append(dynamics.get_feat(state))

        feats = torch.stack(feats_list, dim=1)      # (N, H, feat_dim)
        actions = torch.stack(actions_list, dim=1)  # (N, H, 2)

        # 1. Discounted imagination return from reward + terminal value
        gamma = float(getattr(self.policy._config, "discount", 0.997))
        gammas = torch.pow(
            torch.full((H,), gamma, device=device, dtype=torch.float32),
            torch.arange(H, device=device, dtype=torch.float32),
        )
        rew = wm.heads["reward"](feats).mode().squeeze(-1).float()  # (N, H)
        val_last = value_head(feats[:, -1]).mode().squeeze(-1).float()  # (N,)
        ret = (rew * gammas[None, :]).sum(dim=1) + (gamma ** H) * val_last
        ret_norm = (ret - ret.mean()) / (ret.std(unbiased=False) + 1e-4)

        # 2. Multi-horizon B2D safety & driving quality predictions (9 channels)
        if "b2d" in wm.heads:
            y = b2d_net.predict(wm.heads["b2d"], feats)  # (N, K, 9)
            w_h = y.new_tensor(b2d_net.WEIGHTS[: y.shape[1]])
            w_h = w_h / w_h.sum().clamp_min(1e-6)

            p_coll = y[..., 0].amax(dim=1)
            p_red = y[..., 1].amax(dim=1)
            p_stop = y[..., 2].amax(dim=1)
            p_off = y[..., 3].amax(dim=1)
            ttc_danger = (y[..., 4] * w_h[None, :]).sum(dim=1)
            progress = (y[..., 5] * w_h[None, :]).sum(dim=1)
            outside = (y[..., 6] * w_h[None, :]).sum(dim=1)
            comfort = (y[..., 8] * w_h[None, :]).sum(dim=1)

            # Smooth penalty + sharp barrier above safety thresholds
            barrier = (
                12.0 * torch.relu(p_coll - 0.22).square()
                + 10.0 * torch.relu(p_red - 0.25).square()
                + 8.0 * torch.relu(p_stop - 0.25).square()
                + 5.0 * torch.relu(p_off - 0.35).square()
            )
            risk_pen = (
                self.w_coll * p_coll
                + self.w_red * p_red
                + self.w_stop * p_stop
                + self.w_off * p_off
                + self.w_ttc * ttc_danger
                + self.w_outside * outside
                + barrier
            )
            utility = self.w_return * ret_norm + self.w_progress * progress + self.w_comfort * comfort

            # Anti-impasse tie-breaker: only when prolonged standstill & safe to move
            if (
                self._stuck_ticks >= self.impasse_ticks
                and float(p_red[0]) < 0.25
                and float(p_stop[0]) < 0.25
                and float(p_coll[0]) < 0.25
            ):
                safe_move = ((p_coll < 0.20) & (p_red < 0.20) & (p_stop < 0.20)).float()
                utility = utility + self.impasse_progress_bonus * safe_move * progress
        else:
            risk_pen = torch.zeros(N, device=device, dtype=torch.float32)
            utility = self.w_return * ret_norm

        # 3. Action smoothness wrt previous executed command + small actor prior bonus
        if self._prev_action is not None:
            da = actions[:, 0] - self._prev_action[None, :]
            smooth_pen = self.w_smooth * (da[:, 0].square() + 1.5 * da[:, 1].square())
        else:
            smooth_pen = torch.zeros(N, device=device, dtype=torch.float32)

        score = utility - risk_pen - smooth_pen
        score[0] = score[0] + self.actor_prior_bonus

        best_idx = int(torch.argmax(score).item())
        chosen = actions[best_idx, 0].clamp(-1.0, 1.0)
        self._prev_action = chosen.detach().clone()
        return chosen.unsqueeze(0)
