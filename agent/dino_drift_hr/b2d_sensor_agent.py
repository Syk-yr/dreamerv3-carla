"""Official Bench2Drive 4-Cam AutonomousAgent (Track.SENSORS) for DinoDrift-HR.

Compatible with ``/root/HR/eval_bench2drive.py`` (via ``eval_bench2drive_patch.diff``) and
standalone Bench2Drive Leaderboard evaluation.

Features:
  * Exact 4 Bench2Drive RGB cameras (``rgb_front``, ``rgb_back``, ``rgb_front_left``, ``rgb_front_right``)
    at ``1600x900`` raw -> ``1148x672`` model input.
  * Multi-rate Bayesian filtering: records every 10Hz executed CARLA ``[acc, steer]`` action (5 actions
    per 0.5s window) and runs 2Hz ``DinoDriftHRModel.infer_step`` (5x 10Hz ``img_step`` + 1x 2Hz ``obs_step``
    + parallel H=30 CLIV counterfactual rollout over 20 candidate trajectories).
  * 20Hz longitudinal/lateral PID trajectory tracking.
  * Pure vision-only ``Track.SENSORS``: zero privileged BEV, zero World4Scorer.
"""
from __future__ import annotations

from collections import deque
from functools import lru_cache
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

try:
    import carla
    from leaderboard.autoagents.autonomous_agent import AutonomousAgent, Track
except ImportError:  # Allows offline unit testing of pure control/scoring helpers without CARLA installed.
    carla = None  # type: ignore[assignment]
    AutonomousAgent = object  # type: ignore[assignment,misc]
    Track = None  # type: ignore[assignment]

from dino_drift_hr.config import B2D_CAMERA_ORDER, B2D_MODEL_SIZE, B2D_RAW_SIZE, DinoDriftHRConfig
from dino_drift_hr.encoder import preprocess_four_view_rgb
from dino_drift_hr.model import DinoDriftHRModel
from dino_drift_hr.inference import load_inference_weights
from dino_drift_hr.physical_metrics import composite_physical_score


def get_entry_point() -> str:
    return "DinoDriftHRSensorAgent"


B2D_CAMS = {
    "rgb_front":       dict(x=0.80,  y=0.00,  z=1.60, yaw=0.0,   fov=70.0),
    "rgb_back":        dict(x=-2.00, y=0.00,  z=1.60, yaw=180.0, fov=110.0),
    "rgb_front_left":  dict(x=0.27,  y=-0.55, z=1.60, yaw=-55.0, fov=70.0),
    "rgb_front_right": dict(x=0.27,  y=0.55,  z=1.60, yaw=55.0,  fov=70.0),
}
B2D_W, B2D_H = B2D_RAW_SIZE
MODEL_W, MODEL_H = B2D_MODEL_SIZE

REPLAN_TICKS = 10   # 2 Hz planning @ 20 Hz simulation
ACTION_STRIDE = 2   # 10 Hz real-action recording @ 20 Hz simulation (5 actions per 0.5 s)
DT = 0.05
AIM_NEAR, AIM_FAR, AIM_SWITCH = 4.0, 10.0, 6.5
DESIRED_GAIN, CLIP_DELTA, MAX_THROTTLE = 2.0, 0.25, 0.75
BRAKE_MIN, BRAKE_RATIO = 0.15, 1.1
CREEP_AFTER, CREEP_THROTTLE = 12.0, 0.4
DEFAULT_ROUTE_ALIGN = 2.0
SMOOTH_MAX_THROTTLE = 0.60
THROTTLE_SLEW_UP = 0.06
THROTTLE_SLEW_DOWN = 0.20
BRAKE_SLEW_UP = 0.10
BRAKE_SLEW_DOWN = 0.15
EMERGENCY_OVERSPEED = 3.0


def compute_robust_score_scale(
    score: np.ndarray,
    *,
    phys_probs: Optional[np.ndarray] = None,
    is_log_score: bool = True,
    max_scale: Optional[float] = None,
) -> float:
    """Compute outlier-resistant Winsorized score dispersion for route-alignment re-ranking.

    Prevents 1-2 colliding/unsafe candidates (e.g. ``log(1e-4) = -9.21`` in Stage-1 or ``0.0``
    in Stage-2 CLIV utility) from inflating ``score.std()`` by 10-30x and swamping the safety barrier,
    while preserving sufficient route-alignment authority among safe candidates.
    """
    arr = np.asarray(score, dtype=np.float64).reshape(-1)
    fin_mask = np.isfinite(arr)
    fin = arr[fin_mask]
    if fin.size < 2:
        return 0.0
    raw_std = float(fin.std())
    if raw_std <= 1e-6:
        return 0.0

    top_val = float(fin.max())
    if is_log_score:
        # Winsorize extreme unsafe tail at 2.0 nats below best mode (prevents -9.21 std blowup).
        winsor = np.clip(fin, top_val - 2.0, top_val)
        cap = 0.40 if max_scale is None else float(max_scale)
    else:
        # Stage-2 CLIV positive utility: winsorize zero-utility crash tail at 50% of upper-half median.
        med = float(np.median(fin))
        top_half = fin[fin >= med]
        top_med = float(np.median(top_half)) if top_half.size > 0 else top_val
        floor_u = top_med - 0.5 * max(abs(top_med), 1.0)
        winsor = np.clip(fin, floor_u, top_val)
        cap = (0.25 * max(abs(top_med), 1.0)) if max_scale is None else float(max_scale)

    w_std = float(winsor.std())
    scale = min(raw_std, w_std) if w_std > 1e-6 else raw_std
    return float(min(scale, cap))


def _sigmoid_np(x: np.ndarray | float) -> np.ndarray | float:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def compute_cliv_advantage_dual_v2_score(
    phys_scores: np.ndarray,
    q_h: np.ndarray,
    u_epist: np.ndarray,
    ego_speed: float,
    *,
    p_col: Optional[np.ndarray] = None,
    p_off: Optional[np.ndarray] = None,
    beta_epist: float = 0.25,
    col_weight: float = 0.15,
    off_weight: float = 0.15,
    alpha_min: float = 0.025,
    alpha_max: float = 0.085,
    speed_thresh: float = 2.8,
    speed_tau: float = 0.7,
    safety_env_ratio: float = 0.80,
    unc_gate_scale: float = 0.65,
) -> Tuple[np.ndarray, float]:
    """Bayesian CMDP dual-safety + risk-sensitive LCB + continuous state/entropy-gated scoring.

    Zero scene-specific branching; purely continuous state-dependent risk aversion:
      1. Dual safety log-barrier combining Stage-1 ``phys_scores`` with calibrated Stage-2
         ``p_col`` and BEV-route-compliant ``p_off`` probabilities.
      2. Risk-sensitive LCB counterfactual value ``Q_H - beta_epist * U_epist`` standardized
         strictly over the safe candidate subset so colliding outliers never skew mean/std.
      3. Smooth safety-envelope CMDP mask: positive Bellman bonuses apply only to candidates
         within the top safety envelope (preventing high-Q unsafe overrides), while negative
         Bellman penalties remain active on all candidates.
      4. Smooth continuous gate ``alpha_q(s)`` in ``[alpha_min, alpha_max]`` driven by
         ego-speed blockage ``sigmoid((speed_thresh - ego_speed) / speed_tau)`` and Stage-1
         top-safety/decision-entropy uncertainty.
    """
    s1 = np.asarray(phys_scores, dtype=np.float64).reshape(-1)
    q = np.asarray(q_h, dtype=np.float64).reshape(-1)
    u = np.asarray(u_epist, dtype=np.float64).reshape(-1)
    m = int(s1.size)

    l_s1 = np.log(np.clip(s1, 1e-4, 1.0))
    score = l_s1.copy()
    if p_col is not None and col_weight > 0.0:
        pc = np.asarray(p_col, dtype=np.float64).reshape(-1)
        score = score + float(col_weight) * np.log(np.clip(1.0 - pc, 1e-4, 1.0))
    if p_off is not None and off_weight > 0.0:
        po = np.asarray(p_off, dtype=np.float64).reshape(-1)
        score = score + float(off_weight) * np.log(np.clip(1.0 - po, 1e-4, 1.0))

    # Safe-subset LCB standardization (immune to crashing outliers' extreme negative Q_H).
    top_phys = max(float(s1.max()), 1e-4)
    net_q = q - float(beta_epist) * u
    safe_mask = s1 >= max(0.5 * top_phys, 0.25)
    if int(safe_mask.sum()) < min(3, m):
        top_k = np.argsort(s1)[-min(5, m):]
        safe_mask = np.zeros(m, dtype=bool)
        safe_mask[top_k] = True
    safe_q = net_q[safe_mask]
    mu_q = float(safe_q.mean())
    sd_q = max(float(safe_q.std()), 2.0)
    adv_raw = np.tanh(((net_q - mu_q) / sd_q) / 2.0)

    # Smooth safety-envelope CMDP gate: unsafe modes cannot receive positive Q_H boost.
    rel_safe = s1 / top_phys
    safe_env = _sigmoid_np((rel_safe - float(safety_env_ratio)) / 0.05)
    adv_cmdp = np.where(adv_raw > 0.0, adv_raw * safe_env, adv_raw)

    # Continuous blockage + Stage-1 decision-entropy gate alpha_q(s) in [alpha_min, alpha_max].
    g_spd = float(_sigmoid_np((float(speed_thresh) - float(ego_speed)) / max(float(speed_tau), 1e-3)))
    logits_s1 = l_s1 / 0.15
    logits_s1 = logits_s1 - float(logits_s1.max())
    probs_s1 = np.exp(logits_s1)
    probs_s1 = probs_s1 / max(float(probs_s1.sum()), 1e-8)
    ent_norm = float(-(probs_s1 * np.log(np.maximum(probs_s1, 1e-8))).sum() / max(math.log(max(m, 2)), 1e-6))
    g_unc = float(
        np.clip(
            0.5 * np.clip((0.86 - top_phys) / 0.20, 0.0, 1.0)
            + 0.5 * np.clip((ent_norm - 0.65) / 0.25, 0.0, 1.0),
            0.0,
            1.0,
        )
    )
    g_gate = float(np.clip(max(g_spd, float(unc_gate_scale) * g_unc), 0.0, 1.0))
    alpha_q = float(alpha_min) + (float(alpha_max) - float(alpha_min)) * g_gate

    final_score = (score + alpha_q * adv_cmdp).astype(np.float32)
    return final_score, alpha_q


def update_impasse_integral(
    impasse_sec: float,
    ego_speed: float,
    step_idx: int,
    *,
    dt: float = DT,
    warmup_ticks: int = 60,
    v_cutoff: float = 1.5,
    decay_rate: float = 2.0,
    max_sec: float = 22.0,
    distance_m: Optional[float] = None,
    progress_scale_m: float = 1.5,
) -> float:
    """Spatially discounted stationary time, integrated in simulation seconds.

    Solve dI/dt = 1 - (|dx| / (dt * progress_scale_m)) I exactly per tick.
    A stationary vehicle accumulates true elapsed seconds; steady progress at v
    has equilibrium progress_scale_m / v, even below the low-speed cutoff.
    Thus slow moving queues cannot indefinitely accumulate old stopping time.
    Cruise and filter warm-up clear all history; the downstream C1 speed gate
    is already exactly zero there. The state cap is the full-activation time.
    ``decay_rate`` is retained for old manifest compatibility, not used.
    """
    if int(step_idx) < int(warmup_ticks) or float(ego_speed) >= float(v_cutoff):
        return 0.0
    if not math.isfinite(dt) or dt <= 0.0 or not math.isfinite(ego_speed):
        return 0.0
    if progress_scale_m <= 0.0 or max_sec <= 0.0:
        raise ValueError("Impasse progress scale and cap must be positive")
    distance = max(0.0, float(ego_speed)) * dt if distance_m is None else float(distance_m)
    if not math.isfinite(distance) or distance < 0.0:
        return 0.0
    progress = distance / float(progress_scale_m)
    retention = math.exp(-progress)
    elapsed = dt if progress < 1e-8 else dt * (-math.expm1(-progress)) / progress
    return float(min(max_sec, max(0.0, float(impasse_sec)) * retention + elapsed))


def compute_cliv_advantage_dual_tr_score(
    phys_scores: np.ndarray,
    q_h: np.ndarray,
    u_epist: np.ndarray,
    ego_speed: float,
    *,
    p_col: Optional[np.ndarray] = None,
    p_off: Optional[np.ndarray] = None,
    beta_epist: float = 0.25,
    col_weight: float = 0.0,
    off_weight: float = 0.0,
    alpha_max: float = 0.095,
    v_thresh: float = 0.8,
    tau_v: float = 0.25,
    v_cutoff: float = 1.5,
    trust_ratio: float = 0.85,
    step_idx: Optional[int] = None,
    warmup_ticks: int = 60,
    impasse_sec: Optional[float] = None,
    impasse_t_min: float = 15.5,
    impasse_t_full: float = 22.0,
) -> Tuple[np.ndarray, float, float]:
    """Trust-Region Zero-Equilibrium CLIV scoring with MR-CMBD warm-up & sustained-impasse gate.

    Guarantees four strict mathematical invariants without any scenario-specific branching:
      1. Exact decoupled route-alignment scale: returns ``s1_log_std = log(clip(phys_scores, 1e-4, 1)).std()``
         so CLIV terms never inflate ``route_align * scale``.
      2. MR-CMBD warm-up guard: ``alpha == 0.0`` for ``step_idx < warmup_ticks`` (zero cold-start
         or standstill-launch phase drift).
      3. Zero cruising & brief-stop equilibrium: ``alpha(v, impasse_sec)`` is C1-smooth and hits
         exact ``0.0`` whenever ``v >= v_cutoff`` OR ``impasse_sec <= impasse_t_min``, guaranteeing
         bit-exact Stage-1 trajectory parity on free-flow, lane-change, and normal turning routes.
      4. Strict Stage-1 safety trust region: safe-subset LCB standardization ``Q_H - beta_epist * U_epist``
         with positive Bellman bonuses gated by ``sigmoid((s1/max(s1) - trust_ratio) / 0.04)``.
    """
    s1 = np.asarray(phys_scores, dtype=np.float64).reshape(-1)
    q = np.asarray(q_h, dtype=np.float64).reshape(-1)
    u = np.asarray(u_epist, dtype=np.float64).reshape(-1)
    m = int(s1.size)

    l_s1 = np.log(np.clip(s1, 1e-4, 1.0))
    s1_log_std = float(l_s1.std()) if m >= 2 else 0.0
    score = l_s1.copy()

    if p_col is not None and float(col_weight) > 0.0:
        pc = np.asarray(p_col, dtype=np.float64).reshape(-1)
        score = score + float(col_weight) * np.log(np.clip(1.0 - pc, 1e-4, 1.0))
    if p_off is not None and float(off_weight) > 0.0:
        po = np.asarray(p_off, dtype=np.float64).reshape(-1)
        score = score + float(off_weight) * np.log(np.clip(1.0 - po, 1e-4, 1.0))

    if step_idx is not None and int(step_idx) < int(warmup_ticks):
        alpha_q = 0.0
    else:
        # C1-smooth zero-equilibrium low-speed gate: exact 0.0 for v >= v_cutoff.
        sig_v = float(_sigmoid_np((float(v_thresh) - float(ego_speed)) / max(float(tau_v), 1e-3)))
        denom = max(float(v_cutoff) - float(v_thresh), 0.1)
        t_cut = float(np.clip((float(v_cutoff) - float(ego_speed)) / denom, 0.0, 1.0))
        smooth_cut = t_cut * t_cut * (3.0 - 2.0 * t_cut)
        g_imp = 1.0
        if impasse_sec is not None:
            imp_denom = max(float(impasse_t_full) - float(impasse_t_min), 1e-3)
            t_imp = float(np.clip((float(impasse_sec) - float(impasse_t_min)) / imp_denom, 0.0, 1.0))
            g_imp = t_imp * t_imp * (3.0 - 2.0 * t_imp)
        alpha_q = float(alpha_max) * sig_v * smooth_cut * g_imp

    if alpha_q > 0.0:
        top_phys = max(float(s1.max()), 1e-4)
        net_q = q - float(beta_epist) * u
        safe_mask = s1 >= max(0.5 * top_phys, 0.25)
        if int(safe_mask.sum()) < min(3, m):
            top_k = np.argsort(s1)[-min(5, m):]
            safe_mask = np.zeros(m, dtype=bool)
            safe_mask[top_k] = True
        safe_q = net_q[safe_mask]
        mu_q = float(safe_q.mean())
        sd_q = max(float(safe_q.std()), 2.0)
        adv_raw = np.tanh(((net_q - mu_q) / sd_q) / 2.0)

        rel_safe = s1 / top_phys
        tr_env = _sigmoid_np((rel_safe - float(trust_ratio)) / 0.04)
        adv_tr = np.where(adv_raw > 0.0, adv_raw * tr_env, adv_raw)
        score = score + alpha_q * adv_tr

    return score.astype(np.float32), alpha_q, s1_log_std


def compute_smooth_longitudinal_control(
    desired: float,
    speed: float,
    raw_throttle: float,
    prev_throttle: float,
    prev_brake: float,
    *,
    brake_min: float = BRAKE_MIN,
    brake_ratio: float = BRAKE_RATIO,
    max_throttle: float = SMOOTH_MAX_THROTTLE,
    throttle_slew_up: float = THROTTLE_SLEW_UP,
    throttle_slew_down: float = THROTTLE_SLEW_DOWN,
    brake_slew_up: float = BRAKE_SLEW_UP,
    brake_slew_down: float = BRAKE_SLEW_DOWN,
    emergency_overspeed: float = EMERGENCY_OVERSPEED,
) -> Tuple[float, float, bool]:
    """Smooth proportional deceleration + 20Hz slew-rate limiting with emergency full-brake bypass.

    Calibrated to CARLA Lincoln MKZ dynamics vs Bench2Drive comfort bounds:
      * Immediate throttle cut on any braking request (zero safety delay), with proportional cruise
        braking + slew-rate ramp to eliminate -15 m/s^2 binary slam spikes.
      * Emergency stops (desired < brake_min at speed >= 2.0 m/s, or overspeed >= 3.0 m/s) bypass
        the brake slew cap to preserve full emergency-braking safety margin.
    """
    is_stop_cmd = desired < brake_min
    overspeed = speed - desired
    need_brake = is_stop_cmd or (speed / max(desired, 0.1)) > brake_ratio

    if need_brake:
        throttle_target = 0.0
        if is_stop_cmd:
            if speed >= 2.0:
                brake_target = float(np.clip(0.35 + 0.15 * speed, 0.55, 1.0))
                is_emergency = True
            elif speed >= 0.6:
                brake_target = float(np.clip(0.18 + 0.14 * speed, 0.25, 0.45))
                is_emergency = False
            else:
                brake_target = 0.35
                is_emergency = False
        else:
            is_emergency = overspeed >= emergency_overspeed
            if is_emergency:
                brake_target = float(np.clip(0.45 + 0.15 * (overspeed - emergency_overspeed), 0.55, 1.0))
            else:
                brake_target = float(np.clip(0.14 * overspeed, 0.06, 0.50))
    else:
        throttle_target = float(np.clip(raw_throttle, 0.0, max_throttle))
        brake_target = 0.0
        is_emergency = False

    if is_emergency:
        throttle = 0.0
        brake = brake_target if brake_target >= prev_brake else max(brake_target, prev_brake - brake_slew_down)
    elif need_brake:
        throttle = 0.0
        brake = float(np.clip(brake_target, prev_brake - brake_slew_down, prev_brake + brake_slew_up))
    else:
        brake = 0.0
        throttle = float(np.clip(throttle_target, prev_throttle - throttle_slew_down, prev_throttle + throttle_slew_up))

    return float(np.clip(throttle, 0.0, max_throttle)), float(np.clip(brake, 0.0, 1.0)), is_emergency


class _PID:
    def __init__(self, kp: float, ki: float, kd: float, n: int = 40):
        self.kp, self.ki, self.kd = kp, ki, kd
        self.win = deque([0.0] * n, maxlen=n)

    def step(self, err: float) -> float:
        self.win.append(err)
        return self.kp * err + self.ki * float(np.mean(self.win)) + self.kd * (self.win[-1] - self.win[-2])


def _command_to_onehot(cmd: int) -> np.ndarray:
    mapping = {
        0: [1.0, 0.0, 0.0, 0.0],
        1: [0.0, 0.0, 1.0, 0.0],
        2: [0.0, 1.0, 0.0, 0.0],
        3: [0.0, 1.0, 0.0, 0.0],
    }
    return np.array(mapping.get(int(cmd), [0.0, 1.0, 0.0, 0.0]), dtype=np.float32)


def _prepare_route(plan) -> np.ndarray:
    pts = np.asarray([(p[0].location.x, -p[0].location.y) for p in plan], dtype=np.float64)
    if len(pts) < 2:
        return pts
    keep = np.concatenate([[True], np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1])) > 1e-6])
    return np.ascontiguousarray(pts[keep])


def _route_target_20m(route: np.ndarray, cursor: int, ex: float, ey: float, heading: float, dist: float = 20.0):
    n = len(route)
    if n == 0:
        return 0.0, 0.0, 0
    i0 = max(0, min(cursor, n - 1))
    seg = route[i0 : min(i0 + 400, n)]
    k = i0 + int(np.argmin(np.hypot(seg[:, 0] - ex, seg[:, 1] - ey)))
    fwdseg = route[k : min(k + 600, n)]
    d = np.hypot(fwdseg[:, 0] - ex, fwdseg[:, 1] - ey)
    over = np.flatnonzero(d >= dist)
    if len(over) == 0:
        px, py = float(route[-1, 0]), float(route[-1, 1])
    else:
        j = int(over[0])
        if j == 0:
            px, py = float(fwdseg[0, 0]), float(fwdseg[0, 1])
        else:
            a, b = fwdseg[j - 1], fwdseg[j]
            da, db = float(d[j - 1]), float(d[j])
            u = 0.0 if db - da < 1e-9 else min(max((dist - da) / (db - da), 0.0), 1.0)
            px, py = float(a[0] + u * (b[0] - a[0])), float(a[1] + u * (b[1] - a[1]))
    c, s = math.cos(heading), math.sin(heading)
    dx, dy = px - ex, py - ey
    return c * dx + s * dy, -s * dx + c * dy, k


@lru_cache(maxsize=1)
def load_policy(manifest_path: str) -> Tuple[torch.nn.Module, Dict]:
    """Load frozen DinoDrift-HR model (Stage-1 standalone or Stage-2 with HR-v2 core) once per worker."""
    spec = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if spec.get("discorl_ckpt"):
        from discorl.sensor_driver import load_actor
        return load_actor(str(Path(manifest_path).resolve())), spec
    device = torch.device(spec.get("device", "cuda:0") if torch.cuda.is_available() else "cpu")
    distilled_ckpt = spec.get("distilled_scorer_ckpt")
    scorer = None
    if distilled_ckpt:
        from dino_drift_hr.distilled_scorer import load_distilled_scorer

        scorer, _ = load_distilled_scorer(
            distilled_ckpt, device=device, use_ema=bool(spec.get("use_ema", True))
        )
    use_hr_teacher = False if distilled_ckpt else bool(spec.get("use_hr_teacher", True))
    condition_on_belief = False if distilled_ckpt else bool(spec.get("condition_on_belief", use_hr_teacher))
    default_anchor = Path(__file__).resolve().parent / "assets" / "anchor_traj_20_b2d.pt"
    anchor_path = spec.get("anchor_path") or (str(default_anchor) if default_anchor.is_file() else None)
    mcfg = DinoDriftHRConfig(
        image_size=tuple(spec.get("image_size", (MODEL_W, MODEL_H))),
        lora_rank=int(spec.get("lora_rank", 32)),
        xy_norm_bounds=tuple(spec.get("xy_norm_bounds", DinoDriftHRConfig.xy_norm_bounds)),
        condition_on_belief=condition_on_belief,
        hr_ckpt_path=spec.get("hr_ckpt_path") if use_hr_teacher else None,
        hr_config_path=spec.get("hr_config_path") if use_hr_teacher else None,
        visual_warmstart_path=spec.get("visual_warmstart_path"),
        anchor_path=anchor_path,
        cliv_horizon=int(spec.get("cliv_horizon", 30)),
        cliv_beta_epist=float(spec.get("cliv_beta_epist", 0.25)),
        cliv_use_dual_safety_gate=bool(spec.get("cliv_use_dual_safety_gate", True)),
        cliv_dual_gate_mode=str(spec.get("cliv_dual_gate_mode", "min")),
        use_aux_bev_head=False,  # Zero-overhead inference
    )
    model = DinoDriftHRModel(
        mcfg,
        load_visual_warmstart=bool(mcfg.visual_warmstart_path and not spec.get("weights")),
        use_hr_teacher=use_hr_teacher,
        use_phys_scorer=not getattr(scorer, "independent_scoring", False),
    )
    if spec.get("weights"):
        load_inference_weights(model, spec["weights"], use_ema=bool(spec.get("use_ema", True)))
    else:
        model.strip_training_heads()
    model = model.to(device).eval().requires_grad_(False)
    model.distilled_scorer = scorer
    return model, spec


class DinoDriftHRSensorAgent(AutonomousAgent):
    """4-Cam Bench2Drive AutonomousAgent (Track.SENSORS) with 2Hz MR-CMBD+CLIV & 20Hz PID."""

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        self._dense_plan_world = list(global_plan_world_coord)
        self._route_pts = None
        self._route_cursor = 0
        self._ra_cursor = 0
        self.tick = 0
        self.impasse_sec = 0.0
        self._impasse_timestamp = None
        self._impasse_position = None
        self.cliv_gate_trace = []
        self.replan_count = 0
        self.cliv_active_replans = 0
        self.cliv_active_ticks = 0
        self.cliv_max_alpha = 0.0
        self.cliv_max_impasse_sec = 0.0
        self._last_cliv_active = False
        if getattr(self, "disco", None) is not None:
            self.disco.reset()
        if hasattr(self, "_scorer_bev_hist") and self._scorer_bev_hist is not None:
            self._scorer_bev_hist.clear()
        self.scorer_top1_rewrites = 0
        super().set_global_plan(global_plan_gps, global_plan_world_coord)

    def setup(self, path_to_conf_file: str):
        self.track = Track.SENSORS
        if "+" in path_to_conf_file:
            manifest, save_name = path_to_conf_file.rsplit("+", 1)
            self.metrics_path: Optional[Path] = Path(manifest).parent / "metrics" / save_name / "metric_info.json"
        else:
            manifest = path_to_conf_file
            self.metrics_path = None
        self.model, self.spec = load_policy(manifest)
        self.distilled_scorer = getattr(self.model, "distilled_scorer", None)
        self.distilled_scorer_neutral_ep = bool(self.spec.get("distilled_scorer_neutral_ep", False))
        self._scorer_bev_hist = (
            deque(maxlen=self.distilled_scorer.num_frames)
            if self.distilled_scorer is not None
            else None
        )
        self.scorer_top1_rewrites = 0
        self.disco = None
        if self.spec.get("discorl_ckpt"):
            from discorl.sensor_driver import SensorDriver
            self.disco = SensorDriver(self.model)
        self.device = next(self.model.parameters()).device
        self.use_amp = bool(self.spec.get("amp", True)) and self.device.type == "cuda"
        native_bf16 = self.use_amp and torch.cuda.get_device_capability(self.device)[0] >= 8
        precision = str(self.spec.get("amp_dtype", "auto"))
        if precision not in ("auto", "float16", "bfloat16"):
            raise ValueError(f"Unsupported amp_dtype: {precision}")
        self.amp_dtype = (torch.bfloat16 if native_bf16 else torch.float16) if precision == "auto" else getattr(torch, precision)
        env_ra = os.environ.get("DINODRIFT_ROUTE_ALIGN")
        if env_ra is not None and env_ra.strip() != "":
            self.route_align = float(env_ra)
        else:
            self.route_align = float(self.spec.get("route_align", DEFAULT_ROUTE_ALIGN))
        self.route_align_max_scale = self.spec.get("route_align_max_scale", None)
        if self.route_align_max_scale is not None:
            self.route_align_max_scale = float(self.route_align_max_scale)
        self.smooth_control = bool(self.spec.get("smooth_control", True))
        self.cliv_scoring_mode = str(self.spec.get("cliv_scoring_mode", "advantage_dual_tr"))
        self.cliv_col_weight = float(self.spec.get("cliv_col_weight", 0.0))
        self.cliv_off_weight = float(self.spec.get("cliv_off_weight", 0.0))
        self.cliv_adv_weight = float(self.spec.get("cliv_adv_weight", 0.06))
        self.cliv_alpha_min = float(self.spec.get("cliv_alpha_min", 0.0))
        self.cliv_alpha_max = float(self.spec.get("cliv_alpha_max", 0.095))
        self.cliv_speed_thresh = float(self.spec.get("cliv_speed_thresh", 0.8))
        self.cliv_speed_tau = float(self.spec.get("cliv_speed_tau", 0.25))
        self.cliv_speed_cutoff = float(self.spec.get("cliv_speed_cutoff", 1.5))
        self.cliv_safety_env_ratio = float(self.spec.get("cliv_safety_env_ratio", 0.85))
        self.cliv_warmup_ticks = int(self.spec.get("cliv_warmup_ticks", 60))
        self.cliv_impasse_t_min = float(self.spec.get("cliv_impasse_t_min", 15.5))
        self.cliv_impasse_t_full = float(self.spec.get("cliv_impasse_t_full", 22.0))
        self.cliv_impasse_progress_scale_m = float(self.spec.get("cliv_impasse_progress_scale_m", 1.5))
        self.cliv_impasse_decay_rate = float(self.spec.get("cliv_impasse_decay_rate", 2.0))
        self.cliv_unc_gate_scale = float(self.spec.get("cliv_unc_gate_scale", 0.65))
        self.use_robust_route_scale = bool(self.spec.get("use_robust_route_scale", True))

        self.tick = 0
        self.impasse_sec = 0.0
        self._impasse_timestamp = None
        self._impasse_position = None
        self.cliv_gate_trace = []
        self.replan_count = 0
        self.cliv_active_replans = 0
        self.cliv_active_ticks = 0
        self.cliv_max_alpha = 0.0
        self.cliv_max_impasse_sec = 0.0
        self._last_cliv_active = False
        self.plan: Optional[np.ndarray] = None
        self.plan_t0 = 0.0
        self.node_idx = 0
        self._route_pts = None
        self._route_cursor = 0
        self._ra_cursor = 0
        self.belief_state: Optional[Dict[str, torch.Tensor]] = None
        self.action_buf_10hz: List[List[float]] = []
        self.last_ctrl = carla.VehicleControl(throttle=0.0, steer=0.0, brake=0.0)
        self.turn_pid = _PID(1.25, 0.75, 0.3)
        self.speed_pid = _PID(5.0, 0.5, 1.0)
        self.still_ticks = 0
        self.creep_left = 0
        self.creep_cool = 0
        self.metrics: Dict[int, dict] = {}
        self.step_latencies_ms: List[float] = []

    def sensors(self):
        return [
            {
                "type": "sensor.camera.rgb",
                "x": B2D_CAMS[name]["x"],
                "y": B2D_CAMS[name]["y"],
                "z": B2D_CAMS[name]["z"],
                "roll": 0.0,
                "pitch": 0.0,
                "yaw": B2D_CAMS[name]["yaw"],
                "width": B2D_W,
                "height": B2D_H,
                "fov": B2D_CAMS[name]["fov"],
                "id": name,
            }
            for name in B2D_CAMERA_ORDER
        ]

    def _pose(self) -> np.ndarray:
        tf = self.hero_actor.get_transform()
        return np.array([tf.location.x, -tf.location.y, -math.radians(tf.rotation.yaw)], dtype=np.float64)

    def _command(self, pose: np.ndarray) -> int:
        plan = self._global_plan_world_coord
        while self.node_idx < len(plan) - 1:
            loc = plan[self.node_idx][0].location
            dx, dy = loc.x - pose[0], -loc.y - pose[1]
            ahead = dx * math.cos(pose[2]) + dy * math.sin(pose[2])
            if ahead < -2.0 or math.hypot(dx, dy) < 3.0:
                self.node_idx += 1
            else:
                break
        dist = 0.0
        px, py = pose[0], pose[1]
        for j in range(self.node_idx, len(plan)):
            loc = plan[j][0].location
            dist += math.hypot(loc.x - px, -loc.y - py)
            px, py = loc.x, -loc.y
            if dist > 35.0:
                break
            v = plan[j][1].value
            if v in (1, 2, 3):
                return v - 1
        return 3

    def _build_ego_13d(self, pose: np.ndarray) -> torch.Tensor:
        if self._route_pts is None:
            plan = getattr(self, "_dense_plan_world", None) or self._global_plan_world_coord
            self._route_pts = _prepare_route(plan)
            self._route_cursor = 0
        tp_fwd, tp_lat, self._route_cursor = _route_target_20m(
            self._route_pts, self._route_cursor, float(pose[0]), float(pose[1]), float(pose[2])
        )
        v = self.hero_actor.get_velocity()
        a = self.hero_actor.get_acceleration()
        c, s = math.cos(float(pose[2])), math.sin(float(pose[2]))
        vx, vy = float(v.x), -float(v.y)
        ax, ay = float(a.x), -float(a.y)
        vel_local = np.array([c * vx + s * vy, -s * vx + c * vy], dtype=np.float32)
        acc_local = np.array([c * ax + s * ay, -s * ax + c * ay], dtype=np.float32)
        cmd = self._command(pose)
        ego = np.concatenate(
            [
                np.zeros(3, dtype=np.float32),
                vel_local,
                acc_local,
                _command_to_onehot(cmd),
                np.array([tp_fwd, tp_lat], dtype=np.float32),
            ]
        )
        return torch.from_numpy(ego).unsqueeze(0).to(self.device)

    def _images_tensor(self, input_data) -> torch.Tensor:
        arrs = [input_data[n][1][:, :, [2, 1, 0]].copy() for n in B2D_CAMERA_ORDER]
        raw = torch.from_numpy(np.stack(arrs)).to(self.device).permute(0, 3, 1, 2).unsqueeze(0)
        return preprocess_four_view_rgb(raw, image_size=(MODEL_W, MODEL_H), clamp_val=5.0)

    def _route_align_points(self, pose: np.ndarray, horizon: float = 30.0) -> list:
        plan = getattr(self, "_dense_plan_world", None) or self._global_plan_world_coord
        i0 = getattr(self, "_ra_cursor", 0)
        best, bestd = i0, float("inf")
        for j in range(i0, min(i0 + 400, len(plan))):
            loc = plan[j][0].location
            d = math.hypot(loc.x - pose[0], -loc.y - pose[1])
            if d < bestd:
                bestd, best = d, j
        self._ra_cursor = best
        pts, dist, px, py = [], 0.0, float(pose[0]), float(pose[1])
        c, s = math.cos(-float(pose[2])), math.sin(-float(pose[2]))
        for j in range(best, len(plan)):
            loc = plan[j][0].location
            wx, wy = float(loc.x), -float(loc.y)
            dist += math.hypot(wx - px, wy - py)
            px, py = wx, wy
            dx, dy = wx - float(pose[0]), wy - float(pose[1])
            pts.append((dx * c - dy * s, dx * s + dy * c))
            if dist > horizon:
                break
        return pts

    def _route_align_bonus(self, props: np.ndarray, pose: np.ndarray, horizon: float = 30.0) -> np.ndarray:
        pts = self._route_align_points(pose, horizon)
        if len(pts) < 2:
            return np.zeros(len(props), dtype=np.float32)
        R = np.asarray(pts, dtype=np.float32)
        w = np.asarray(props[:, :, :2], dtype=np.float32)
        d = np.linalg.norm(w[:, :, None, :] - R[None, None, :, :], axis=3).min(axis=2)
        tw = np.linspace(0.5, 1.5, d.shape[1], dtype=np.float32)
        b = np.exp(-(d * tw).sum(axis=1) / tw.sum() / 4.0).astype(np.float32)
        sd = float(b.std())
        if sd < 1e-3:
            return np.zeros(len(props), dtype=np.float32)
        return ((b - b.mean()) / sd).astype(np.float32)

    @torch.no_grad()
    def _replan(self, input_data, timestamp: float, pose: np.ndarray) -> None:
        import time

        t0 = time.perf_counter()
        img_t = self._images_tensor(input_data)
        ego_t = self._build_ego_13d(pose)
        if self.disco is not None:
            traj = self.disco.plan(img_t, ego_t, self._route_align_points(pose),
                                   [input_data[name][0] for name in B2D_CAMERA_ORDER],
                                   timestamp, self.action_buf_10hz)
            self.action_buf_10hz.clear()
            self.replan_count += 1
            self._last_cliv_active = self.disco.trace[-1]["cliv_max_delta"] > 1e-7
            self.cliv_active_replans += int(self._last_cliv_active)
            self._set_plan(traj, pose, timestamp)
            self.step_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            return

        if self.distilled_scorer is not None:
            from dino_drift_hr.distilled_scorer import relative_pose_2d

            scorer = self.distilled_scorer
            geo_proj = getattr(scorer, "geo_projector", None)
            with torch.amp.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                if geo_proj is not None:
                    if scorer.patch_pool_size is not None:
                        scene, patches, geo_bev_vis = self.model.vision(
                            img_t, patch_pool_size=scorer.patch_pool_size, geo_bev_projector=geo_proj
                        )
                    else:
                        scene, geo_bev_vis = self.model.vision(img_t, geo_bev_projector=geo_proj)
                        patches = None
                    bev_cur = scorer.encode_frame(geo_bev_vis, ego_t, patches=patches)
                else:
                    scene, patches = self.model.vision(img_t, patch_pool_size=scorer.patch_pool_size)
                    bev_cur = scorer.encode_frame(patches, ego_t, scene=scene)
                poses_t, modes_t, _, _ = self.model.planner(
                    scene, ego_t, belief_feat=None, compute_overlap=False
                )
                if not self._scorer_bev_hist:
                    for _ in range(scorer.num_frames):
                        self._scorer_bev_hist.append((bev_cur, pose.copy()))
                else:
                    self._scorer_bev_hist.append((bev_cur, pose.copy()))
                rel_np = np.stack(
                    [relative_pose_2d(p_k, pose) for _, p_k in self._scorer_bev_hist], axis=0
                )
                bev_stack = torch.stack([b_k for b_k, _ in self._scorer_bev_hist], dim=1)
                rel_t = torch.from_numpy(rel_np).unsqueeze(0).to(self.device)
                if getattr(scorer, "independent_scoring", False):
                    base_logits = None
                    sc_out = scorer.score_from_bev_history(bev_stack, rel_t, poses_t, ego=ego_t)
                    phys_probs_t = sc_out["phys_probs"]
                else:
                    base_logits = self.model.phys_scorer(modes_t, poses_t, scene)
                    sc_out = scorer.score_from_bev_history(bev_stack, rel_t, poses_t, base_logits)
                    phys_probs_t = torch.sigmoid(sc_out["phys_logits"].float())
            if getattr(self, "distilled_scorer_neutral_ep", False):
                phys_probs_t = phys_probs_t.clone()
                phys_probs_t[..., 3] = 1.0
            phys_scores_t = composite_physical_score(phys_probs_t)
            self.replan_count += 1
            if base_logits is not None:
                s1_scores_t = composite_physical_score(torch.sigmoid(base_logits.float()))
                if int(phys_scores_t[0].argmax().item()) != int(s1_scores_t[0].argmax().item()):
                    self.scorer_top1_rewrites += 1
            props = poses_t[0].float().cpu().numpy()
            phys_probs_np = phys_scores_t[0].float().cpu().numpy()
            score = np.log(np.clip(phys_probs_np, 1e-4, 1.0))
            is_log_score = True
            decoupled_route_scale = None
        else:
            real_actions = None
            if self.belief_state is not None and len(self.action_buf_10hz) > 0:
                buf = self.action_buf_10hz[-5:]
                while len(buf) < 5:
                    buf = [buf[0]] + buf
                real_actions = torch.tensor(buf, device=self.device, dtype=torch.float32).unsqueeze(0)  # [1, 5, 2]
            self.action_buf_10hz.clear()

            with torch.amp.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                out = self.model.infer_step(
                    img_t,
                    ego_t,
                    real_actions_10hz=real_actions,
                    belief_state=self.belief_state,
                    is_first=torch.tensor([1.0 if self.belief_state is None else 0.0], device=self.device),
                )
            self.belief_state = out.get("belief_state")
            props = out["candidates"][0].float().cpu().numpy()  # [M, 8, 3]
            phys_probs_np = None
            decoupled_route_scale: Optional[float] = None
            if "utility" in out:
                if self.cliv_scoring_mode == "advantage_dual_tr" and "phys_scores" in out:
                    phys_probs_np = out["phys_scores"][0].float().cpu().numpy()
                    q_h = out["q_h"][0].float().cpu().numpy()
                    u_ep = out["u_epist"][0].float().cpu().numpy()
                    p_col_np = out["p_col"][0].float().cpu().numpy() if "p_col" in out else None
                    p_off_np = out["p_off"][0].float().cpu().numpy() if "p_off" in out else None
                    beta_ep = float(getattr(self.model.cliv_scorer, "beta_epist", 0.25))
                    vel_vec = self.hero_actor.get_velocity()
                    ego_speed = float(math.hypot(vel_vec.x, vel_vec.y))
                    score, alpha_used, decoupled_route_scale = compute_cliv_advantage_dual_tr_score(
                        phys_probs_np,
                        q_h,
                        u_ep,
                        ego_speed,
                        p_col=p_col_np,
                        p_off=p_off_np,
                        beta_epist=beta_ep,
                        col_weight=self.cliv_col_weight,
                        off_weight=self.cliv_off_weight,
                        alpha_max=self.cliv_alpha_max,
                        v_thresh=self.cliv_speed_thresh,
                        tau_v=self.cliv_speed_tau,
                        v_cutoff=self.cliv_speed_cutoff,
                        trust_ratio=self.cliv_safety_env_ratio,
                        step_idx=self.tick,
                        warmup_ticks=self.cliv_warmup_ticks,
                        impasse_sec=self.impasse_sec,
                        impasse_t_min=self.cliv_impasse_t_min,
                        impasse_t_full=self.cliv_impasse_t_full,
                    )
                    self.replan_count += 1
                    self._last_cliv_active = bool(alpha_used > 1e-6)
                    if self._last_cliv_active:
                        self.cliv_active_replans += 1
                    if alpha_used > self.cliv_max_alpha:
                        self.cliv_max_alpha = float(alpha_used)
                    is_log_score = True
                elif self.cliv_scoring_mode == "advantage_dual_v2" and "phys_scores" in out:
                    phys_probs_np = out["phys_scores"][0].float().cpu().numpy()
                    q_h = out["q_h"][0].float().cpu().numpy()
                    u_ep = out["u_epist"][0].float().cpu().numpy()
                    p_col_np = out["p_col"][0].float().cpu().numpy() if "p_col" in out else None
                    p_off_np = out["p_off"][0].float().cpu().numpy() if "p_off" in out else None
                    beta_ep = float(getattr(self.model.cliv_scorer, "beta_epist", 0.25))
                    vel_vec = self.hero_actor.get_velocity()
                    ego_speed = float(math.hypot(vel_vec.x, vel_vec.y))
                    score, _ = compute_cliv_advantage_dual_v2_score(
                        phys_probs_np,
                        q_h,
                        u_ep,
                        ego_speed,
                        p_col=p_col_np,
                        p_off=p_off_np,
                        beta_epist=beta_ep,
                        col_weight=self.cliv_col_weight,
                        off_weight=self.cliv_off_weight,
                        alpha_min=self.cliv_alpha_min,
                        alpha_max=self.cliv_alpha_max,
                        speed_thresh=self.cliv_speed_thresh,
                        speed_tau=self.cliv_speed_tau,
                        safety_env_ratio=self.cliv_safety_env_ratio,
                        unc_gate_scale=self.cliv_unc_gate_scale,
                    )
                    is_log_score = True
                elif self.cliv_scoring_mode == "advantage_dual" and "phys_scores" in out:
                    # Policy-invariant advantage-normalized dual CLIV log-utility:
                    # anchors short-range safety on Stage-1 PhysSafetyScorerHead, adds BEV ch1 route
                    # compliance penalty p_off, and injects HR-v2 30-step counterfactual Bellman advantage.
                    phys_probs_np = out["phys_scores"][0].float().cpu().numpy()
                    q_h = out["q_h"][0].float().cpu().numpy()
                    u_ep = out["u_epist"][0].float().cpu().numpy()
                    beta_ep = float(getattr(self.model.cliv_scorer, "beta_epist", 0.25))
                    net_q = q_h - beta_ep * u_ep
                    adv_q = (net_q - float(net_q.mean())) / max(float(net_q.std()), 1.0)
                    score = np.log(np.clip(phys_probs_np, 1e-4, 1.0)) + self.cliv_adv_weight * np.tanh(adv_q / 2.0)
                    if "p_off" in out and self.cliv_off_weight > 0.0:
                        p_off = out["p_off"][0].float().cpu().numpy()
                        score = score + self.cliv_off_weight * np.log(np.clip(1.0 - p_off, 1e-4, 1.0))
                    is_log_score = True
                else:
                    score = out["utility"][0].float().cpu().numpy()  # [M]
                    is_log_score = False
            else:
                # Stage-1 PhysSafetyScorerHead: use exact log-utility log(NC*DAC*(5*TTC+5*EP+2*C)/12)
                # so multiplicative safety gates preserve a strong log-barrier under route alignment.
                phys_probs_np = out["phys_scores"][0].float().cpu().numpy()
                score = np.log(np.clip(phys_probs_np, 1e-4, 1.0))
                is_log_score = True
        if not (np.isfinite(props).all() and np.isfinite(score).all()):
            raise RuntimeError(f"Non-finite DinoDrift-HR output at tick {self.tick}")
        if self.route_align > 0.0:
            if decoupled_route_scale is not None:
                ssd = decoupled_route_scale
            elif self.use_robust_route_scale:
                ssd = compute_robust_score_scale(
                    score,
                    phys_probs=phys_probs_np,
                    is_log_score=is_log_score,
                    max_scale=self.route_align_max_scale,
                )
            else:
                ssd = float(score.std())
            if ssd > 1e-6:
                score = score + self.route_align * ssd * self._route_align_bonus(props, pose)
        traj = props[int(np.argmax(score))]  # [8, 3]
        self._set_plan(traj, pose, timestamp)
        self.step_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    def _set_plan(self, traj: np.ndarray, pose: np.ndarray, timestamp: float) -> None:
        c, s = math.cos(pose[2]), math.sin(pose[2])
        R = np.array([[c, -s], [s, c]])
        knots = np.zeros((9, 3), dtype=np.float64)
        knots[0] = pose
        for i in range(8):
            knots[i + 1, :2] = pose[:2] + R @ traj[i, :2]
            knots[i + 1, 2] = pose[2] + traj[i, 2]
        self.plan, self.plan_t0 = knots, timestamp

    def _plan_at(self, tau: float) -> np.ndarray:
        tau = max(0.0, min(tau, 3.99))
        seg = min(int(tau / 0.5), 7)
        frac = (tau - seg * 0.5) / 0.5
        p0, p1 = self.plan[seg], self.plan[seg + 1]
        return p0[:2] + (p1[:2] - p0[:2]) * frac

    def _plan_at_dist(self, tau: float, dist: float, pose: np.ndarray) -> np.ndarray:
        t = tau
        while t < 3.99:
            p = self._plan_at(t)
            if math.hypot(p[0] - pose[0], p[1] - pose[1]) >= dist:
                return p
            t += 0.05
        return self._plan_at(3.99)

    def _track(self, timestamp: float, pose: np.ndarray) -> carla.VehicleControl:
        ctrl = carla.VehicleControl()
        if self.plan is None:
            ctrl.brake = 1.0
            return ctrl
        tau = timestamp - self.plan_t0
        v = self.hero_actor.get_velocity()
        speed = math.hypot(v.x, v.y)
        p_now, p_next = self._plan_at(tau), self._plan_at(tau + 0.5)
        c, s = math.cos(pose[2]), math.sin(pose[2])
        dp = p_next - p_now
        desired = max(0.0, c * dp[0] + s * dp[1]) * DESIRED_GAIN
        aim_d = AIM_FAR if speed > AIM_SWITCH else AIM_NEAR
        aim = self._plan_at_dist(tau, aim_d, pose)
        d = aim - pose[:2]
        fwd, lat = c * d[0] + s * d[1], -s * d[0] + c * d[1]
        angle = 0.0 if fwd < 0.5 else math.degrees(math.atan2(lat, fwd)) / 90.0
        steer = float(np.clip(-self.turn_pid.step(angle), -1.0, 1.0))
        delta = float(np.clip(desired - speed, 0.0, CLIP_DELTA))
        raw_throttle = float(np.clip(self.speed_pid.step(delta), 0.0, MAX_THROTTLE))
        if self.smooth_control:
            throttle, brake_val, _ = compute_smooth_longitudinal_control(
                desired=desired,
                speed=speed,
                raw_throttle=raw_throttle,
                prev_throttle=float(self.last_ctrl.throttle),
                prev_brake=float(self.last_ctrl.brake),
            )
            ctrl.steer = steer
            ctrl.throttle = throttle
            ctrl.brake = brake_val
        else:
            brake = desired < BRAKE_MIN or (speed / max(desired, 0.1)) > BRAKE_RATIO
            ctrl.steer = steer
            ctrl.throttle = 0.0 if brake else raw_throttle
            ctrl.brake = 1.0 if brake else 0.0

        self.still_ticks = self.still_ticks + 1 if speed < 0.5 else 0
        if self.creep_left > 0:
            ctrl.throttle, ctrl.brake = CREEP_THROTTLE, 0.0
            self.creep_left -= 1
            if self.creep_left == 0:
                self.creep_cool = 40
        elif self.creep_cool > 0:
            self.creep_cool -= 1
        elif self.still_ticks > CREEP_AFTER / DT:
            self.creep_left = 60
        return ctrl

    def run_step(self, input_data, timestamp: float) -> carla.VehicleControl:
        pose = self._pose()
        v = self.hero_actor.get_velocity()
        speed_now = float(math.hypot(v.x, v.y))
        elapsed = DT if self._impasse_timestamp is None else float(timestamp) - self._impasse_timestamp
        distance = 0.0 if self._impasse_position is None else float(np.linalg.norm(pose[:2] - self._impasse_position))
        if self.disco is not None:
            self.disco.distance += distance
        self._impasse_timestamp = float(timestamp)
        self._impasse_position = pose[:2].copy()
        self.impasse_sec = update_impasse_integral(
            self.impasse_sec,
            speed_now,
            self.tick,
            dt=elapsed,
            warmup_ticks=self.cliv_warmup_ticks,
            v_cutoff=self.cliv_speed_cutoff,
            max_sec=self.cliv_impasse_t_full,
            distance_m=distance,
            progress_scale_m=self.cliv_impasse_progress_scale_m,
        )
        if self.impasse_sec > self.cliv_max_impasse_sec:
            self.cliv_max_impasse_sec = float(self.impasse_sec)
        # Record executed 10Hz real actions [acc, steer] every 2 ticks (20Hz -> 10Hz).
        if self.tick > 0 and self.tick % ACTION_STRIDE == 0:
            self.action_buf_10hz.append([float(self.last_ctrl.throttle - self.last_ctrl.brake), float(self.last_ctrl.steer)])
        if self.tick % REPLAN_TICKS == 0 or self.plan is None:
            self._replan(input_data, timestamp, pose)
            self.cliv_gate_trace.append([float(timestamp), speed_now, self.impasse_sec, int(self._last_cliv_active)])
        if self._last_cliv_active:
            self.cliv_active_ticks += 1
        ctrl = self._track(timestamp, pose)
        self.last_ctrl = ctrl
        if self.tick % ACTION_STRIDE == 0 and hasattr(self, "get_metric_info"):
            try:
                self.metrics[self.tick // ACTION_STRIDE] = self.get_metric_info()
            except Exception:
                pass
        self.tick += 1
        return ctrl

    def destroy(self):
        gate_stats = {
            "amp_dtype": str(self.amp_dtype),
            "impasse_version": "spatial_discount_v2",
            "impasse_t_min": self.cliv_impasse_t_min,
            "impasse_t_full": self.cliv_impasse_t_full,
            "impasse_progress_scale_m": self.cliv_impasse_progress_scale_m,
            "total_ticks": int(self.tick),
            "replan_count": int(self.replan_count),
            "cliv_active_replans": int(self.cliv_active_replans),
            "cliv_active_ticks": int(self.cliv_active_ticks),
            "cliv_max_alpha": round(float(self.cliv_max_alpha), 5),
            "cliv_max_impasse_sec": round(float(self.cliv_max_impasse_sec), 3),
        }
        if self.disco is not None:
            gate_stats.update(impasse_version="discorl_full_speed", modes=self.model.modes,
                              discorl_sha256=self.spec.get("discorl_sha256"))
        if self.distilled_scorer is not None:
            gate_stats.update(
                distilled_scorer_ckpt=self.spec.get("distilled_scorer_ckpt"),
                distilled_scorer_sha256=self.spec.get("distilled_scorer_sha256"),
                independent_scoring=getattr(self.distilled_scorer, "independent_scoring", False),
                distilled_scorer_version=getattr(self.distilled_scorer.config, "version", None),
                learned_ep=getattr(self.distilled_scorer, "ep_head", None) is not None,
                neutral_ep=bool(getattr(self, "distilled_scorer_neutral_ep", False)),
            )
            if not gate_stats["independent_scoring"]:
                gate_stats["scorer_top1_rewrites"] = int(self.scorer_top1_rewrites)
                gate_stats["scorer_top1_rewrite_rate"] = round(
                    float(self.scorer_top1_rewrites) / max(int(self.replan_count), 1), 5
                )
        if self.metrics_path is not None:
            self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
            if self.disco is not None:
                gate_stats["replan_ms"] = self.step_latencies_ms
                (self.metrics_path.parent / "discorl_trace.json").write_text(
                    json.dumps(self.disco.trace, allow_nan=False), encoding="utf-8")
            if self.metrics:
                self.metrics_path.write_text(json.dumps(self.metrics, allow_nan=False), encoding="utf-8")
            (self.metrics_path.parent / "cliv_gate_stats.json").write_text(
                json.dumps(gate_stats, indent=2), encoding="utf-8"
            )
            (self.metrics_path.parent / "cliv_gate_trace.json").write_text(
                json.dumps({"columns": ["sim_sec", "speed_mps", "impasse_sec", "cliv_active"], "replans": self.cliv_gate_trace}), encoding="utf-8"
            )
        print(f"[DinoDriftHR] cliv_gate_stats={json.dumps(gate_stats)}", flush=True)
        if self.disco is not None:
            self.disco.reset()
        if self._scorer_bev_hist is not None:
            self._scorer_bev_hist.clear()
        self.scorer_top1_rewrites = 0
        self.plan = None
        self.belief_state = None
        self.action_buf_10hz.clear()
        self.impasse_sec = 0.0
        self._impasse_timestamp = None
        self._impasse_position = None
        self.cliv_gate_trace = []
        self.replan_count = 0
        self.cliv_active_replans = 0
        self.cliv_active_ticks = 0
        self.cliv_max_alpha = 0.0
        self.cliv_max_impasse_sec = 0.0
        self._last_cliv_active = False
