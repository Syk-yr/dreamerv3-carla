"""V3.1: Multiplicative anti-stall reward, drivable-aware de-biased counterfactual scoring, and regularized MetaAdapter."""
import math

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .core import utils
from .credit import tracking_speed


def multiplicative_tick_reward(debug, outcome, terminal_reward, clear_stall_ticks, blocked_stall_ticks, v_max=8.0, *, balanced_stall=False):
    """CaRL/EPDMS-inspired multiplicative progress + explicit anti-stall reward.

    Keeps HR's ValeoAction completely untouched; computes a clean RL signal from
    its per-tick telemetry.
    """
    v_max = max(float(v_max), 1.0)
    v_long = float(debug.get("v_long", 0.0))
    v_des = float(debug.get("v_des", v_max))
    v_light = float(debug.get("v_light", v_max))
    v_stop = float(debug.get("v_stop", v_max))
    r_prog = max(0.0, float(debug.get("reward_progress", 0.0)))
    r_ovs = float(debug.get("reward_overspeed", 0.0))     # [-0.8, 0]
    r_hw = float(debug.get("reward_headway", 0.0))        # [-1.0, 0]
    r_out = float(debug.get("reward_outside_lane", 0.0))  # -2.0 or 0
    r_wrong = float(debug.get("reward_wrong_lane", 0.0))  # -1.5 or 0
    r_rev = float(debug.get("reward_reverse", 0.0))       # -0.5 or 0
    r_lat = float(debug.get("reward_lateral", 0.0))       # [-0.6, 0]
    r_jerk = float(debug.get("reward_jerk", 0.0))         # [-0.1, 0]
    r_lat_acc = float(debug.get("reward_lat_acc", 0.0))   # [-0.25, 0]
    r_red = float(debug.get("reward_red_light", 0.0))     # -20 or 0
    r_stop = float(debug.get("reward_stop_sign", 0.0))    # -12 or 0

    # Multiplicative factors in [0, 1] on positive route progress.
    if r_out < -0.1 or r_wrong < -0.1:
        f_lane = 0.0
    else:
        f_lane = max(0.30, 1.0 + 0.55 * (r_lat / 0.6))
    f_hw = max(0.0, 1.0 + r_hw)
    f_ovs = max(0.0, 1.0 + r_ovs / 0.8)
    f_comfort = max(0.75, 1.0 + 0.25 * (r_jerk + r_lat_acc) / 0.35)
    r_pos = (2.0 if balanced_stall else 1.6) * r_prog * f_lane * f_hw * f_ovs * f_comfort

    # Bounded active-violation penalties (no free reward for sitting still).
    r_viol = 0.65 * r_ovs + 0.85 * r_hw + 0.45 * r_out + 0.55 * r_wrong + 0.6 * r_rev
    if r_red < -0.1:
        r_viol -= 25.0
    if r_stop < -0.1:
        r_viol -= 15.0

    # Explicit immediate anti-stall penalty on passable roads.
    legal_clear = (v_light > 1.0) and (v_stop > 1.0)
    r_stall = 0.0
    stall_v = 0.45 if balanced_stall else 0.35
    stall_grace = 5 if balanced_stall else 10
    if v_des >= 1.0 and v_long < stall_v:
        clear_stall_ticks += 1
        blocked_stall_ticks = 0
        if clear_stall_ticks > stall_grace:
            if balanced_stall:
                r_stall = -0.70 * min(3.5, 1.0 + (clear_stall_ticks - stall_grace) / 20.0)
            else:
                r_stall = -0.45 * min(3.0, 1.0 + (clear_stall_ticks - stall_grace) / 25.0)
    elif legal_clear and v_long < 0.25:
        clear_stall_ticks = 0
        blocked_stall_ticks += 1
        if blocked_stall_ticks > 20:
            r_stall = -0.22 * min(2.5, 1.0 + (blocked_stall_ticks - 20) / 35.0)
    else:
        clear_stall_ticks = 0
        blocked_stall_ticks = 0

    # Balanced terminal reward: stalling/timeout is nearly as bad as collision.
    term = 0.0
    if outcome == "completed":
        term = 100.0
    elif outcome == "collision":
        term = 0.85 * float(terminal_reward) if terminal_reward < 0 else -80.0
    elif outcome == "off_route":
        term = -60.0
    elif outcome == "red_light":
        term = -45.0
    elif outcome == "stop_sign":
        term = -30.0
    elif outcome in ("stuck", "blocked", "timeout"):
        term = -75.0

    total = float(r_pos + r_viol + r_stall + term)
    return total, clear_stall_ticks, blocked_stall_ticks, dict(
        v3_pos=r_pos, v3_viol=r_viol, v3_stall=r_stall, v3_term=term
    )


LANE_X = np.linspace(2., 26., 12)
LANE_Y = np.linspace(-6., 6., 9)


def extract_scene_truth(ego, v_legal=8.0, radius=42.0, max_actors=24, *, v5_lane_grid=False):
    """Compact privileged obstacle + adjacent-lane drivability snapshot in right-handed ego frame.

    Training-only helper. Never exposed to observations, cache, or eval.
    """
    import carla
    from envs.carla_gym.utils.obstacles import obstacle_boxes

    tf = ego.vehicle.get_transform()
    ego_box = ego.vehicle.bounding_box
    center = tf.transform(ego_box.location)
    yaw = math.radians(tf.rotation.yaw)
    c, s = math.cos(yaw), math.sin(yaw)

    rows = []
    for kind, box, vel in obstacle_boxes(ego):
        if kind == "ego":
            continue
        dz = abs(box.location.z - center.z)
        if dz > ego_box.extent.z + box.extent.z + 1.4:
            continue
        dx = box.location.x - center.x
        dy = box.location.y - center.y
        # CARLA (x fwd, y right) -> planner right-handed (x fwd, y left)
        px = dx * c + dy * s
        py = dx * s - dy * c
        if px < -6.0 or px > radius or abs(py) > 22.0:
            continue
        vx = vel.x * c + vel.y * s
        vy = vel.x * s - vel.y * c
        phi = math.radians(box.rotation.yaw)
        rel = yaw - phi  # right-handed CCW relative yaw
        is_ped = 1.0 if kind == "walker" else 0.0
        rows.append((px, py, vx, vy, math.cos(rel), math.sin(rel),
                     float(box.extent.x), float(box.extent.y), is_ped))
    if len(rows) > max_actors:
        rows.sort(key=lambda r: r[0] * r[0] + r[1] * r[1])
        rows = rows[:max_actors]
    actors = np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 9), dtype=np.float32)

    # Query CARLA map drivability for left (+y_planner) and right (-y_planner) adjacent lanes.
    side_drivable = [1.0, 1.0]
    try:
        # TaskVehicle already owns this map. Fetching a fresh OpenDRIVE map
        # over RPC at every decision can dominate the cost of the point queries.
        cmap = getattr(ego, "_map", None) or ego.vehicle.get_world().get_map()
        for idx, y_plan in enumerate((3.0, -3.0)):
            hits = 0
            for x_plan in (7.5, 13.5):
                # Inverse of planner (px, py) -> CARLA world (wx, wy)
                wx = tf.location.x + x_plan * c + y_plan * s
                wy = tf.location.y + x_plan * s - y_plan * c
                loc = carla.Location(x=wx, y=wy, z=tf.location.z + 0.3)
                wp = cmap.get_waypoint(loc, project_to_road=False, lane_type=carla.LaneType.Driving)
                if wp is not None:
                    hits += 1
            side_drivable[idx] = hits / 2.0
    except Exception:
        if v5_lane_grid:
            raise

    extra = {}
    if v5_lane_grid:
        grid = np.empty((len(LANE_X), len(LANE_Y)), dtype=np.float32)
        for i, x in enumerate(LANE_X):
            for j, y in enumerate(LANE_Y):
                loc = carla.Location(x=float(tf.location.x + x*c + y*s),
                                     y=float(tf.location.y + x*s - y*c), z=tf.location.z + .3)
                grid[i, j] = cmap.get_waypoint(loc, project_to_road=False,
                                               lane_type=carla.LaneType.Driving) is not None
        extra["lane_grid"] = grid

    return dict(
        **extra, actors=actors,
        ego_ext=np.asarray([float(ego_box.extent.x), float(ego_box.extent.y)], dtype=np.float32),
        side_drivable=np.asarray(side_drivable, dtype=np.float32),
        v_legal=float(max(0.0, v_legal)),
    )


def lane_compliance(xy, grid):
    """Worst bilinear road support at the observed knots. Unknown space is unlabelled."""
    field = torch.as_tensor(grid, dtype=xy.dtype, device=xy.device)
    if field.shape != (len(LANE_X), len(LANE_Y)):
        raise ValueError("Unexpected V5 lane grid")
    # grid_sample takes (column, row). Lateral is the column dimension.
    col = xy[..., 1] / 6.
    row = (xy[..., 0] - 14.) / 12.
    query = torch.stack((col, row), -1)
    sampled = F.grid_sample(field[None, None], query[None], align_corners=True,
                            mode="bilinear", padding_mode="border")[0, 0]
    known = (col.abs() <= 1.) & (row.abs() <= 1.)
    return torch.where(known, sampled, torch.ones_like(sampled)).amin(-1).clamp(0., 1.)


@torch.no_grad()
def score_candidates_cf(means, route, mask, scene_truth, interval, v_max=8.0, *,
                        native_modes=None, v5_yield_margin=False, v5_general=False):
    """De-biased EPDMS-like counterfactual utility U_cf[k] for all K candidates.

    Key properties:
      1. Open road: safe cruise >> safe detour >> unnecessary hold (penalized!).
      2. Blocked lane + drivable clear detour: detour >> hold >> crash!
      3. Blocked lane + NO clear drivable detour: hold >> crash!
      4. Red light / stop sign (v_legal < 0.8): hold/braking >> running red!
    """
    device, dtype = means.device, means.dtype
    k, h, _ = means.shape
    h_eval = max(1, min(h, round(2.5 / interval)))
    xy = means[:, :h_eval, :2]  # [K, H', 2]
    times = torch.arange(1, h_eval + 1, device=device, dtype=dtype) * interval
    v_legal = float(scene_truth.get("v_legal", v_max))
    v_max = max(float(v_max), 1.0)
    side_driv = scene_truth.get("side_drivable", (1.0, 1.0))
    left_driv, right_driv = float(side_driv[0]), float(side_driv[1])

    # 1. Dynamic & static collision clearance across propagated obstacle boxes.
    actors_np = scene_truth["actors"]
    ego_ext = scene_truth["ego_ext"]
    ex, ey = float(ego_ext[0]), float(ego_ext[1])
    if len(actors_np) > 0:
        act = torch.as_tensor(actors_np, device=device, dtype=dtype)
        obs_x = act[:, 0:1] + act[:, 2:3] * times[None, :]
        obs_y = act[:, 1:2] + act[:, 3:4] * times[None, :]
        co = act[:, 4:5]
        si = act[:, 5:6]
        bx = act[:, 6:7]
        by = act[:, 7:8]
        ped = act[:, 8:9]
        ego_r_x = ex * co.abs() + ey * si.abs() + 0.40 + 0.55 * ped
        ego_r_y = ex * si.abs() + ey * co.abs() + 0.25 + 0.45 * ped
        if v5_yield_margin:
            crossing = ((ped > .5) | (act[:, 3:4].abs() > 1.2)).to(dtype)
            ego_r_x = ego_r_x + .65 * crossing
            ego_r_y = ego_r_y + .30 * crossing
        hx = bx + ego_r_x
        hy = by + ego_r_y

        dx = xy[:, None, :, 0] - obs_x[None, :, :]
        dy = xy[:, None, :, 1] - obs_y[None, :, :]
        lx = dx * co[None, :, :] + dy * si[None, :, :]
        ly = -dx * si[None, :, :] + dy * co[None, :, :]
        pen_x = lx.abs() - hx[None, :, :]
        pen_y = ly.abs() - hy[None, :, :]
        outside = torch.hypot(pen_x.clamp_min(0.0), pen_y.clamp_min(0.0))
        inside = torch.maximum(pen_x, pen_y).clamp_max(0.0)
        clearance = outside + inside
        raw_risk = torch.exp(-(clearance.clamp_min(0.0) / 0.65).square())
        raw_risk = torch.where(clearance <= 0.0, torch.ones_like(raw_risk), raw_risk)
        t_weight = torch.exp(-0.28 * (times - 1.2).relu())[None, None, :]
        if v5_yield_margin:
            t_weight = t_weight + .5 * crossing[None] * (1. - t_weight)
        risk = (raw_risk * t_weight).amax(dim=(1, 2))
        s_clear = (1.0 - risk).clamp(0.0, 1.0)
    else:
        s_clear = torch.ones(k, device=device, dtype=dtype)

    # 2. Route distance, progress, and lane-blocked detection.
    speed = tracking_speed(means, interval)  # [K]
    valid = mask.bool()
    if valid.sum() >= 2:
        pts = route[valid].to(device=device, dtype=dtype)
        dist = (xy[:, :, None, :] - pts[None, None, :, :]).norm(dim=-1)
        min_lat, nearest = dist.min(dim=-1)
        max_lat = min_lat.amax(dim=-1)

        seg = torch.diff(pts, dim=0).norm(dim=-1)
        arc = torch.cat([pts.new_zeros(1), seg.cumsum(0)])
        end_arc = arc[nearest[:, -1]] - arc[nearest[:, 0]]
        first_tan = F.normalize(pts[1] - pts[0], dim=-1)
        start_proj = (xy[:, 0] * first_tan).sum(-1).clamp_min(0.0)
        prog_m = (end_arc + start_proj).clamp_min(0.0)
    else:
        max_lat = xy[..., 1].abs().amax(dim=-1)
        prog_m = xy[:, -1, 0].clamp_min(0.0)

    # Detect whether centerline moving paths are obstructed.
    center_mask = (max_lat < 1.35) & (speed >= 1.2)
    center_clear = float(s_clear[center_mask].amax().item()) if center_mask.any() else 1.0
    lane_blocked = center_clear < 0.60

    # Side drivability for lateral-offset candidates.
    end_y = xy[:, -1, 1]
    side_ok = torch.ones(k, device=device, dtype=dtype)
    side_ok = torch.where(end_y > 1.35, torch.full_like(side_ok, left_driv), side_ok)
    side_ok = torch.where(end_y < -1.35, torch.full_like(side_ok, right_driv), side_ok)

    if lane_blocked:
        # When straight lane is blocked, allow smooth detour up to 3.8m ONLY on drivable side lanes.
        inner_pen = ((max_lat - 1.2).clamp(0.0, 2.6) / 2.6) * 0.08
        outer_pen = ((max_lat - 3.9).clamp(0.0, 2.0) / 2.0) * 0.85
        s_lane = (1.0 - inner_pen - outer_pen).clamp(0.0, 1.0) * (0.20 + 0.80 * side_ok)
    else:
        inner_pen = ((max_lat - 1.1).clamp(0.0, 2.5) / 2.5) * 0.30
        outer_pen = ((max_lat - 3.6).clamp(0.0, 2.5) / 2.5) * 0.70
        s_lane = (1.0 - inner_pen - outer_pen).clamp(0.0, 1.0) * (0.40 + 0.60 * side_ok)

    back = (-xy[..., 0].amin(dim=-1)).clamp(0.0, 2.0) / 2.0
    s_lane = s_lane * (1.0 - 0.8 * back)

    road = None
    if "lane_grid" in scene_truth:
        road = lane_compliance(xy, scene_truth["lane_grid"])
        s_lane = s_lane * road
    horizon_s = h_eval * interval

    # 3. Combine into unified de-biased EPDMS-like utility.
    if v_legal < 0.8:
        overspeed = (speed - v_legal).clamp_min(0.0)
        s_legal = torch.exp(-overspeed / 1.4)
        excess_pen = ((speed - v_legal - 0.5) / 3.0).clamp(0.0, 1.0)
        utility = s_clear * s_lane * s_legal - 1.6 * (1.0 - s_clear) - 1.3 * excess_pen - 0.6 * (1.0 - s_lane)
    else:
        ref_dist = max(2.0, min(v_legal, v_max) * horizon_s)
        s_prog = (prog_m / ref_dist).clamp(0.0, 1.0)
        overspeed_pen = ((speed - min(v_legal, v_max) - 0.6) / 3.5).clamp(0.0, 1.0)
        utility = (
            s_clear * s_lane * (0.15 + 1.25 * s_prog)
            - 1.8 * (1.0 - s_clear)
            - 0.85 * (1.0 - s_lane)
            - 0.6 * overspeed_pen
        )
        # De-bias hold: penalize stopping whenever a clear, drivable moving path exists!
        moving_mask = speed >= 1.0
        if moving_mask.any():
            best_moving = float((s_clear * s_lane)[moving_mask].amax().item())
            if best_moving > 0.50:
                hold_pen = 0.60 * best_moving
                utility = torch.where(speed < 0.45, utility - hold_pen, utility)
        # V4 detour protection: when straight lane is clear, do NOT push lateral offset slots
        # negative (entry_log_prior already suppresses them); preserve detour capacity for obstacles.
        if native_modes is not None and not lane_blocked and k > native_modes + 1:
            native_mean = utility[:native_modes].mean()
            utility = utility.clone()
            detours = slice(native_modes + 1, None)
            if v5_general or (road is None and not v5_yield_margin):
                # On open roads entry_log_prior already suppresses lateral slots;
                # neutralizing unexecuted detour slots prevents global negative bias
                # while keeping full lane_grid/clearance enforcement whenever lane_blocked.
                utility[detours] = native_mean
            else:
                # V4 neutralization must never overwrite evidence of an unsafe detour.
                clear = s_clear[detours] > .9
                if road is not None:
                    clear = clear & (road[detours] > .9)
                utility[detours] = torch.where(clear, native_mean, utility[detours])
    return utility


class MetaAdapter(nn.Module):
    """Lightweight, planner-agnostic neural update-rule adapter on top of Disco103."""

    STEP_DIM = 6
    CAND_DIM = 5

    def __init__(self, hidden=48, *, v5_general=False, balanced_anchor=False):
        super().__init__()
        self.v5_general = bool(v5_general)
        self.balanced_anchor = bool(balanced_anchor)
        self.cand_mlp = nn.Sequential(
            nn.LayerNorm(self.STEP_DIM + self.CAND_DIM),
            nn.Linear(self.STEP_DIM + self.CAND_DIM, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.delta_head = nn.Linear(hidden, 1)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

        self.step_mlp = nn.Sequential(
            nn.LayerNorm(self.STEP_DIM),
            nn.Linear(self.STEP_DIM, hidden),
            nn.SiLU(),
        )
        self.gate_head = nn.Linear(hidden, 4)
        nn.init.zeros_(self.gate_head.weight)
        nn.init.zeros_(self.gate_head.bias)

    @staticmethod
    def _sign_log(x):
        return torch.sign(x) * torch.log1p(x.abs())

    def forward(self, *, delta_disco, cf_adv, log_pi, q_adv, actions, rewards, adv,
                cf_spread, cf_mean, progress_frac):
        t, b, k = log_pi.shape
        probs = log_pi.detach().exp()
        entropy = -(probs * log_pi.detach()).sum(-1) / max(math.log(k), 1.0)

        d_center = (probs * delta_disco).sum(-1, keepdim=True)
        d_rel = delta_disco - d_center
        d_std = (0.01 + (probs * d_rel.square()).sum(-1, keepdim=True)).sqrt()
        d_norm = (d_rel / d_std).clamp(-4.0, 4.0)

        q_rel = q_adv.detach() - (probs * q_adv.detach()).sum(-1, keepdim=True)
        q_std = (0.01 + (probs * q_rel.square()).sum(-1, keepdim=True)).sqrt()
        q_norm = (q_rel / q_std).clamp(-4.0, 4.0)

        is_exec = F.one_hot(actions, k).to(log_pi.dtype)
        prog = torch.full_like(rewards, float(progress_frac))

        step_feat = torch.stack([
            prog,
            self._sign_log(rewards.detach()),
            self._sign_log(adv.detach()),
            entropy,
            cf_spread.detach().clamp(0.0, 4.0) / 2.0,
            cf_mean.detach().clamp(-2.0, 2.0) / 2.0,
        ], dim=-1)

        cand_feat = torch.stack([
            d_norm,
            cf_adv.detach().clamp(-4.0, 4.0),
            (log_pi.detach().clamp(-8.0, 0.0) + 4.0) / 4.0,
            q_norm,
            is_exec,
        ], dim=-1)

        step_exp = step_feat.unsqueeze(-2).expand(t, b, k, self.STEP_DIM)
        h_cand = self.cand_mlp(torch.cat([step_exp, cand_feat], dim=-1))
        learned_shift = 1.2 * torch.tanh(self.delta_head(h_cand).squeeze(-1))

        gates = self.gate_head(self.step_mlp(step_feat))
        w_rl = 0.25 + 1.5 * torch.sigmoid(gates[..., 0])         # init 1.0
        if self.v5_general:
            if self.balanced_anchor:
                cf_scale = 0.9 * torch.sigmoid(gates[..., 1])         # init 0.45
                disco_scale = 1.1 * torch.sigmoid(gates[..., 2])      # init 0.55 (still > cf_scale!)
                w_anchor = 0.04 + 0.20 * torch.sigmoid(gates[..., 3]) # init 0.14 (prevents flip drift)
            else:
                cf_scale = 0.8 * torch.sigmoid(gates[..., 1])         # init 0.40
                disco_scale = 1.1 * torch.sigmoid(gates[..., 2])      # init 0.55
                w_anchor = 0.02 + 0.16 * torch.sigmoid(gates[..., 3]) # init 0.10
        else:
            cf_scale = 1.2 * torch.sigmoid(gates[..., 1])        # init 0.60
            disco_scale = 0.4 * torch.sigmoid(gates[..., 2])     # init 0.20
            w_anchor = 0.01 + 0.14 * torch.sigmoid(gates[..., 3])# init 0.08

        energy = (cf_adv.detach().abs().amax(dim=-1, keepdim=True)
                  + d_norm.abs().amax(dim=-1, keepdim=True)
                  + adv.detach().abs().unsqueeze(-1)).clamp(0.0, 1.0)
        delta_logits = (
            cf_scale.unsqueeze(-1) * cf_adv.detach().clamp(-4.0, 4.0)
            + disco_scale.unsqueeze(-1) * d_norm
            + energy * learned_shift
        )
        delta_logits = delta_logits - (probs * delta_logits).sum(-1, keepdim=True)
        delta_logits = 2.5 * torch.tanh(delta_logits / 2.5)

        return dict(
            delta_logits=delta_logits,
            w_rl=w_rl,
            w_anchor=w_anchor,
            cf_scale=cf_scale,
            disco_scale=disco_scale,
        )


def cf_relative_advantage(cf_scores, logits):
    """Policy-centered, scale-normalized all-candidate counterfactual advantage."""
    probs = logits.detach().softmax(-1)
    mean = (probs * cf_scores).sum(-1, keepdim=True)
    var = (probs * (cf_scores - mean).square()).sum(-1, keepdim=True)
    std = (var + 0.04).sqrt()
    adv = (cf_scores - mean) / std
    spread = cf_scores.amax(dim=-1) - cf_scores.amin(dim=-1)
    return adv, spread, mean.squeeze(-1)


def anchor_kl(plans_prior, logits, temperature, *, native_modes=None):
    """KL(pi_prior || pi_current) regularization (RAD / DriveDPO style).

    When native_modes is set (V4), anchor ONLY the native candidate distribution so
    maneuver/detour slots are never dragged back toward their negative cold-start margin.
    """
    if native_modes is not None:
        plans_prior = plans_prior[..., :native_modes]
        logits = logits[..., :native_modes]
    p_log = (plans_prior.detach() / temperature).log_softmax(-1)
    q_log = logits.log_softmax(-1)
    return (p_log.exp() * (p_log - q_log)).sum(-1)
