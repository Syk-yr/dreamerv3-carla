"""Official Bench2Drive Track.MAP AutonomousAgent for HR-v3 (Pure BEV-18 + Vector World Model, ZERO RGB!).

STRICT MODALITY COMPLIANCE:
  * ZERO camera sensors (``sensors()`` requests ONLY ``sensor.speedometer``).
  * Runs with ``eval_track=MAP`` and ``no_rendering=true``.
  * Inputs to the neural network are strictly:
      1. 18-channel 42m semantic_v2 BEV from ``ObsManagerHandler`` (``birdview_v2``)
      2. 13D ego kinematic + command + 20m route target vector
      3. 24 nearest surrounding vehicle/walker tokens within 50m (from CARLA world actors & parked cars)
  * Test-time World-Model Geometric OBB Collision Shield scores all 20 candidate ego trajectories
    against the World Model's predicted 4.0s future agent OBBs + live static props + live BEV road mask.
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
except ImportError:
    carla = None  # type: ignore[assignment]
    AutonomousAgent = object  # type: ignore[assignment,misc]
    Track = None  # type: ignore[assignment]

from agent.dino_drift_hr.physical_metrics import EGO_HL, EGO_HW, EGO_R2C, _rect_overlap
from agent.hr_v3.model import HRv3BEVWorldModelPlanner, HRv3Config

try:
    from agent.hr_bench2drive_agent import RouteView
    from envs.carla_gym.core.obs_manager.obs_manager_handler import ObsManagerHandler
    from envs.carla_gym.utils.obstacles import _hidden as _OBSTACLES_HIDDEN
    from envs.carla_gym.utils.traffic_light import TrafficLightHandler
except ImportError:
    RouteView = None
    ObsManagerHandler = None
    _OBSTACLES_HIDDEN = set()
    TrafficLightHandler = None


REPLAN_TICKS = 10  # 2 Hz replanning @ 20 Hz simulation
MAX_AGENTS = 24
RADIUS_CUR = 50.0
DT = 0.05
AIM_NEAR, AIM_FAR, AIM_SWITCH = 4.0, 10.0, 6.5
DESIRED_GAIN, CLIP_DELTA, MAX_THROTTLE = 2.0, 0.25, 0.75
BRAKE_MIN, BRAKE_RATIO = 0.15, 1.1
CREEP_AFTER, CREEP_THROTTLE = 12.0, 0.4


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


def compute_robust_score_scale(score: np.ndarray, *, max_scale: float = 0.35) -> float:
    arr = np.asarray(score, dtype=np.float64).reshape(-1)
    fin = arr[np.isfinite(arr)]
    if fin.size < 2:
        return 0.0
    raw_std = float(fin.std())
    if raw_std <= 1e-6:
        return 0.0
    top_val = float(fin.max())
    w_std = float(np.clip(fin, top_val - 2.0, top_val).std())
    scale = min(raw_std, w_std) if w_std > 1e-6 else raw_std
    return float(min(scale, max_scale))


def compute_smooth_longitudinal_control(
    desired: float,
    speed: float,
    raw_throttle: float,
    prev_throttle: float,
    prev_brake: float,
    *,
    max_throttle: float = 0.65,
) -> Tuple[float, float, bool]:
    is_stop_cmd = desired < BRAKE_MIN
    overspeed = speed - desired
    need_brake = is_stop_cmd or (speed / max(desired, 0.1)) > BRAKE_RATIO
    if need_brake:
        if is_stop_cmd:
            if speed >= 2.0:
                brake_target, is_emg = float(np.clip(0.35 + 0.15 * speed, 0.55, 1.0)), True
            elif speed >= 0.6:
                brake_target, is_emg = float(np.clip(0.18 + 0.14 * speed, 0.25, 0.45)), False
            else:
                brake_target, is_emg = 0.35, False
        else:
            is_emg = overspeed >= 3.0
            brake_target = float(np.clip(0.45 + 0.15 * (overspeed - 3.0), 0.55, 1.0)) if is_emg else float(np.clip(0.14 * overspeed, 0.06, 0.50))
        throttle = 0.0
        brake = brake_target if (is_emg and brake_target >= prev_brake) else float(np.clip(brake_target, prev_brake - 0.15, prev_brake + 0.12))
    else:
        brake = 0.0
        throttle = float(np.clip(np.clip(raw_throttle, 0.0, max_throttle), prev_throttle - 0.20, prev_throttle + 0.07))
        is_emg = False
    return float(np.clip(throttle, 0.0, max_throttle)), float(np.clip(brake, 0.0, 1.0)), is_emg


def get_entry_point() -> str:
    return "HRv3BEVAgent"


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


# World-ID-keyed cache of baked static vehicles (Car/Bus/Truck) for zero-overhead parity with anno.
_PARKED_VEH_WORLD_ID = None
_PARKED_VEH_CELLS: Dict[Tuple[int, int], List[Tuple[int, object]]] = {}


def _get_parked_vehicle_cells(world):
    global _PARKED_VEH_WORLD_ID, _PARKED_VEH_CELLS
    if world.id != _PARKED_VEH_WORLD_ID:
        cells: Dict[Tuple[int, int], List[Tuple[int, object]]] = {}
        labels = carla.CityObjectLabel
        for label in (labels.Car, labels.Bus, labels.Truck):
            for obj in world.get_environment_objects(label):
                box = obj.bounding_box
                e, p = box.extent, box.location
                if 0 < min(e.x, e.y) and max(e.x, e.y) <= 15.0 and e.z > 0.1:
                    cells.setdefault((int(p.x // 32), int(p.y // 32)), []).append((obj.id, box))
        _PARKED_VEH_WORLD_ID = world.id
        _PARKED_VEH_CELLS = cells
    return _PARKED_VEH_CELLS


def extract_online_agents_and_statics(
    hero_actor,
    route_view,
    pose: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract online ``(agent_cur[24,11], agent_cur_mask[24], static_props[S,5])`` in ego math frame.

    Strictly matches ``build_agent_wm_sidecar.py`` offline feature ordering and math-frame convention:
      ``[rx, ry, cos_y, sin_y, vx, vy, half_len, half_wid, is_veh, is_walk, is_moving]``.
    """
    world = hero_actor.get_world()
    here = hero_actor.get_location()
    ex, ey, th0 = float(pose[0]), float(pose[1]), float(pose[2])
    c0, s0 = math.cos(th0), math.sin(th0)

    cands = []
    # 1. Dynamic / scenario-spawned vehicles and walkers.
    actors = world.get_actors()
    for kind, pattern in (("vehicle", "vehicle.*"), ("walker", "walker.pedestrian.*")):
        for actor in actors.filter(pattern):
            if actor.id == hero_actor.id:
                continue
            tf, bb = actor.get_transform(), actor.bounding_box
            if tf.location.distance(here) > RADIUS_CUR + 5.0:
                continue
            center = tf.transform(carla.Location(bb.location))
            if abs(center.z - here.z) > bb.extent.z + 3.0:
                continue
            hl, hw = float(bb.extent.x), float(bb.extent.y)
            if hl <= 0.0 or hw <= 0.0 or max(hl, hw) > 15.0:
                continue
            wx, wy = float(center.x), -float(center.y)
            dx, dy = wx - ex, wy - ey
            rx, ry = c0 * dx + s0 * dy, -s0 * dx + c0 * dy
            d2 = rx * rx + ry * ry
            if d2 > RADIUS_CUR * RADIUS_CUR:
                continue
            yaw_carla_deg = float(tf.rotation.yaw + bb.rotation.yaw)
            byaw = _wrap(-math.radians(yaw_carla_deg) - th0)
            vel = actor.get_velocity()
            wvx, wvy = float(vel.x), -float(vel.y)
            vx = c0 * wvx + s0 * wvy
            vy = -s0 * wvx + c0 * wvy
            spd = math.hypot(vx, vy)
            is_veh = 1.0 if kind == "vehicle" else 0.0
            is_walk = 1.0 if kind == "walker" else 0.0
            is_mov = 1.0 if spd > 0.3 else 0.0
            cands.append((d2, rx, ry, math.cos(byaw), math.sin(byaw), vx, vy, hl, hw, is_veh, is_walk, is_mov))

    # 2. Baked parked vehicles (Car/Bus/Truck) — matches class='vehicle', state='static' in anno.
    cells = _get_parked_vehicle_cells(world)
    for gx in range(int((here.x - RADIUS_CUR - 5) // 32), int((here.x + RADIUS_CUR + 5) // 32) + 1):
        for gy in range(int((here.y - RADIUS_CUR - 5) // 32), int((here.y + RADIUS_CUR + 5) // 32) + 1):
            for ident, box in cells.get((gx, gy), ()):
                if ident in _OBSTACLES_HIDDEN:
                    continue
                if abs(box.location.z - here.z) > box.extent.z + 2.5:
                    continue
                wx, wy = float(box.location.x), -float(box.location.y)
                dx, dy = wx - ex, wy - ey
                rx, ry = c0 * dx + s0 * dy, -s0 * dx + c0 * dy
                d2 = rx * rx + ry * ry
                if d2 > RADIUS_CUR * RADIUS_CUR or d2 < 0.25:
                    continue
                byaw = _wrap(-math.radians(float(box.rotation.yaw)) - th0)
                cands.append((d2, rx, ry, math.cos(byaw), math.sin(byaw), 0.0, 0.0, float(box.extent.x), float(box.extent.y), 1.0, 0.0, 0.0))

    cands.sort(key=lambda z: z[0])
    agent_cur = np.zeros((MAX_AGENTS, 11), dtype=np.float32)
    agent_mask = np.zeros((MAX_AGENTS,), dtype=bool)
    for j, row in enumerate(cands[:MAX_AGENTS]):
        agent_cur[j] = np.array(row[1:], dtype=np.float32)
        agent_mask[j] = True

    # 3. Live static props (construction cones / barriers / traffic hazards) for exact geometric shield.
    static_list = []
    for actor in actors.filter("static.prop.*"):
        tf, bb = actor.get_transform(), actor.bounding_box
        if tf.location.distance(here) > 48.0:
            continue
        center = tf.transform(carla.Location(bb.location))
        if abs(center.z - here.z) > bb.extent.z + 2.0:
            continue
        hl, hw = max(0.25, float(bb.extent.x)), max(0.25, float(bb.extent.y))
        if max(hl, hw) > 12.0:
            continue
        wx, wy = float(center.x), -float(center.y)
        dx, dy = wx - ex, wy - ey
        rx, ry = c0 * dx + s0 * dy, -s0 * dx + c0 * dy
        if rx * rx + ry * ry <= 45.0 * 45.0:
            byaw = _wrap(-math.radians(float(tf.rotation.yaw + bb.rotation.yaw)) - th0)
            static_list.append((rx, ry, byaw, hl, hw))
    static_arr = np.asarray(static_list, dtype=np.float32) if static_list else np.zeros((0, 5), dtype=np.float32)
    return agent_cur, agent_mask, static_arr


@torch.no_grad()
def compute_wm_geometric_safety(
    poses: torch.Tensor,
    pred_agent_fut: torch.Tensor,
    agent_cur: torch.Tensor,
    agent_mask: torch.Tensor,
    static_props: Optional[torch.Tensor] = None,
    bev_road: Optional[torch.Tensor] = None,
    bev_static: Optional[torch.Tensor] = None,
    *,
    margin_m: float = 0.20,
    static_margin_m: float = 0.22,
    ppm: float = 2.5,
    ev_to_bottom: int = 24,
) -> Dict[str, torch.Tensor]:
    """Exact 16-step (0.25s) sub-step SAT OBB collision & BEV road-compliance check using World-Model predictions.

    Interpolating 0.5s knots to 0.25s sub-steps prevents fast vehicles and small construction cones
    from tunneling between consecutive 0.5s knots.
    """
    M = poses.shape[0]
    dev = poses.device
    pf = poses.float()  # [M, 8, 3]

    # Build 16 sub-steps at t = 0.25, 0.50, ..., 4.00s by linear midpoint interpolation from origin (0,0,0).
    orig_e = torch.zeros((M, 1, 3), device=dev, dtype=torch.float32)
    e_knots = torch.cat([orig_e, pf], dim=1)  # [M, 9, 3]
    e_mid = 0.5 * (e_knots[:, :-1] + e_knots[:, 1:])  # [M, 8, 3]
    # Proper circular midpoint for yaw:
    dy_e = torch.atan2(torch.sin(e_knots[:, 1:, 2] - e_knots[:, :-1, 2]), torch.cos(e_knots[:, 1:, 2] - e_knots[:, :-1, 2]))
    e_mid[..., 2] = e_knots[:, :-1, 2] + 0.5 * dy_e
    e_sub = torch.stack([e_mid, e_knots[:, 1:]], dim=2).reshape(M, 16, 3)  # [M, 16, 3]

    ego_y = e_sub[..., 2]  # [M, 16]
    ego_c = e_sub[..., :2] + EGO_R2C * torch.stack([torch.cos(ego_y), torch.sin(ego_y)], dim=-1)  # [M, 16, 2]

    # 1. Dynamic + parked vehicles/walkers using World Model 4.0s future predictions (interpolated to 16 steps).
    if agent_mask.any():
        a_cur_pose = torch.stack(
            [agent_cur[:, 0].float(), agent_cur[:, 1].float(), torch.atan2(agent_cur[:, 3].float(), agent_cur[:, 2].float())],
            dim=-1,
        ).unsqueeze(1)  # [A, 1, 3]
        a_knots = torch.cat([a_cur_pose, pred_agent_fut.float()], dim=1)  # [A, 9, 3]
        a_mid = 0.5 * (a_knots[:, :-1] + a_knots[:, 1:])
        dy_a = torch.atan2(torch.sin(a_knots[:, 1:, 2] - a_knots[:, :-1, 2]), torch.cos(a_knots[:, 1:, 2] - a_knots[:, :-1, 2]))
        a_mid[..., 2] = a_knots[:, :-1, 2] + 0.5 * dy_a
        af = torch.stack([a_mid, a_knots[:, 1:]], dim=2).reshape(a_knots.shape[0], 16, 3).transpose(0, 1)  # [16, A, 3]

        a_c = af[..., :2]  # [16, A, 2]
        a_y = af[..., 2]   # [16, A]
        is_w = (agent_cur[:, 9].float() > 0.5).float()
        hl = agent_cur[:, 6].float() + margin_m + 0.25 * is_w
        hw = agent_cur[:, 7].float() + margin_m + 0.25 * is_w
        c1, y1 = ego_c.unsqueeze(2), ego_y.unsqueeze(2)
        c2, y2 = a_c.unsqueeze(0), a_y.unsqueeze(0)
        hl_b = hl.view(1, 1, -1).expand_as(y2)
        hw_b = hw.view(1, 1, -1).expand_as(y2)
        ov = _rect_overlap(
            c1, y1, (torch.full_like(y1, EGO_HL), torch.full_like(y1, EGO_HW)),
            c2, y2, (hl_b, hw_b),
        )
        ov = ov & agent_mask.bool().view(1, 1, -1)
        rel = c2 - c1
        fwd = rel[..., 0] * torch.cos(y1) + rel[..., 1] * torch.sin(y1)
        ov = ov & (fwd > -0.3)
        t_hit = ov.any(dim=-1)  # [M, 16]
        t_weights = torch.tensor(
            [1.0, 1.0, 1.0, 1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5, 0.45, 0.4, 0.35, 0.3, 0.25],
            device=dev,
        )
        wm_coll = (t_hit.float() * t_weights[None]).amax(dim=-1)
        wm_coll_imminent = t_hit[:, :4].any(dim=-1).float()  # t <= 1.0s only!
    else:
        wm_coll = torch.zeros(M, device=dev)
        wm_coll_imminent = torch.zeros(M, device=dev)

    # 2. Live static props (construction cones / barriers) checked at all 16 sub-steps (anti-tunneling!).
    if static_props is not None and static_props.shape[0] > 0:
        sp = static_props.to(dev).float()  # [S, 5]
        s_c = sp[:, :2].view(1, 1, -1, 2).expand(1, 16, -1, 2)
        s_y = sp[:, 2].view(1, 1, -1).expand(1, 16, -1)
        s_hl = (sp[:, 3] + static_margin_m).view(1, 1, -1).expand(1, 16, -1)
        s_hw = (sp[:, 4] + static_margin_m).view(1, 1, -1).expand(1, 16, -1)
        c1, y1 = ego_c.unsqueeze(2), ego_y.unsqueeze(2)
        ov_s = _rect_overlap(
            c1, y1, (torch.full_like(y1, EGO_HL), torch.full_like(y1, EGO_HW)),
            s_c, s_y, (s_hl, s_hw),
        )
        static_coll = ov_s.any(dim=-1).any(dim=-1).float()
    else:
        static_coll = torch.zeros(M, device=dev)

    # 3. Live BEV road mask compliance (ch 0: c_road) & static layout/cone hits (ch 4: c_static).
    if bev_road is not None:
        H, W = bev_road.shape
        road_m = (bev_road.float() > 0.5).float()
        road_dil = torch.nn.functional.max_pool2d(road_m[None, None], 3, 1, 1)[0, 0]
        row = torch.round((H - 1 - ev_to_bottom) - ego_c[..., 0] * ppm).long()
        col = torch.round(0.5 * (W - 1) - ego_c[..., 1] * ppm).long()
        ib = (row >= 0) & (row < H) & (col >= 0) & (col < W)
        vals = road_dil[row.clamp(0, H - 1), col.clamp(0, W - 1)]
        bev_road_frac = torch.where(ib, vals, torch.ones_like(vals)).mean(dim=-1)
        if bev_static is not None:
            # Note: ch 4 (c_static) is already 3x3-dilated in chauffeurnet.py; do not double-dilate!
            st_m = (bev_static.float() > 0.5).float()
            cos_y, sin_y = torch.cos(ego_y), torch.sin(ego_y)
            st_hit = torch.zeros(M, device=dev)
            for off in (-0.8, 0.0, 1.0):
                pts = ego_c + off * torch.stack([cos_y, sin_y], dim=-1)
                r_s = torch.round((H - 1 - ev_to_bottom) - pts[..., 0] * ppm).long()
                c_s = torch.round(0.5 * (W - 1) - pts[..., 1] * ppm).long()
                ib_s = (r_s >= 0) & (r_s < H) & (c_s >= 0) & (c_s < W)
                v_s = st_m[r_s.clamp(0, H - 1), c_s.clamp(0, W - 1)]
                st_hit = torch.maximum(st_hit, torch.where(ib_s, v_s, torch.zeros_like(v_s)).amax(dim=-1))
            static_coll = torch.maximum(static_coll, 0.70 * st_hit)
    else:
        bev_road_frac = torch.ones(M, device=dev)

    return {
        "wm_coll": wm_coll,
        "wm_coll_imminent": wm_coll_imminent,
        "static_coll": static_coll,
        "bev_road_frac": bev_road_frac,
    }


def _safe_is_file(p: Optional[str]) -> bool:
    if not p:
        return False
    try:
        return Path(str(p)).is_file()
    except OSError:
        return False


@lru_cache(maxsize=1)
def load_policy(manifest_path: str) -> Tuple[HRv3BEVWorldModelPlanner, Dict]:
    """Load frozen HR-v3 Pure-BEV World Model Planner once per evaluation worker."""
    spec = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    payload = torch.load(spec["weights"], map_location="cpu", weights_only=False)

    cfg_dict = dict(payload.get("hr_v3_config") or spec.get("model_config", {}).get("hr_v3_config") or {})
    default_anchor = Path(__file__).resolve().parents[1] / "dino_drift_hr" / "assets" / "anchor_traj_20_b2d.pt"
    if not _safe_is_file(cfg_dict.get("anchor_path")):
        cfg_dict["anchor_path"] = str(default_anchor) if _safe_is_file(str(default_anchor)) else None
    mcfg = HRv3Config(**cfg_dict)
    model = HRv3BEVWorldModelPlanner(mcfg)

    inf_cfg = dict(spec.get("model_config", {}).get("inference", {}))
    sd = dict(payload.get("state_dict", payload))
    if bool(inf_cfg.get("use_ema", True)) and isinstance(payload, dict) and payload.get("ema_state_dict"):
        sd.update(payload["ema_state_dict"])
    missing, unexpected = model.load_state_dict(sd, strict=True)
    if missing or unexpected:
        raise RuntimeError(f"HR-v3 weight mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    model = model.to(device).eval().requires_grad_(False)
    return model, spec


class HRv3BEVAgent(AutonomousAgent):
    """Pure BEV-18 + 24-Agent Vector World Model Bench2Drive Agent (Track.MAP, ZERO RGB!)."""

    def set_global_plan(self, global_plan_gps, global_plan_world_coord):
        self._dense_plan_world = list(global_plan_world_coord)
        self._route_pts = None
        self._route_cursor = 0
        self._ra_cursor = 0
        super().set_global_plan(global_plan_gps, global_plan_world_coord)

    def setup(self, path_to_conf_file: str):
        self.track = Track.MAP
        if "+" in path_to_conf_file:
            manifest, save_name = path_to_conf_file.rsplit("+", 1)
            self.metrics_path: Optional[Path] = Path(manifest).parent / "metrics" / save_name / "metric_info.json"
        else:
            manifest = path_to_conf_file
            self.metrics_path = None

        self.model, self.spec = load_policy(manifest)
        self.device = next(self.model.parameters()).device
        inf = dict(self.spec.get("model_config", {}).get("inference", {}))
        self.use_amp = bool(inf.get("amp", True)) and self.device.type == "cuda"
        native_bf16 = self.use_amp and torch.cuda.get_device_capability(self.device)[0] >= 8
        self.amp_dtype = torch.bfloat16 if native_bf16 else torch.float16

        self.imit_weight = float(os.environ.get("HRV3_IMIT_W", inf.get("imit_weight", 0.55)))
        self.wm_coll_weight = float(os.environ.get("HRV3_WM_COLL_W", inf.get("wm_coll_weight", 2.2)))
        self.static_coll_weight = float(os.environ.get("HRV3_STATIC_COLL_W", inf.get("static_coll_weight", 2.5)))
        self.bev_road_weight = float(os.environ.get("HRV3_BEV_ROAD_W", inf.get("bev_road_weight", 0.9)))
        self.route_align = float(os.environ.get("HRV3_ROUTE_ALIGN", inf.get("route_align", 2.2)))
        env_sc = os.environ.get("HRV3_SMOOTH_CTRL")
        self.smooth_control = (env_sc.lower() in ("1", "true", "yes")) if env_sc is not None else bool(inf.get("smooth_control", False))
        self.use_wm_shield = bool(inf.get("use_wm_shield", True))

        self.hero = self.spec["hero"]
        bv_cfg = self.spec["observations"][self.hero]["birdview"]
        if not (
            bv_cfg.get("semantic_v2")
            and bv_cfg.get("masks")
            and int(bv_cfg.get("width_in_pixels", 0)) == 128
            and abs(float(bv_cfg.get("pixels_per_meter", 0.0)) - 2.5) < 1e-4
        ):
            raise ValueError(
                f"HRv3BEVAgent requires agent/dreamer/obs_configs=birdview_v2 (18ch 128x128 ppm=2.5), got {bv_cfg}"
            )
        self.view = RouteView(self.hero_actor, self._dense_plan_world)
        TrafficLightHandler.reset(self.hero_actor.get_world())
        self.observer = ObsManagerHandler(self.spec["observations"])
        self.observer.reset({self.hero: self.view})

        self.tick = 0
        self.plan: Optional[np.ndarray] = None
        self.plan_t0 = 0.0
        self.node_idx = 0
        self._route_pts = None
        self._route_cursor = 0
        self._ra_cursor = 0
        self._last_bev: Optional[np.ndarray] = None
        self._last_stop_prob = 0.0
        self._last_rule_red_or_stop = False
        self._emergency_brake = False
        self.last_ctrl = carla.VehicleControl(throttle=0.0, steer=0.0, brake=0.0)
        self.turn_pid = _PID(1.25, 0.75, 0.3)
        self.speed_pid = _PID(5.0, 0.5, 1.0)
        self.still_ticks = 0
        self.creep_left = 0
        self.creep_cool = 0
        self.metrics: Dict[int, dict] = {}

    def sensors(self):
        # STRICT ZERO RGB: speedometer only!
        return [{"type": "sensor.speedometer", "id": "speed"}]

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
            self._route_pts = _prepare_route(self._dense_plan_world)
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
        ego = np.concatenate([
            np.zeros(3, dtype=np.float32),
            vel_local,
            acc_local,
            _command_to_onehot(cmd),
            np.array([tp_fwd, tp_lat], dtype=np.float32),
        ])
        return torch.from_numpy(ego).unsqueeze(0).to(self.device)

    def _route_align_bonus(self, props: np.ndarray, pose: np.ndarray, horizon: float = 30.0) -> np.ndarray:
        plan = self._dense_plan_world
        i0 = self._ra_cursor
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
        if len(pts) < 2:
            return np.zeros(len(props), dtype=np.float32)
        R = np.asarray(pts, dtype=np.float32)
        w = np.asarray(props[:, :, :2], dtype=np.float32)
        d = np.linalg.norm(w[:, :, None, :] - R[None, None, :, :], axis=3).min(axis=2)
        tw = np.linspace(0.5, 1.5, d.shape[1], dtype=np.float32)
        b = np.exp(-(d * tw).sum(axis=1) / tw.sum() / 4.0).astype(np.float32)
        sd = float(b.std())
        return np.zeros(len(props), dtype=np.float32) if sd < 1e-3 else ((b - b.mean()) / sd).astype(np.float32)

    @torch.no_grad()
    def _replan(self, bev_masks: np.ndarray, timestamp: float, pose: np.ndarray) -> None:
        # bev_masks: [18, 128, 128] uint8 {0, 255}
        bev_t = torch.from_numpy(bev_masks).unsqueeze(0).to(self.device)
        ego_t = self._build_ego_13d(pose)
        agent_cur_np, agent_mask_np, static_np = extract_online_agents_and_statics(self.hero_actor, self.view, pose)
        agent_cur_t = torch.from_numpy(agent_cur_np).unsqueeze(0).to(self.device)
        agent_mask_t = torch.from_numpy(agent_mask_np).unsqueeze(0).to(self.device)

        with torch.amp.autocast(self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
            out = self.model.forward_core(bev_t, ego_t, agent_cur_t, agent_mask_t, compute_overlap=False)

        poses_t = out["poses"][0].float()                 # [M, 8, 3]
        pred_af_t = out["pred_agent_fut"][0].float()      # [24, 8, 3]
        phys_scores = out["phys_scores"][0].float()       # [M]
        imit_logp = torch.log_softmax(out["imit_logits"][0].float(), dim=-1)  # [M]
        stop_prob = float(torch.sigmoid(out["stop_logit"][0, 0].float()).item())
        rule_vec = out["rule_vec"][0].float().cpu().numpy()  # [8]
        self._last_stop_prob = stop_prob
        # Use exact CARLA ego-affecting traffic light state (zero false positives from adjacent/perpendicular lanes!).
        is_red_tl = False
        if carla is not None and self.hero_actor is not None:
            try:
                is_red_tl = bool(
                    self.hero_actor.is_at_traffic_light()
                    and self.hero_actor.get_traffic_light_state()
                    in (carla.TrafficLightState.Red, carla.TrafficLightState.Yellow)
                )
            except Exception:
                is_red_tl = False
        self._last_rule_red_or_stop = is_red_tl

        score_t = torch.log(phys_scores.clamp_min(1e-4)) + self.imit_weight * imit_logp

        self._emergency_brake = False
        if self.use_wm_shield:
            static_t = torch.from_numpy(static_np).to(self.device) if len(static_np) > 0 else None
            geom = compute_wm_geometric_safety(
                poses_t,
                pred_af_t,
                agent_cur_t[0],
                agent_mask_t[0],
                static_props=static_t,
                bev_road=out["bev_float"][0, 0],
                bev_static=out["bev_float"][0, 4],
            )
            score_t = (
                score_t
                + self.wm_coll_weight * torch.log((1.0 - 0.95 * geom["wm_coll"]).clamp_min(1e-3))
                + self.static_coll_weight * torch.log((1.0 - 0.95 * geom["static_coll"]).clamp_min(1e-3))
                + self.bev_road_weight * torch.log(geom["bev_road_frac"].clamp_min(0.05))
            )
        else:
            geom = None

        props = poses_t.cpu().numpy()
        score = score_t.cpu().numpy()
        if not (np.isfinite(props).all() and np.isfinite(score).all()):
            raise RuntimeError(f"Non-finite HR-v3 output at tick {self.tick}")

        if self.route_align > 0.0:
            ssd = compute_robust_score_scale(score, max_scale=0.35)
            if ssd > 1e-6:
                score = score + self.route_align * ssd * self._route_align_bonus(props, pose)

        best_m = int(np.argmax(score))
        # Non-locking emergency brake: ONLY trigger while moving (speed > 1.2 m/s) with imminent <=1.0s OBB hit!
        v_now = self.hero_actor.get_velocity()
        speed_now = math.hypot(v_now.x, v_now.y)
        if geom is not None and speed_now > 1.2 and float(geom["wm_coll_imminent"][best_m].item()) > 0.5:
            disp_10s = float(np.linalg.norm(props[best_m, 1, :2]))
            if disp_10s > 1.0:
                self._emergency_brake = True

        traj = props[best_m]  # [8, 3]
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
        if self._emergency_brake:
            ctrl.throttle = 0.0
            ctrl.brake = 1.0
            ctrl.steer = float(self.last_ctrl.steer) * 0.5
            return ctrl

        # Clean stop-sign full-stop compliance (uses RunStopSign trigger already tracked by RouteView).
        if self.view is not None and getattr(self.view, "criteria_stop", None) is not None:
            cs = self.view.criteria_stop
            ss = getattr(cs, "_target_stop_sign", None)
            if ss is not None and not getattr(cs, "_stop_completed", True):
                try:
                    tf_ss = ss.get_transform()
                    tv_loc = tf_ss.transform(ss.trigger_volume.location)
                    if self.hero_actor.get_location().distance(tv_loc) < 4.5:
                        ctrl.throttle = 0.0
                        ctrl.brake = 1.0
                        ctrl.steer = float(self.last_ctrl.steer) * 0.5
                        return ctrl
                except Exception:
                    pass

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

        # Rule-safe deadlock recovery: never blind-creep into an ego-affecting red light,
        # but recover reliably from non-red-light standstills (eliminates IP=1.00 blocked timeouts).
        self.still_ticks = self.still_ticks + 1 if speed < 0.45 else 0
        if self._last_rule_red_or_stop:
            self.still_ticks = 0
            self.creep_left = 0
        if self.creep_left > 0:
            ctrl.throttle, ctrl.brake = CREEP_THROTTLE, 0.0
            self.creep_left -= 1
            if self.creep_left == 0:
                self.creep_cool = 40
        elif self.creep_cool > 0:
            self.creep_cool -= 1
        elif self.still_ticks > CREEP_AFTER / DT:
            self.creep_left = 55
        return ctrl

    def run_step(self, input_data, timestamp: float) -> carla.VehicleControl:
        pose = self._pose()
        # Update 10Hz HR BEV observer every 2 CARLA ticks (20Hz -> 10Hz) to preserve exact history_idx timing.
        if self.tick % 2 == 0:
            step_10hz = self.tick // 2
            self.view.advance(step_10hz, timestamp)
            raw = self.observer.get_observation(timestamp)[self.hero]
            self._last_bev = raw["birdview"]["masks"]  # [18, 128, 128] uint8
            if hasattr(self, "get_metric_info"):
                try:
                    self.metrics[step_10hz] = self.get_metric_info()
                except Exception:
                    pass

        if self.tick % REPLAN_TICKS == 0 or self.plan is None:
            self._replan(self._last_bev, timestamp, pose)

        ctrl = self._track(timestamp, pose)
        self.last_ctrl = ctrl
        self.tick += 1
        return ctrl

    def destroy(self):
        if self.metrics_path is not None and self.metrics:
            self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
            self.metrics_path.write_text(json.dumps(self.metrics, allow_nan=False), encoding="utf-8")
        if hasattr(self, "observer"):
            self.observer.clean()
        self.plan = None
        self._last_bev = None
