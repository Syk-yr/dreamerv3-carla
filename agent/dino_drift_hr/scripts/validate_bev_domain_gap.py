#!/usr/bin/env python3
"""Mandatory CARLA 0.9.15 Domain Gap Gate: Online HR-v2 chauffeurnet.py vs Offline b2d_bev_builder.py.

Runs 4 representative routes (Town03, Town07, Town01, Town10HD) with vehicles, pedestrians,
traffic lights, and static obstacles:
  1. Records online HR-v2 18ch 42m BEV + 10D RlBirdviewWrapper state directly from CARLA.
  2. Exports per-frame Bench2Drive-format ``anno`` dicts + static town metadata, and rebuilds
     the 18ch 42m BEV + 10D state purely via ``OfflineHRv2BEVBuilder``.
  3. Feeds both online and offline sequences into frozen HR-v2 ``15004.pt`` and measures:
     - Per-channel IoU across all 18 channels
     - Hidden state cosine similarity ``cos(h_online, h_offline)`` (both deter 512D and feat 1536D)
     - B2D risk MAE (4 risk channels across horizons (5, 10, 15, 30)) + reward/value MAE.
"""
import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Tuple

import carla
import numpy as np
import torch
import torch.nn.functional as F

# Ensure remote HR-v2 reference sources precede local HR for exact chauffeurnet.py fidelity.
REF_SRC = Path("/home/syk/.config/orca/chat-scratch/ed814c11696f208ea3492fa192ca5c08/hr_v2_ref/overlay")
REF_MAPS = Path("/home/syk/.config/orca/chat-scratch/ed814c11696f208ea3492fa192ca5c08/hr_v2_ref/maps")
LOCAL_HR = Path("/home/syk/workspace/HR")
PACK_ROOT = Path(__file__).resolve().parents[1]

for p in (str(PACK_ROOT), str(REF_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

from envs.carla_gym.core.obs_manager.birdview.chauffeurnet import ObsManager as OnlineChauffeurNet  # noqa: E402
from envs.carla_gym.core.obs_manager.actor_state.control import ObsManager as OnlineControlObs  # noqa: E402
from envs.carla_gym.core.obs_manager.actor_state.velocity import ObsManager as OnlineVelObs  # noqa: E402
from envs.carla_gym.core.obs_manager.actor_state.route import ObsManager as OnlineRouteObs  # noqa: E402
from envs.carla_gym.core.task_actor.common.criteria.run_stop_sign import RunStopSign  # noqa: E402
from envs.carla_gym.utils.traffic_light import TrafficLightHandler  # noqa: E402
from envs.carla_gym.utils.obstacles import obstacle_boxes  # noqa: E402
from envs.gym_carla_rlbirdview import RlBirdviewWrapper  # noqa: E402
from envs.carla_gym.agents.navigation.global_route_planner import GlobalRoutePlanner  # noqa: E402

from dino_drift_hr.b2d_bev_builder import BEV_CHANNEL_NAMES, OfflineHRv2BEVBuilder, build_hr_state_from_anno  # noqa: E402
from dino_drift_hr.hr_teacher import load_hr_v2_teacher  # noqa: E402


INPUT_STATES = ["control", "vel_xy", "acc_xy", "yaw_rate", "route_heading", "speed_limit"]


def _wait_carla(port: int, timeout: float = 90.0) -> carla.Client:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            c = carla.Client("localhost", port)
            c.set_timeout(10.0)
            c.get_server_version()
            c.set_timeout(120.0)
            return c
        except RuntimeError:
            time.sleep(2.0)
    raise RuntimeError(f"CARLA port {port} not ready after {timeout}s")


class _EgoWrapper:
    """Minimal TaskVehicle-compatible wrapper for online HR-v2 ObsManagers."""

    def __init__(self, vehicle: carla.Vehicle, route_plan):
        self.vehicle = vehicle
        self.route_plan = list(route_plan)
        self.criteria_stop = RunStopSign(vehicle.get_world())
        self.collision_px = False
        self._route_idx = 0
        self.route_length = sum(
            self.route_plan[i][0].transform.location.distance(self.route_plan[i + 1][0].transform.location)
            for i in range(max(0, len(self.route_plan) - 1))
        )
        self.route_completed = 0.0

    def advance(self, step: int, sim_time: float):
        loc = self.vehicle.get_location()
        while len(self.route_plan) > 2:
            wp_loc = self.route_plan[0][0].transform.location
            if loc.distance(wp_loc) < 3.0:
                self.route_plan.pop(0)
            else:
                break
        self.criteria_stop.tick(self.vehicle, {"step": step, "relative_simulation_time": sim_time})


def _extract_static_town_assets(world: carla.World) -> Tuple[List[dict], List[Tuple]]:
    """Extract per-town static traffic-light stoplines and static environment obstacle boxes."""
    tl_entries = []
    for i in range(TrafficLightHandler.num_tl):
        tv_loc = TrafficLightHandler.list_tv_loc[i]
        vtx = [
            ((float(p[0].x), float(p[0].y)), (float(p[1].x), float(p[1].y)))
            for p in TrafficLightHandler.list_stopline_vtx[i]
        ]
        tl_entries.append(
            {
                "id": str(TrafficLightHandler.list_tl_actor[i].id),
                "tv_loc": [float(tv_loc.x), float(tv_loc.y), float(tv_loc.z)],
                "stoplines": vtx,
            }
        )
    env_statics = []
    labels = carla.CityObjectLabel
    for label in (
        labels.Car,
        labels.Bus,
        labels.Truck,
        labels.TrafficSigns,
        labels.Poles,
        labels.GuardRail,
        labels.Fences,
    ):
        for obj in world.get_environment_objects(label):
            b = obj.bounding_box
            e, p = b.extent, b.location
            if 0 < min(e.x, e.y) and max(e.x, e.y) <= 12 and e.z > 0.1:
                env_statics.append(
                    (float(p.x), float(p.y), float(p.z), float(b.rotation.yaw), float(e.x), float(e.y), float(e.z))
                )
    return tl_entries, env_statics


def _serialize_b2d_anno(
    world: carla.World,
    ego_wrap: _EgoWrapper,
    route_plan,
) -> dict:
    """Serialize live CARLA tick into exact Bench2Drive 0.0.4 ``anno`` schema."""
    ev = ego_wrap.vehicle
    tf = ev.get_transform()
    vel = ev.get_velocity()
    acc = ev.get_acceleration()
    ang = ev.get_angular_velocity()
    ctrl = ev.get_control()
    bb = ev.bounding_box
    ev_center = tf.transform(carla.Location(bb.location))

    # Transform acceleration to ego frame (Bench2Drive IMU convention).
    yaw_rad = math.radians(tf.rotation.yaw)
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    acc_ego_x = cy * acc.x + sy * acc.y
    acc_ego_y = -sy * acc.x + cy * acc.y
    speed = math.hypot(vel.x, vel.y)

    boxes = [
        {
            "class": "ego_vehicle",
            "id": str(ev.id),
            "center": [float(ev_center.x), float(ev_center.y), float(ev_center.z)],
            "location": [float(tf.location.x), float(tf.location.y), float(tf.location.z)],
            "bbx_loc": [float(bb.location.x), float(bb.location.y), float(bb.location.z)],
            "extent": [float(bb.extent.x), float(bb.extent.y), float(bb.extent.z)],
            "rotation": [float(tf.rotation.pitch), float(tf.rotation.roll), float(tf.rotation.yaw)],
            "speed": float(speed),
        }
    ]
    # Actors (vehicles, walkers, static.prop.*)
    for actor in world.get_actors():
        tid = actor.type_id
        if actor.id == ev.id:
            continue
        if tid.startswith("vehicle."):
            atf, abb = actor.get_transform(), actor.bounding_box
            if atf.location.distance(tf.location) > 60.0:
                continue
            ctr = atf.transform(carla.Location(abb.location))
            boxes.append(
                {
                    "class": "vehicle",
                    "id": str(actor.id),
                    "type_id": tid,
                    "center": [float(ctr.x), float(ctr.y), float(ctr.z)],
                    "extent": [float(abb.extent.x), float(abb.extent.y), float(abb.extent.z)],
                    "rotation": [
                        float(atf.rotation.pitch + abb.rotation.pitch),
                        float(atf.rotation.roll + abb.rotation.roll),
                        float(atf.rotation.yaw + abb.rotation.yaw),
                    ],
                }
            )
        elif tid.startswith("walker.pedestrian."):
            atf, abb = actor.get_transform(), actor.bounding_box
            if atf.location.distance(tf.location) > 60.0:
                continue
            ctr = atf.transform(carla.Location(abb.location))
            boxes.append(
                {
                    "class": "walker",
                    "id": str(actor.id),
                    "type_id": tid,
                    "center": [float(ctr.x), float(ctr.y), float(ctr.z)],
                    "extent": [float(abb.extent.x), float(abb.extent.y), float(abb.extent.z)],
                    "rotation": [
                        float(atf.rotation.pitch + abb.rotation.pitch),
                        float(atf.rotation.roll + abb.rotation.roll),
                        float(atf.rotation.yaw + abb.rotation.yaw),
                    ],
                }
            )
        elif tid.startswith("static.prop."):
            atf, abb = actor.get_transform(), actor.bounding_box
            if atf.location.distance(tf.location) > 60.0:
                continue
            ctr = atf.transform(carla.Location(abb.location))
            ex, ey = max(0.2, float(abb.extent.x)), max(0.2, float(abb.extent.y))
            if max(ex, ey) <= 12.0 and abs(ctr.z - tf.location.z) <= abb.extent.z + 1.8:
                boxes.append(
                    {
                        "class": "traffic_sign",
                        "id": str(actor.id),
                        "type_id": tid,
                        "center": [float(ctr.x), float(ctr.y), float(ctr.z)],
                        "extent": [ex, ey, float(abb.extent.z)],
                        "rotation": [
                            float(atf.rotation.pitch + abb.rotation.pitch),
                            float(atf.rotation.roll + abb.rotation.roll),
                            float(atf.rotation.yaw + abb.rotation.yaw),
                        ],
                    }
                )
        elif "traffic_light" in tid:
            atf = actor.get_transform()
            tv = actor.trigger_volume
            tv_world = atf.transform(tv.location)
            if tv_world.distance(tf.location) > 60.0:
                continue
            boxes.append(
                {
                    "class": "traffic_light",
                    "id": str(actor.id),
                    "type_id": tid,
                    "state": int(actor.state),
                    "trigger_volume_location": [float(tv_world.x), float(tv_world.y), float(tv_world.z)],
                    "trigger_volume_extent": [float(tv.extent.x), float(tv.extent.y), float(tv.extent.z)],
                    "trigger_volume_rotation": [float(atf.rotation.pitch), float(atf.rotation.roll), float(atf.rotation.yaw)],
                }
            )

    # Active stop sign (if any)
    stop_sign = ego_wrap.criteria_stop._target_stop_sign
    if stop_sign is not None and not ego_wrap.criteria_stop._stop_completed:
        stf = stop_sign.get_transform()
        stv = stop_sign.trigger_volume
        stv_w = stf.transform(stv.location)
        e = max(float(stv.extent.x), float(stv.extent.y))
        boxes.append(
            {
                "class": "traffic_sign",
                "id": str(stop_sign.id),
                "type_id": "traffic.stop",
                "trigger_volume_location": [float(stv_w.x), float(stv_w.y), float(stv_w.z)],
                "trigger_volume_extent": [e, e, float(stv.extent.z)],
                "trigger_volume_rotation": [float(stf.rotation.pitch), float(stf.rotation.roll), float(stf.rotation.yaw)],
            }
        )

    near_wp = route_plan[min(3, len(route_plan) - 1)][0].transform.location
    return {
        "x": float(tf.location.x),
        "y": float(tf.location.y),
        "theta": float(math.radians(tf.rotation.yaw) + math.pi / 2.0),
        "speed": float(speed),
        "desired_speed": float(ev.get_speed_limit() / 3.6),
        "throttle": float(ctrl.throttle),
        "brake": float(ctrl.brake),
        "steer": float(ctrl.steer),
        "acceleration": [float(acc_ego_x), float(acc_ego_y), float(acc.z)],
        "angular_velocity": [math.radians(ang.x), math.radians(ang.y), math.radians(ang.z)],
        "x_command_near": float(near_wp.x),
        "y_command_near": float(near_wp.y),
        "bounding_boxes": boxes,
    }


def _run_route(
    client: carla.Client,
    tm: carla.TrafficManager,
    town: str,
    steps: int,
    seed: int,
    map_dirs: List[Path],
    teacher,
    use_static_town_cache: bool,
) -> Dict:
    rng = random.Random(seed)
    print(f"\n[gate] Loading {town} (seed={seed}, steps={steps}) ...", flush=True)
    world = client.load_world(town)
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = 0.1  # Exact 10Hz HR-v2 tick!
    settings.no_rendering_mode = False
    settings.deterministic_ragdolls = True
    world.apply_settings(settings)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(seed)

    # Force some traffic lights to Red/Yellow/Green variety so TL channels are active!
    world.tick()
    TrafficLightHandler.reset(world)
    carla_map = world.get_map()
    spawn_points = carla_map.get_spawn_points()
    rng.shuffle(spawn_points)

    bp_lib = world.get_blueprint_library()
    ego_bp = bp_lib.find("vehicle.lincoln.mkz_2020")
    ego_bp.set_attribute("role_name", "hero")

    spawned_actors = []
    ego = None
    start_sp = end_sp = None
    grp = GlobalRoutePlanner(carla_map, 2.0)  # Exact 2m HR waypoint spacing!
    for sp in spawn_points[:20]:
        ego = world.try_spawn_actor(ego_bp, sp)
        if ego is not None:
            start_sp = sp
            spawned_actors.append(ego)
            break
    assert ego is not None, f"Failed to spawn ego in {town}"

    # Pick a destination 120-250m away
    best_route = None
    for sp in spawn_points:
        d = start_sp.location.distance(sp.location)
        if 100.0 <= d <= 260.0:
            route = grp.trace_route(start_sp.location, sp.location)
            if len(route) >= 40:
                best_route = route
                end_sp = sp
                break
    if best_route is None:
        best_route = grp.trace_route(start_sp.location, spawn_points[-1].location)

    # Spawn surrounding vehicles (25), walkers (15 near route), and static props (8 near route)
    veh_bps = [b for b in bp_lib.filter("vehicle.*") if int(b.get_attribute("number_of_wheels")) == 4]
    for sp in spawn_points[1:35]:
        if len(spawned_actors) >= 26:
            break
        if sp.location.distance(start_sp.location) < 6.0:
            continue
        v = world.try_spawn_actor(rng.choice(veh_bps), sp)
        if v is not None:
            v.set_autopilot(True, tm.get_port())
            spawned_actors.append(v)

    walker_bps = list(bp_lib.filter("walker.pedestrian.*"))
    for idx in range(5, min(len(best_route), 55), 3):
        wp = best_route[idx][0]
        right = wp.transform.get_right_vector()
        for side in (-1.0, 1.0):
            loc = wp.transform.location + carla.Location(x=side * 3.5 * right.x, y=side * 3.5 * right.y, z=0.5)
            w = world.try_spawn_actor(rng.choice(walker_bps), carla.Transform(loc, wp.transform.rotation))
            if w is not None:
                spawned_actors.append(w)
                break

    prop_bps = [bp_lib.find(n) for n in ("static.prop.warningconstruction", "static.prop.trafficcone01") if bp_lib.find(n)]
    if prop_bps:
        for idx in range(6, min(len(best_route), 45), 6):
            wp = best_route[idx][0]
            right = wp.transform.get_right_vector()
            loc = wp.transform.location + carla.Location(x=2.2 * right.x, y=2.2 * right.y, z=0.2)
            pr = world.try_spawn_actor(rng.choice(prop_bps), carla.Transform(loc, wp.transform.rotation))
            if pr is not None:
                spawned_actors.append(pr)

    world.tick()
    ego_wrap = _EgoWrapper(ego, best_route)

    # Setup exact online HR-v2 chauffeurnet + state observers
    bv_cfg = {
        "width_in_pixels": 128,
        "pixels_ev_to_bottom": 24,
        "pixels_per_meter": 2.5,
        "history_idx": [-16, -11, -6, -1],
        "scale_bbox": True,
        "scale_mask_col": 1.0,
        "masks": True,
        "semantic_v2": True,
        "route_plan_steps": 180,
        "actor_boxes": True,  # Exact HR-v2 eval_bench2drive.py setting!
    }
    online_bv = OnlineChauffeurNet(bv_cfg)
    # Point online_bv directly to the exact HR-v2 map dir containing the true Town10HD.h5!
    online_bv._map_dir = REF_MAPS if (REF_MAPS / f"{town}.h5").is_file() else map_dirs[-1]
    online_bv.attach_ego_vehicle(ego_wrap)
    online_ctrl = OnlineControlObs({})
    online_ctrl.attach_ego_vehicle(ego_wrap)
    online_vel = OnlineVelObs({})
    online_vel.attach_ego_vehicle(ego_wrap)
    online_route = OnlineRouteObs({"route_steps": 10})
    online_route.attach_ego_vehicle(ego_wrap)

    offline_builder = OfflineHRv2BEVBuilder(map_dirs)
    offline_builder.reset(town)

    # Force a deterministic Red/Yellow/Green mix across town traffic lights so ALL 3 TL channels are gated!
    for idx_tl, tl_actor in enumerate(TrafficLightHandler.list_tl_actor):
        st = (carla.TrafficLightState.Red, carla.TrafficLightState.Yellow, carla.TrafficLightState.Green)[idx_tl % 3]
        tl_actor.set_state(st)
        tl_actor.freeze(True)

    # Optional static town cache (invariant 3D tv_loc stoplines + baked static level obstacles)
    tl_cache_list, env_statics = _extract_static_town_assets(world)
    if use_static_town_cache:
        offline_builder.set_static_town_assets(tl_cache_list, env_statics)

    # Drive ego along route using simple pure-pursuit follower (deterministic, keeps ego on route)
    online_bevs, offline_bevs = [], []
    online_states, offline_states = [], []
    actions_seq = []

    try:
        for step in range(steps):
            world.tick()
            sim_time = step * 0.1
            ego_wrap.advance(step, sim_time)

            # 1. Online HR-v2 observation
            raw_obs = {
                "birdview": online_bv.get_observation(),
                "control": online_ctrl.get_observation(),
                "velocity": online_vel.get_observation(),
                "route": online_route.get_observation(),
            }
            proc = RlBirdviewWrapper.process_obs(raw_obs, INPUT_STATES, train=True, masks=True)
            on_bev = proc["image"]     # (128, 128, 18) uint8
            on_state = proc["state"]   # (10,) float32

            # 2. Offline Bench2Drive anno -> OfflineHRv2BEVBuilder.step_anno (uses invariant tv_loc lookup!)
            anno = _serialize_b2d_anno(world, ego_wrap, ego_wrap.route_plan)
            route_xy = [(wp.transform.location.x, wp.transform.location.y) for wp, _ in ego_wrap.route_plan[:180]]
            off_bev, off_state = offline_builder.step_anno(anno, route_xy, channel_last=True)

            online_bevs.append(on_bev)
            offline_bevs.append(off_bev)
            online_states.append(on_state)
            offline_states.append(off_state)

            # Simple route follower control for next tick
            tf = ego.get_transform()
            vel = ego.get_velocity()
            spd = math.hypot(vel.x, vel.y)
            tgt = ego_wrap.route_plan[min(4, len(ego_wrap.route_plan) - 1)][0].transform.location
            yaw = math.radians(tf.rotation.yaw)
            dx, dy = tgt.x - tf.location.x, tgt.y - tf.location.y
            fwd = math.cos(yaw) * dx + math.sin(yaw) * dy
            right = -math.sin(yaw) * dx + math.cos(yaw) * dy
            steer = float(np.clip(math.atan2(right, max(fwd, 0.5)) * 0.8, -0.7, 0.7))
            throttle = float(np.clip((6.0 - spd) * 0.25, 0.0, 0.6))
            brake = 0.3 if spd > 7.5 else 0.0
            ego.apply_control(carla.VehicleControl(throttle=throttle, steer=steer, brake=brake))
            actions_seq.append([throttle - brake, steer])
    finally:
        online_bv.clean()
        for a in reversed(spawned_actors):
            try:
                if a.is_alive:
                    a.destroy()
            except Exception:
                pass
        world.tick()

    on_b = np.stack(online_bevs, axis=0)    # (T, 128, 128, 18)
    off_b = np.stack(offline_bevs, axis=0)
    on_s = np.stack(online_states, axis=0)  # (T, 10)
    off_s = np.stack(offline_states, axis=0)
    acts = np.asarray(actions_seq, dtype=np.float32)

    # 1. Per-channel IoU
    ch_iou = {}
    ch_active_frames = {}
    for c, name in enumerate(BEV_CHANNEL_NAMES):
        m1 = on_b[..., c] > 0
        m2 = off_b[..., c] > 0
        inter = int(np.logical_and(m1, m2).sum())
        union = int(np.logical_or(m1, m2).sum())
        ch_active_frames[name] = int(np.logical_or(m1, m2).any(axis=(1, 2)).sum())
        ch_iou[name] = float(inter / union) if union > 0 else None

    # 2. Frozen HR-v2 15004.pt latent & B2D risk comparison
    device = next(teacher.parameters()).device
    with torch.no_grad():
        on_b_t = torch.from_numpy(on_b).to(device)
        off_b_t = torch.from_numpy(off_b).to(device)
        on_s_t = torch.from_numpy(on_s).to(device)
        off_s_t = torch.from_numpy(off_s).to(device)
        acts_t = torch.from_numpy(acts).to(device)

        st_on = teacher.dynamics.initial(1, device=device)
        st_off = teacher.dynamics.initial(1, device=device)
        deter_cos_list, feat_cos_list, embed_cos_list = [], [], []
        feat_on_seq, feat_off_seq = [], []
        rew_err, val_err = [], []

        for t in range(len(on_b)):
            e_on = teacher.encode_bev(on_b_t[t : t + 1], on_s_t[t : t + 1])
            e_off = teacher.encode_bev(off_b_t[t : t + 1], off_s_t[t : t + 1])
            prev_a = torch.zeros((1, 2), device=device) if t == 0 else acts_t[t - 1 : t]
            is_f = torch.tensor([1.0 if t == 0 else 0.0], device=device)
            st_on, _ = teacher.dynamics.obs_step(st_on, prev_a, e_on, is_f, sample=False, straight_through=False)
            st_off, _ = teacher.dynamics.obs_step(st_off, prev_a, e_off, is_f, sample=False, straight_through=False)
            f_on = teacher.dynamics.get_feat(st_on)
            f_off = teacher.dynamics.get_feat(st_off)
            feat_on_seq.append(f_on)
            feat_off_seq.append(f_off)
            deter_cos_list.append(float(F.cosine_similarity(st_on["deter"], st_off["deter"], dim=-1).item()))
            feat_cos_list.append(float(F.cosine_similarity(f_on, f_off, dim=-1).item()))
            embed_cos_list.append(float(F.cosine_similarity(e_on, e_off, dim=-1).item()))
            rew_err.append(abs(float(teacher.predict_reward(f_on).item() - teacher.predict_reward(f_off).item())))
            val_err.append(abs(float(teacher.predict_value(f_on).item() - teacher.predict_value(f_off).item())))

        # Roll out 30-step counterfactual from mid-episode states to compare B2D risk MAE
        mid = min(20, len(on_b) - 31)
        if mid >= 0 and len(on_b) >= mid + 31:
            # Replay up to mid, then compare open-loop 30-step B2D predictions
            b2d_risk_maes = []
            for start_t in range(10, len(on_b) - 30, 10):
                # Re-rollout exact 30 steps using recorded actions from start_t
                s1 = teacher.dynamics.initial(1, device=device)
                s2 = teacher.dynamics.initial(1, device=device)
                for k in range(start_t + 1):
                    pa = torch.zeros((1, 2), device=device) if k == 0 else acts_t[k - 1 : k]
                    isf = torch.tensor([1.0 if k == 0 else 0.0], device=device)
                    s1, _ = teacher.dynamics.obs_step(s1, pa, teacher.encode_bev(on_b_t[k:k+1], on_s_t[k:k+1]), isf, sample=False)
                    s2, _ = teacher.dynamics.obs_step(s2, pa, teacher.encode_bev(off_b_t[k:k+1], off_s_t[k:k+1]), isf, sample=False)
                f1s, f2s = [], []
                for h in range(30):
                    a_h = acts_t[start_t + h : start_t + h + 1]
                    s1 = teacher.dynamics.img_step(s1, a_h, sample=False)
                    s2 = teacher.dynamics.img_step(s2, a_h, sample=False)
                    f1s.append(teacher.dynamics.get_feat(s1))
                    f2s.append(teacher.dynamics.get_feat(s2))
                y1 = teacher.predict_b2d(torch.stack(f1s, dim=1))  # [1, 4, 9]
                y2 = teacher.predict_b2d(torch.stack(f2s, dim=1))
                b2d_risk_maes.append(float((y1[..., :4] - y2[..., :4]).abs().mean().item()))
            b2d_risk_mae = float(np.mean(b2d_risk_maes))
        else:
            b2d_risk_mae = 0.0

    state_mae = float(np.abs(on_s - off_s).mean())
    res = {
        "town": town,
        "steps": steps,
        "use_static_town_cache": use_static_town_cache,
        "channel_iou": ch_iou,
        "channel_active_frames": ch_active_frames,
        "state_mae": state_mae,
        "embed_cos_mean": float(np.mean(embed_cos_list)),
        "deter_cos_mean": float(np.mean(deter_cos_list)),
        "feat_cos_mean": float(np.mean(feat_cos_list)),
        "b2d_risk_mae": b2d_risk_mae,
        "reward_mae": float(np.mean(rew_err)),
        "value_mae": float(np.mean(val_err)),
    }
    print(
        f"[gate:{town}] deter_cos={res['deter_cos_mean']:.4f} feat_cos={res['feat_cos_mean']:.4f} "
        f"b2d_risk_mae={res['b2d_risk_mae']:.5f} state_mae={res['state_mae']:.4f}",
        flush=True,
    )
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=35500)
    parser.add_argument("--steps", type=int, default=65)
    parser.add_argument("--towns", nargs="+", default=["Town03", "Town07", "Town01", "Town10HD"])
    parser.add_argument("--no-static-cache", action="store_true")
    parser.add_argument("--out-json", type=str, default=None)
    args = parser.parse_args()

    ref = Path("/home/syk/.config/orca/chat-scratch/ed814c11696f208ea3492fa192ca5c08/hr_v2_ref")
    teacher = load_hr_v2_teacher(
        str(ref / "ckpt/15004.pt"), str(ref / "ckpt/config.json"), device=torch.device("cuda"), freeze=True
    )
    map_dirs = [REF_MAPS, LOCAL_HR / "envs/carla_gym/core/obs_manager/birdview/maps"]

    client = _wait_carla(args.port)
    tm = client.get_trafficmanager(args.port + 6000)

    results = []
    for i, town in enumerate(args.towns):
        results.append(
            _run_route(
                client,
                tm,
                town,
                args.steps,
                seed=100 + i,
                map_dirs=map_dirs,
                teacher=teacher,
                use_static_town_cache=not args.no_static_cache,
            )
        )

    # Aggregate summary
    agg_iou = {}
    for ch in BEV_CHANNEL_NAMES:
        vals = [r["channel_iou"][ch] for r in results if r["channel_iou"][ch] is not None]
        agg_iou[ch] = float(np.mean(vals)) if vals else None
    summary = {
        "routes": results,
        "aggregate": {
            "channel_iou": agg_iou,
            "deter_cos_mean": float(np.mean([r["deter_cos_mean"] for r in results])),
            "feat_cos_mean": float(np.mean([r["feat_cos_mean"] for r in results])),
            "embed_cos_mean": float(np.mean([r["embed_cos_mean"] for r in results])),
            "b2d_risk_mae": float(np.mean([r["b2d_risk_mae"] for r in results])),
            "state_mae": float(np.mean([r["state_mae"] for r in results])),
            "reward_mae": float(np.mean([r["reward_mae"] for r in results])),
            "value_mae": float(np.mean([r["value_mae"] for r in results])),
        },
    }
    print("\n=== AGGREGATE DOMAIN GAP REPORT ===")
    print(json.dumps(summary["aggregate"], indent=2))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
