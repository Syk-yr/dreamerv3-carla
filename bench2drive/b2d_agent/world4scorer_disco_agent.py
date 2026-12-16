#!/usr/bin/env python3
"""bench2drive/b2d_agent/world4scorer_disco_agent.py

Closed-loop CARLA Bench2Drive agent for World4Scorer + DiscoRL (Disco103) meta-RL
fine-tuning and evaluation.
"""
import hashlib
import json
import math
from multiprocessing.connection import Client
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

import numpy as np

_B2D = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # bench2drive/
_REPO = os.path.dirname(_B2D)
_DINO = os.environ.get(
    "DINO_WEIGHTS",
    os.path.join(_REPO, "weights/vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors"),
)
for p in (_B2D, _REPO, os.path.join(_B2D, "b2d_agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

import carla  # noqa: E402
import torch  # noqa: E402
from leaderboard.autoagents.autonomous_agent import AutonomousAgent, Track  # noqa: E402
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider  # noqa: E402
from drivable import load_raster  # noqa: E402

import model_config  # noqa: E402
from disco_metrics import append_jsonl  # noqa: E402
from disco_dense import safety_event  # noqa: E402
from route_target import RouteCursor, TARGET_DIM  # noqa: E402
from b2d_metric_labels import DRIVE_F0, DRIVE_L0, DRIVE_RES, DRIVE_NF, DRIVE_NL  # noqa: E402
from w4s_disco_model import (  # noqa: E402
    World4ScorerDiscoModel,
    build_truncated_behaviour_logits,
)
from disco_w4s_learner import (  # noqa: E402
    CausalLookaheadRolloutBuffer,
    DiscoWorld4ScorerLearner,
    FIXED_PROGRESS_REF_SPEED,
    compute_multi_skill_driving_reward,
    compute_official_event_reward_delta,
)
from world4scorer_agent import (  # noqa: E402
    World4ScorerAgent,
    rgb_stack,
    PID,
    REPLAN_TICKS,
    ROUTE_ALIGN,
    ROUTE_ALIGN_H,
    previous_plan_ego,
    world_plan,
)


def get_entry_point():
    return "World4ScorerDiscoAgent"


_DISCO_SESSION: Dict[str, Any] = {}

# Only physical scene obstacles. Exclude debris painted on the road, sensors,
# light triggers and pedestrian controllers. These are training labels only.
_STATIC_OBSTACLES = {
    "static.prop.trafficwarning", "static.prop.constructioncone",
    "static.prop.warningconstruction", "static.prop.warningaccident",
    "static.prop.streetbarrier", "static.prop.container",
    "static.prop.vendingmachine", "static.prop.mesh",  # parked vehicles
}

_FF = DRIVE_F0 + DRIVE_RES * (np.arange(DRIVE_NF, dtype=np.float32) + 0.5)
_LL = DRIVE_L0 + DRIVE_RES * (np.arange(DRIVE_NL, dtype=np.float32) + 0.5)
_FG, _LG = np.meshgrid(_FF, _LL, indexing="ij")


def _resolve_path(path_str: str, cfg_dir: str) -> str:
    """Deterministically resolve relative paths even when the file does not exist yet."""
    if not path_str or os.path.isabs(path_str):
        return path_str
    if path_str.startswith(("bench2drive/", "disco_rl/", "leaderboard/", "navsim/", "weights/")):
        return os.path.join(_REPO, path_str)
    cand_repo = os.path.join(_REPO, path_str)
    if os.path.exists(cand_repo):
        return cand_repo
    cand_b2d = os.path.join(_B2D, path_str)
    if os.path.exists(cand_b2d):
        return cand_b2d
    return os.path.join(cfg_dir, path_str)


class World4ScorerDiscoAgent(World4ScorerAgent):
    """In-place World4Scorer + DiscoRL closed-loop CARLA agent (Single-Env & Multi-Env)."""

    def setup(self, path_to_conf_file: str):
        segs = path_to_conf_file.split("+")
        cfg_path = os.path.abspath(segs[0])
        cfg_dir = os.path.dirname(cfg_path)
        with open(cfg_path, "r") as f:
            self.agent_cfg = json.load(f)

        self.mode = self.agent_cfg.get("mode", "train")
        # The planner consumes only the four synchronized RGB frames at a
        # replan. Physics, criteria, PID and terminal snapshots stay at 20 Hz.
        self.training_camera_stride = 1
        if self.mode == "train" and self.agent_cfg.get("render_replans_only", False):
            self.training_camera_stride = REPLAN_TICKS
            self.sensor_interface._queue_timeout = 20.0
        self.env_id = int(os.environ.get("DISCO_ENV_ID", self.agent_cfg.get("env_id", 0)))
        self.server_socket = os.environ.get(
            "DISCO_SERVER_SOCK", self.agent_cfg.get("server_socket", "")
        )
        self.use_remote_server = bool(self.server_socket)

        self.explore_temp = float(self.agent_cfg.get("explore_temp", 0.5))
        self.explore_topk = int(self.agent_cfg.get("explore_topk", 8))
        self.batch_size = int(self.agent_cfg.get("batch_size", 4))
        self.unroll_length = int(self.agent_cfg.get("unroll_length", 16))
        self.max_route_pts = int(self.agent_cfg.get("max_route_pts", 32))
        self.path_a_repeats = int(self.agent_cfg.get("path_a_repeats", 2))
        self.save_every_updates = int(self.agent_cfg.get("save_every_updates", 10))
        self.inertial_weight = float(self.agent_cfg.get("inertial_weight", 0.0))
        self.route_align_weight = float(self.agent_cfg.get("route_align_weight", ROUTE_ALIGN))

        self.drivable_dir = _resolve_path(
            self.agent_cfg.get("drivable_dir", "bench2drive/data/drivable"),
            cfg_dir,
        )

        self.track = Track.SENSORS
        self.dev = "cuda" if (not self.use_remote_server and torch.cuda.is_available()) else "cpu"
        self.tick = 0
        self.plan = None
        self.greedy_plan = None
        self.plan_t0 = 0.0
        self.node_idx = 0
        self._tp_route = None
        self._tp_cursor = RouteCursor()
        self.turn_pid = PID(1.25, 0.75, 0.3)
        self.speed_pid = PID(5.0, 0.5, 1.0)
        self.still_ticks = 0
        self.creep_left = 0
        self.creep_cool = 0

        if "town_rasters" not in _DISCO_SESSION:
            _DISCO_SESSION["town_rasters"] = {}
        self.town_rasters = _DISCO_SESSION["town_rasters"]
        self.town_name = CarlaDataProvider.get_map().name.split("/")[-1]
        key = (self.drivable_dir, self.town_name)
        if self.mode == "train" and key not in self.town_rasters:
            # Town11 alone expands to ~1.7 GB. Retain only the active map per worker.
            self.town_rasters.clear()
            self.town_rasters[key] = load_raster(*key)

        if self.use_remote_server:
            if "rpc_client" not in _DISCO_SESSION:
                family = "AF_INET" if self.server_socket.startswith("127.0.0.1:") else "AF_UNIX"
                addr = (
                    ("127.0.0.1", int(self.server_socket.split(":")[1]))
                    if family == "AF_INET"
                    else self.server_socket
                )
                _DISCO_SESSION["rpc_client"] = Client(addr, family=family)
                print(
                    f"[disco-worker env={self.env_id}] Connected to central GPU server {self.server_socket} (0 MB worker PyTorch VRAM)",
                    flush=True,
                )
            self.rpc_client = _DISCO_SESSION["rpc_client"]
        else:
            base_ckpt = _resolve_path(
                self.agent_cfg.get("ckpt", "bench2drive/b2d_agent/weights/w4s_b2d_route_tp_ep14.ckpt"),
                cfg_dir,
            )
            disco_ckpt = _resolve_path(
                self.agent_cfg.get("disco_ckpt", "disco_rl/checkpoint/disco_103.npz"),
                cfg_dir,
            )
            vocab_npz = _resolve_path(
                self.agent_cfg.get("vocab_npz", "bench2drive/b2d_shapes.npz"),
                cfg_dir,
            )
            self.save_ckpt_path = _resolve_path(
                self.agent_cfg.get("save_ckpt", "bench2drive/runs/disco_rl/w4s_disco_latest.ckpt"),
                cfg_dir,
            )
            if "learner" not in _DISCO_SESSION:
                m_cfg = model_config.build_b2d_config(_DINO, ego_status_dim=11 + TARGET_DIM)
                init_ckpt = (
                    self.save_ckpt_path
                    if (self.agent_cfg.get("resume", False) and os.path.exists(self.save_ckpt_path))
                    else base_ckpt
                )
                disco_model = World4ScorerDiscoModel(m_cfg, base_ckpt_path=init_ckpt)
                learner = DiscoWorld4ScorerLearner.from_config(
                    self.agent_cfg,
                    model=disco_model,
                    disco_ckpt_path=disco_ckpt,
                    vocab_npz_path=vocab_npz,
                    device=self.dev,
                )
                buffer = CausalLookaheadRolloutBuffer(
                    unroll_length=self.unroll_length,
                    max_segments=int(self.agent_cfg.get("max_segments", 64)),
                    max_route_pts=self.max_route_pts,
                    env_id=self.env_id,
                )
                _DISCO_SESSION["model"] = disco_model
                _DISCO_SESSION["learner"] = learner
                _DISCO_SESSION["buffer"] = buffer
                print(
                    f"[disco-w4s] Initialized standalone session from {init_ckpt} "
                    f"(step={learner.step_count}, mode={self.mode})",
                    flush=True,
                )

            self.disco_model: World4ScorerDiscoModel = _DISCO_SESSION["model"]
            self.learner: DiscoWorld4ScorerLearner = _DISCO_SESSION["learner"]
            self.buffer: CausalLookaheadRolloutBuffer = _DISCO_SESSION["buffer"]

        self._ep_step_idx = 0
        self.episode_id = f"env{self.env_id}_{uuid.uuid4().hex[:12]}"
        self._ticks_since_replan = 0
        self._blocked_since_replan = False
        self._timeout_penalized: bool = False
        self._tick_limit_reached = False
        self._prev_pose: Optional[np.ndarray] = None
        self._last_live_pose: Optional[np.ndarray] = None
        self._last_live_actors: List[Dict[str, Any]] = []
        self._last_live_raw_pts: List[Tuple[float, float]] = []
        self._last_safe_ref_speed: float = FIXED_PROGRESS_REF_SPEED
        self._pending_step_record: Optional[Dict[str, Any]] = None
        self._accum_sub_controls: List[Tuple[float, float, float]] = []
        self._seen_event_counts: Dict[str, int] = {}
        self._last_route_completion_pct: float = 0.0
        self._route_Completed_awarded: bool = False
        self._route_scenario_ref: Any = None
        self.route_id = None

    def _get_carla_frame(self) -> int:
        try:
            from srunner.scenariomanager.timer import GameTime
            return int(GameTime.get_frame())
        except Exception:
            return int(self.tick)

    def set_route_scenario(self, scenario):
        # Explicit ownership from this evaluator, valid even after provider cleanup.
        self._route_scenario_ref = scenario
        self.route_id = getattr(getattr(scenario, "config", None), "name", None)
        self._stop_criterion = next(
            (c for c in scenario.get_criteria() if c.name == "RunningStopTest"), None
        )

    def _progress_blocked(self):
        stop = getattr(self, "_stop_criterion", None)
        return bool(
            (self.hero_actor.is_at_traffic_light()
             and self.hero_actor.get_traffic_light_state() == carla.TrafficLightState.Red)
            or (stop is not None and stop._target_stop_sign is not None and not stop._stop_completed)
        )

    def _read_official_criteria_delta(self) -> Dict[str, Any]:
        """Inspect official RouteScenario criteria events accumulated since the last decision step.
        - Uses singular COLLISION_VEHICLE and COLLISION_PEDESTRIAN (matching traffic_events.py)
          and compares by enum name so module aliasing can never cause a mismatch.
        - Tracks RouteCompletionTest's in-place `actual_value` / `route_completed` dict update.
        - Survives after `CarlaDataProvider.cleanup()` via cached `self._route_scenario_ref`.
        """
        delta: Dict[str, Any] = {
            "collision": False,
            "red_light": False,
            "stop_infraction": False,
            "off_road": False,
            "route_deviation": False,
            "blocked": False,
            "timeout": False,
            "yield_emergency": False,
            "route_completed": False,
            "route_completed_delta_pct": 0.0,
        }
        try:
            sc = self._route_scenario_ref
            if sc is None:
                return delta
            if (
                getattr(sc, "timeout_node", None) is not None
                and getattr(sc.timeout_node, "timeout", False)
                and not self._timeout_penalized
            ):
                delta["timeout"] = True
                self._timeout_penalized = True
            for node in sc.get_criteria():
                key = f"{getattr(node, 'name', '')}_{id(node)}"
                events = getattr(node, "events", [])

                # 1. Check in-place route completion progress (RouteCompletionTest updates actual_value in place)
                if type(node).__name__ == "RouteCompletionTest" or getattr(node, "name", "") == "RouteCompletionTest":
                    cur_pct = float(getattr(node, "actual_value", 0.0))
                    for ev in events:
                        d = ev.get_dict()
                        if isinstance(d, dict) and "route_completed" in d:
                            cur_pct = max(cur_pct, float(d["route_completed"]))
                    if cur_pct > self._last_route_completion_pct:
                        delta["route_completed_delta_pct"] = cur_pct - self._last_route_completion_pct
                        self._last_route_completion_pct = cur_pct
                    if (cur_pct >= 99.9 or getattr(node, "test_status", "") == "SUCCESS") and not self._route_Completed_awarded:
                        delta["route_completed"] = True
                        self._route_Completed_awarded = True
                    self._seen_event_counts[key] = len(events)
                    continue

                # 2. Check newly appended discrete infraction events
                prev_n = self._seen_event_counts.get(key, 0)
                if len(events) > prev_n:
                    for ev in events[prev_n:]:
                        et = ev.get_type()
                        et_name = getattr(et, "name", str(et))
                        if et_name in (
                            "COLLISION_STATIC",
                            "COLLISION_VEHICLE",
                            "COLLISION_PEDESTRIAN",
                        ):
                            delta["collision"] = True
                        elif et_name == "TRAFFIC_LIGHT_INFRACTION":
                            delta["red_light"] = True
                        elif et_name == "STOP_INFRACTION":
                            delta["stop_infraction"] = True
                        elif et_name in ("OUTSIDE_ROUTE_LANES_INFRACTION", "OUTSIDE_LANE_INFRACTION", "ON_SIDEWALK_INFRACTION"):
                            delta["off_road"] = True
                        elif et_name == "ROUTE_DEVIATION":
                            delta["route_deviation"] = True
                        elif et_name == "VEHICLE_BLOCKED":
                            delta["blocked"] = True
                        elif et_name == "SCENARIO_TIMEOUT":
                            delta["timeout"] = True
                            self._timeout_penalized = True
                        elif et_name == "YIELD_TO_EMERGENCY_VEHICLE":
                            delta["yield_emergency"] = True
                        elif et_name in ("ROUTE_COMPLETION", "ROUTE_COMPLETED"):
                            d = ev.get_dict()
                            pct = float(d.get("route_completed", 0.0)) if isinstance(d, dict) else 0.0
                            if pct >= 99.9 and not self._route_Completed_awarded:
                                delta["route_completed"] = True
                                self._route_Completed_awarded = True
                    self._seen_event_counts[key] = len(events)
        except Exception as e:
            raise RuntimeError(f"Cannot read criteria for {self.route_id}") from e
        return delta

    def _query_world_actors(self, ego_pose: np.ndarray, max_dist: float = 60.0) -> List[Dict[str, Any]]:
        world = CarlaDataProvider.get_world()
        if world is None or self.hero_actor is None:
            return []
        hero_id = self.hero_actor.id
        actors = world.get_actors()
        candidates = list(actors.filter("vehicle.*")) + list(actors.filter("walker.pedestrian.*"))
        candidates.extend(a for a in actors.filter("static.prop.*") if a.type_id in _STATIC_OBSTACLES)
        ego_z = float(self.hero_actor.get_location().z)
        dynamic, stationary = [], []
        for act in candidates:
            if act.id == hero_id or not act.is_alive:
                continue
            tf = act.get_transform()
            box = act.bounding_box
            if min(box.extent.x, box.extent.y) <= 0.:
                continue
            center = box.location
            tf.transform(center)
            ax, ay = float(center.x), -float(center.y)
            dist = math.hypot(ax - float(ego_pose[0]), ay - float(ego_pose[1]))
            # Scenarios park actors 200 m underground before their trigger.
            # Filter hidden actors and grade-separated traffic before 2D SAT.
            if dist > max_dist or abs(center.z - (ego_z + .75)) > 1.0 + box.extent.z + .08 * dist:
                continue
            static = act.type_id in _STATIC_OBSTACLES
            lower_bound = .1 if static else .4
            (stationary if static else dynamic).append({
                "id": int(act.id), "dist": dist, "static": static,
                "pose": np.array([ax, ay, -math.radians(tf.rotation.yaw + box.rotation.yaw)], dtype=np.float32),
                "hlen": max(float(box.extent.x), lower_bound),
                "hwid": max(float(box.extent.y), lower_bound),
            })
        # Reserve half the tensor for nearby moving traffic when many parked
        # cars or cones are present. Fill unused slots with the nearest actors.
        dynamic.sort(key=lambda r: r["dist"])
        rest = sorted(stationary + dynamic[12:], key=lambda r: r["dist"])
        records = dynamic[:12] + rest[:24 - min(12, len(dynamic))]
        return sorted(records, key=lambda r: r["dist"])

    def _query_drivable_patch(self, ego_pose: np.ndarray) -> Tuple[np.ndarray, bool]:
        """Project a validated map into the current ego frame."""
        if self.mode != "train":
            return np.zeros((DRIVE_NF, DRIVE_NL), dtype=np.uint8), False
        grid, x0, y0, res = self.town_rasters[(self.drivable_dir, self.town_name)]
        cx, cy, th = ego_pose
        c, s = math.cos(th), math.sin(th)
        wx = cx + c * _FG - s * _LG
        wy = -(cy + s * _FG + c * _LG)
        gi = np.floor((wy - y0) / res).astype(np.int32)
        gj = np.floor((wx - x0) / res).astype(np.int32)
        ok = (gi >= 0) & (gi < grid.shape[0]) & (gj >= 0) & (gj < grid.shape[1])
        patch = np.zeros((DRIVE_NF, DRIVE_NL), dtype=np.uint8)
        patch[ok] = grid[gi[ok], gj[ok]]
        return patch, True

    def _build_route_tensors(self, pts):
        route_pts = np.zeros((self.max_route_pts, 2), dtype=np.float32)
        route_mask = np.zeros((self.max_route_pts,), dtype=bool)
        if len(pts) > 0:
            arr = np.asarray(pts[: self.max_route_pts], dtype=np.float32)
            route_pts[: len(arr)] = arr
            route_mask[: len(arr)] = True

        return route_pts, route_mask

    def _replan(self, input_data: Dict[str, Any], timestamp: float, pose: np.ndarray):
        world_actors = self._last_live_actors
        raw_pts = self._last_live_raw_pts
        route_pts, route_mask = self._build_route_tensors(raw_pts)
        prev_plan_ego, has_prev = previous_plan_ego(pose, self.plan)
        prev_greedy_ego, _ = previous_plan_ego(pose, self.greedy_plan)
        official_events = self._read_official_criteria_delta()
        violation = bool(official_events["red_light"] or official_events["stop_infraction"])
        blocked = self._live_progress_blocked
        required_wait = self._blocked_since_replan and not violation
        prev_blocked = violation or self._blocked_since_replan
        self._blocked_since_replan = blocked

        has_prev_reward = self._prev_pose is not None
        prev_reward, diagnostics = 0.0, {}
        if has_prev_reward:
            prev_reward, _ = compute_multi_skill_driving_reward(
                prev_pose=self._prev_pose,
                cur_pose=pose,
                actors=world_actors,
                route_pts_ahead=raw_pts,
                sub_controls=self._accum_sub_controls,
                safe_ref_speed=self._last_safe_ref_speed,
                official_events=official_events,
                stop_required=required_wait, diagnostics=diagnostics,
            )
        self._accum_sub_controls.clear()

        v = self.hero_actor.get_velocity()
        a = self.hero_actor.get_acceleration()
        cmd = self._command(pose)
        ego_state = {
            "velocity": [v.x, -v.y],
            "heading": float(pose[2]),
            "acceleration": [a.x, -a.y],
            "command": cmd,
        }
        ego_vec = model_config.build_ego_status(
            ego_state, cmd, target_pt=self._route_tp(pose)
        )  # (13,)
        drivable_patch, drivable_valid = self._query_drivable_patch(pose)

        if self.use_remote_server:
            rgb_arrs = rgb_stack(input_data)
            self.rpc_client.send(
                {
                    "cmd": "step",
                    "env_id": self.env_id,
                    "episode_id": self.episode_id,
                    "mode": self.mode,
                    "route_id": self.route_id,
                    "town": self.town_name,
                    "rgb_images": rgb_arrs,
                    "ego_status": ego_vec.numpy(),
                    "pose": pose.astype(np.float32),
                    "route_pts": route_pts,
                    "route_mask": route_mask,
                    "progress_blocked": blocked,
                    "prev_blocked": prev_blocked,
                    "wait_waived": diagnostics.get("wait_waived", False),
                    "prev_greedy_ego": prev_greedy_ego,
                    "prev_plan_ego": prev_plan_ego,
                    "has_prev": has_prev,
                    "is_first_step": bool(self._ep_step_idx == 0),
                    "has_prev_reward": has_prev_reward,
                    "prev_reward": float(prev_reward),
                    "safety_event": safety_event(official_events),
                    "world_actors": world_actors,
                    "drivable_patch": drivable_patch,
                    "drivable_valid": drivable_valid,
                }
            )
            resp = self.rpc_client.recv()
            traj = np.asarray(resp["selected_traj"], dtype=np.float32)
            greedy_traj = np.asarray(resp["greedy_traj"], dtype=np.float32)
            self._last_safe_ref_speed = FIXED_PROGRESS_REF_SPEED
        else:
            if self.mode == "train" and self._pending_step_record is not None and has_prev_reward:
                self._pending_step_record["reward"] = np.float32(prev_reward)
                self._pending_step_record["is_terminal"] = False
                self._pending_step_record["progress_blocked"] |= prev_blocked
                self._pending_step_record["safety_event"] = safety_event(official_events)
                self._pending_step_record.update(diagnostics)
                n_new = self.buffer.push_step(self._pending_step_record)
                self._pending_step_record = None
                for idx in range(-n_new, 0):
                    self._trigger_online_learner_updates(idx)

            self.disco_model.eval()
            img_t = self._images_tensor(input_data)
            with torch.no_grad():
                scene_feats, front_dino = self.disco_model.extract_visual_cache(img_t)
                obs_t = {
                    "scene_features": scene_feats,
                    "ego_status": ego_vec.unsqueeze(0).to(self.dev),
                    "route_pts": torch.from_numpy(route_pts).unsqueeze(0).to(self.dev),
                    "route_mask": torch.from_numpy(route_mask).unsqueeze(0).to(self.dev),
                    "prev_plan_ego": torch.from_numpy(prev_plan_ego).unsqueeze(0).to(self.dev),
                    "has_prev": torch.tensor([has_prev], dtype=torch.bool, device=self.dev),
                }
                out = self.disco_model.forward_flat(
                    obs_t,
                    detach_traj=True,
                    diag_grad_self_attn=False,
                    temperature=self.explore_temp if self.mode == "train" else 1.0,
                    route_align_weight=self.route_align_weight,
                    inertial_weight=self.inertial_weight,
                )

            props = out["proposals"][0].float().cpu().numpy()
            logits_t = out["logits"][0].float()
            utility_np = out["total_utility"][0].float().cpu().numpy()
            self._last_safe_ref_speed = FIXED_PROGRESS_REF_SPEED

            if not (np.isfinite(props).all() and np.isfinite(utility_np).all()):
                raise RuntimeError(f"MODEL_OUTPUT_BUG: NaN at tick {self.tick}")

            if self.mode == "train":
                beh_logits_t = build_truncated_behaviour_logits(logits_t, self.explore_topk)
                probs = torch.softmax(beh_logits_t, dim=-1)
                bi = int(torch.multinomial(probs, 1).item())
                action_prob = float(probs[bi].item())
            else:
                beh_logits_t = logits_t
                bi = int(np.argmax(utility_np))
                action_prob = 1.0
            traj = props[bi]
            greedy_traj = props[int(np.argmax(utility_np))]

            if self.mode == "train":
                self._pending_step_record = {
                    "episode_id": self.episode_id,
                    "decision_frame": self._get_carla_frame(),
                    "pose": pose.astype(np.float32).copy(),
                    "scene_features": scene_feats[0].float().cpu().numpy(),
                    "front_dino": front_dino[0].float().cpu().numpy(),
                    "ego_status": ego_vec.numpy().copy(),
                    "route_pts": route_pts,
                    "route_mask": route_mask,
                    "progress_blocked": blocked,
                    "temperature": np.float32(self.explore_temp),
                    "prev_greedy_ego": prev_greedy_ego,
                    "prev_plan_ego": prev_plan_ego,
                    "has_prev": bool(has_prev),
                    "action": np.int64(bi),
                    "action_prob": np.float32(action_prob),
                    "executed_traj": props[bi].astype(np.float32).copy(),
                    "policy_version": int(self.learner.step_count),
                    "behaviour_logits": beh_logits_t.cpu().numpy(),
                    "reward": np.float32(0.0),
                    "is_terminal": False,
                    "is_first_step": bool(self._ep_step_idx == 0),
                    "is_valid_transition": True,
                    "world_actors": world_actors,
                    "drivable_patch": drivable_patch,
                    "drivable_valid": drivable_valid,
                }

        self.plan, self.plan_t0 = world_plan(pose, traj), timestamp
        self.greedy_plan = world_plan(pose, greedy_traj)
        self._prev_pose = pose.astype(np.float32).copy()
        self._ticks_since_replan = 0
        self._ep_step_idx += 1

    def _trigger_online_learner_updates(self, lead_index=-1):
        t0 = time.time()
        logs = {}
        eff_bs = min(self.batch_size, len(self.buffer))
        for r_idx in range(self.path_a_repeats):
            batch = self.buffer.sample_rollout_batch(eff_bs, self.learner.device, lead_index=lead_index)
            is_last_iter = r_idx == (self.path_a_repeats - 1)
            logs = self.learner.update_step(
                rollout_batch=batch,
                on_policy_batch=self.learner.latest_batch(batch),
                run_path_b=is_last_iter and (self.learner.step_count >= self.learner.warmup_steps),
                top_k_elite=self.explore_topk,
            )
            if r_idx == 0:
                logs["fresh"] = self.learner.window_metrics(batch)
            logs.update(route_id=self.route_id, town=self.town_name, repeat=r_idx)
            append_jsonl(self.agent_cfg.get("metrics_jsonl", self.save_ckpt_path + ".jsonl"),
                         dict(logs, kind="update", env_id=self.env_id, temperature=self.explore_temp))
        dt = time.time() - t0
        print(
            f"[disco-w4s update #{int(logs.get('step', 0))}] "
            f"pathA={logs.get('loss_path_a', 0.0):.4f} "
            f"disco={logs.get('loss_disco', 0.0):.4f} "
            f"out={logs.get('loss_out', 0.0):.4f} "
            f"fut={logs.get('loss_fut', 0.0):.4f} "
            f"q_cf={logs.get('loss_q_cf', 0.0):.4f} "
            f"pathB={logs.get('loss_path_b', 0.0):.4f} "
            f"trust={logs.get('loss_trust', 0.0):.4f} ({dt:.2f}s)",
            flush=True,
        )
        if int(logs.get("step", 0)) % self.save_every_updates == 0:
            self._atomic_save_checkpoint()

    def _read_route_manifest_summary(self) -> Dict[str, Any]:
        summary: Dict[str, Any] = {}
        r_xml = self.agent_cfg.get("routes_xml", "")
        if r_xml and os.path.exists(r_xml):
            h = hashlib.sha256()
            with open(r_xml, "rb") as f:
                h.update(f.read())
            summary["routes_xml"] = r_xml
            summary["routes_subset"] = self.agent_cfg.get("routes_subset", "-")
            summary["routes_sha256"] = h.hexdigest()
        man_path = os.path.join(_REPO, "leaderboard", "data", "bench2drive_rl_manifest.json")
        if os.path.exists(man_path):
            try:
                with open(man_path, "r") as f:
                    summary["manifest"] = json.load(f)
            except Exception:
                pass
        return summary

    def _atomic_save_checkpoint(self):
        os.makedirs(os.path.dirname(self.save_ckpt_path), exist_ok=True)
        payload = self.disco_model.export_checkpoint_payload(
            extra={
                "disco_step": self.learner.step_count,
                "replay_policy": "current_pool_recorded_action_rescore",
                "policy_config": dict(residual_cap=self.disco_model.residual_cap, route_align_weight=self.route_align_weight,
                                      inertial_weight=self.inertial_weight, max_route_pts=self.max_route_pts),
                "learner_state": self.learner.export_learner_state(),
                "route_manifest": self._read_route_manifest_summary(),
            }
        )
        tmp = self.save_ckpt_path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, self.save_ckpt_path)
        print(
            f"[disco-w4s] saved stateful checkpoint (step={self.learner.step_count}) -> {self.save_ckpt_path}",
            flush=True,
        )

    def run_step(self, input_data: Dict[str, Any], timestamp: float):
        pose = self._pose()
        self._last_live_pose = pose.astype(np.float32).copy()
        self._last_live_actors = self._query_world_actors(pose)
        self._last_live_raw_pts = self._route_ahead(pose, ROUTE_ALIGN_H)
        self._live_progress_blocked = self.mode == "train" and self._progress_blocked()
        self._blocked_since_replan |= self._live_progress_blocked
        if self.tick % REPLAN_TICKS == 0 or self.plan is None:
            self._replan(input_data, timestamp, pose)
        ctrl = self._track(timestamp, pose)
        self._accum_sub_controls.append((float(ctrl.steer), float(ctrl.throttle), float(ctrl.brake)))
        self._ticks_since_replan += 1
        self.tick += 1
        return ctrl

    def on_tick_limit(self):
        self._tick_limit_reached = True

    def _finish_training_episode(self):
        events = self._read_official_criteria_delta()
        if getattr(self, "_tick_limit_reached", False) and not self._timeout_penalized:
            events["timeout"] = True
        blocked = bool(self._blocked_since_replan or events["red_light"] or events["stop_infraction"])
        # The tree is ticked after apply_control, before the next physics
        # tick. A newly selected action has had no effect on this frame.
        boundary = self._ticks_since_replan <= 1
        diagnostics = {}
        if boundary:
            final_reward, _ = compute_official_event_reward_delta(events)
        else:
            final_reward, _ = compute_multi_skill_driving_reward(
                prev_pose=self._prev_pose,
                cur_pose=self._last_live_pose,
                actors=self._last_live_actors,
                route_pts_ahead=self._last_live_raw_pts,
                sub_controls=self._accum_sub_controls,
                safe_ref_speed=FIXED_PROGRESS_REF_SPEED,
                official_events=events, diagnostics=diagnostics,
                stop_required=(self._blocked_since_replan
                               and not (events["red_light"] or events["stop_infraction"])),
            )
        if self.use_remote_server:
            self.rpc_client.send({
                "cmd": "finish_episode", "env_id": self.env_id,
                "episode_id": self.episode_id, "attribute_to_prev": boundary,
                "final_reward": float(final_reward), "prev_blocked": blocked,
                "safety_event": safety_event(events),
                "wait_waived": diagnostics.get("wait_waived", False),
            })
            response = self.rpc_client.recv()
            if response["status"] != "ok":
                raise RuntimeError(f"Episode rejected: {response}")
            return

        n_new = 0
        if boundary:
            self.buffer.amend_last_step_terminal(final_reward, blocked, safety_event(events))
        elif self._pending_step_record is not None:
            rec = self._pending_step_record
            rec["reward"] = np.float32(final_reward)
            rec["progress_blocked"] |= blocked
            rec["safety_event"] = safety_event(events)
            rec.update(diagnostics)
            rec["is_terminal"] = True
            n_new = self.buffer.push_step(rec)
        self._pending_step_record = None
        n_new += self.buffer.finish_episode()
        for idx in range(-n_new, 0):
            self._trigger_online_learner_updates(idx)
        if n_new:
            self._atomic_save_checkpoint()

    def destroy(self):
        if getattr(self, "mode", None) == "train" and getattr(self, "_ep_step_idx", 0):
            self._finish_training_episode()
            self._ep_step_idx = 0
        self._route_scenario_ref = None
        self._stop_criterion = None
        self.greedy_plan = None
        super().destroy()
