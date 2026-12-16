#!/usr/bin/env python3
"""bench2drive/disco_w4s_learner.py

Dual-Pathway Meta-RL Learner, 8-Step (4.0s) Causal Lookahead Ring Buffer,
and Multi-Environment Stratified Buffer Pool (`MultiEnvCausalBufferPool`)
for closed-loop fine-tuning of World4Scorer with DiscoRL (Disco103) in CARLA Bench2Drive.
"""
from collections import deque
import copy
import math
import os
import threading
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from disco_rl import agent as disco_agent_lib
from disco_rl import types as disco_types
from disco_rl import utils as disco_utils
from disco_rl.update_rules import disco as disco_rule_lib
from disco_rl.value_fns import value_utils
from b2d_metric_labels import (
    label_candidates,
    DRIVE_NF,
    DRIVE_NL,
    EGO_HL,
    EGO_HW,
    _rect_overlap,
    _on_drivable,
)
from b2d_vocab import Vocab
import disco_dense as dense
import w4s_policy
from w4s_disco_model import World4ScorerDiscoModel, SUB_KEYS, build_truncated_behaviour_logits


# PyTorch 2.5 sdpa_kernel changes process-wide flags, including those of
# other threads. Guard only the affected dispatches. Backward, disk writes
# and all other training kernels may overlap actor inference.
ATTENTION_BACKEND_LOCK = threading.Lock()


def _wrap_angle_np(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def world_to_ego_pose_np(ref_pose: np.ndarray, target_pose: np.ndarray) -> np.ndarray:
    """Transform target_pose [x, y, yaw] in math world frame into ref_pose's ego frame."""
    dx = float(target_pose[0] - ref_pose[0])
    dy = float(target_pose[1] - ref_pose[1])
    th = float(ref_pose[2])
    c, s = math.cos(th), math.sin(th)
    ex = c * dx + s * dy
    ey = -s * dx + c * dy
    eyaw = _wrap_angle_np(float(target_pose[2]) - th)
    return np.array([ex, ey, eyaw], dtype=np.float32)


FIXED_PROGRESS_REF_SPEED = 6.0  # m/s (fixed environment-grounded progress normalization scale)


def compute_official_event_reward_delta(
    official_events: Optional[Dict[str, Any]],
) -> Tuple[float, bool]:
    """Convert official CARLA criteria events into calibrated reward deltas aligned with
    Bench2Drive's `PENALTY_VALUE_DICT` (statistics_manager.py).
    """
    if official_events is None:
        return 0.0, False
    r_event = 0.0
    has_collision = bool(official_events.get("collision", False))
    if has_collision:
        r_event -= 10.0
    if official_events.get("red_light", False):
        r_event -= 5.0
    if official_events.get("stop_infraction", False):
        r_event -= 2.0
    if official_events.get("off_road", False):
        r_event -= 1.0
    if official_events.get("timeout", False):
        r_event -= 5.0
    if official_events.get("yield_emergency", False):
        r_event -= 5.0
    if official_events.get("route_deviation", False) or official_events.get("blocked", False):
        r_event -= 10.0
    rc_delta = float(official_events.get("route_completed_delta_pct", 0.0))
    if rc_delta > 0.0:
        r_event += 0.1 * min(rc_delta, 100.0)
    if official_events.get("route_completed", False):
        r_event += 5.0
    return float(r_event), has_collision


def compute_multi_skill_driving_reward(
    prev_pose: np.ndarray,
    cur_pose: np.ndarray,
    actors: List[Dict[str, Any]],
    route_pts_ahead: List[Tuple[float, float]],
    sub_controls: List[Tuple[float, float, float]],
    safe_ref_speed: float = FIXED_PROGRESS_REF_SPEED,
    official_events: Optional[Dict[str, Any]] = None,
    stop_required: bool = False,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> Tuple[float, bool]:
    """Scale-calibrated, model-independent multi-environment driving reward across all 44 Bench2Drive skills.

    - Uses a FIXED reference speed (`FIXED_PROGRESS_REF_SPEED = 6.0 m/s`) rather than model-predicted
      candidate speeds, so identical driving outcomes ALWAYS yield identical progress rewards across
      policies and training updates (`safe_ref_speed` arg is retained only for API compatibility).
    - Both ego displacement and `route_pts_ahead` are evaluated in the SAME `cur_pose` ego frame.
    - The stationary progress term is zero during a confirmed red-light/stop-sign
      wait or behind an actor within 10 m, and -0.05 for unforced idling.
      Official infractions and other penalties are applied independently.
    - Incorporates all official CARLA criteria events (collisions, red lights, stop signs,
      off-road, scenario timeout, yield to emergency vehicle, route deviation, blocked,
      route completion percentage delta, and route completion bonus).
    """
    del safe_ref_speed  # Fixed scale guarantees policy-invariant reward calibration
    # 1. Express displacement vector (p_cur - p_prev) in `cur_pose` ego frame
    # to match `route_pts_ahead` (which is also in `cur_pose` ego frame).
    rel_prev_in_cur = world_to_ego_pose_np(cur_pose, prev_pose)
    dx_ego, dy_ego = -float(rel_prev_in_cur[0]), -float(rel_prev_in_cur[1])
    if len(route_pts_ahead) >= 2:
        rx = float(route_pts_ahead[min(3, len(route_pts_ahead) - 1)][0] - route_pts_ahead[0][0])
        ry = float(route_pts_ahead[min(3, len(route_pts_ahead) - 1)][1] - route_pts_ahead[0][1])
        rnorm = math.hypot(rx, ry)
        if rnorm > 1e-3:
            tx, ty = rx / rnorm, ry / rnorm
        else:
            tx, ty = 1.0, 0.0
    else:
        tx, ty = 1.0, 0.0

    route_disp = max(-1.0, min(dx_ego * tx + dy_ego * ty, 8.0))
    actual_speed = math.hypot(dx_ego, dy_ego) / 0.5

    # Check if an actor blocks the immediate 10 m forward corridor or collides
    corridor_blocked = False
    approx_collision = False
    for a in actors[:12]:
        rel = world_to_ego_pose_np(cur_pose, a["pose"])
        ax, ay = float(rel[0]), float(rel[1])
        if abs(ax) < (2.45 + float(a["hlen"]) * 0.85) and abs(ay) < (0.92 + float(a["hwid"]) * 0.85):
            approx_collision = True
        if not a.get("static", False) and 0.0 < ax < 10.0 and abs(ay) < (1.1 + float(a["hwid"])):
            corridor_blocked = True

    # 2. Fixed-scale progress reward: strictly <= 0 when stationary
    stationary = route_disp <= 0.05 and actual_speed < 0.25
    if diagnostics is not None:
        diagnostics["wait_waived"] = bool(stationary and stop_required and not corridor_blocked)
    if stationary:
        r_prog = 0.0 if corridor_blocked or stop_required else -0.05
    else:
        norm_prog = max(-0.5, min(route_disp / (FIXED_PROGRESS_REF_SPEED * 0.5), 1.25))
        r_prog = 1.0 * norm_prog

    # 3. Non-positive route lateral deviation penalty (0.0 when within 1.0 m of centerline)
    lat_dev = abs(float(route_pts_ahead[0][1])) if len(route_pts_ahead) > 0 else 0.0
    r_route = -0.25 * min(max(0.0, lat_dev - 1.0), 4.0)

    # 4. Control smoothness penalty over 10 physics ticks
    if len(sub_controls) >= 2:
        steers = [u[0] for u in sub_controls]
        d_steer = float(np.mean(np.square(np.diff(steers))))
    else:
        d_steer = 0.0
    r_smooth = -0.4 * d_steer

    # 5. Official CARLA criteria events (with geometric collision fallback when official_events is None)
    r_event, off_collision = compute_official_event_reward_delta(official_events)
    # One contact may overlap several consecutive decisions. Once CARLA
    # criteria are bound, their new events are the only source of penalties.
    geometric_fallback = official_events is None and approx_collision
    has_collision = off_collision or geometric_fallback
    r_safety = -10.0 if geometric_fallback else 0.0
    return float(r_prog + r_route + r_smooth + r_event + r_safety), has_collision


def _pack_segments_to_batch(
    chosen_segments: List[List[Dict[str, Any]]],
    unroll_length: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Pack B segments of length T+1 into Time-major [T+1, B, ...] / [T, B, ...] tensors."""
    T = int(unroll_length)

    def _stack_obs(key: str, dtype=torch.float32) -> torch.Tensor:
        arr = np.stack([[step[key] for step in seg] for seg in chosen_segments], axis=1)
        return torch.as_tensor(arr, device=device, dtype=dtype)

    observations = {
        "scene_features": _stack_obs("scene_features", torch.float32),  # [T+1, B, 64, 256]
        "ego_status": _stack_obs("ego_status", torch.float32),          # [T+1, B, 13]
        "route_pts": _stack_obs("route_pts", torch.float32),            # [T+1, B, M_r, 2]
        "route_mask": _stack_obs("route_mask", torch.bool),             # [T+1, B, M_r]
        "prev_plan_ego": _stack_obs("prev_plan_ego", torch.float32),    # [T+1, B, 7, 3]
        "has_prev": _stack_obs("has_prev", torch.bool),                 # [T+1, B]
    }

    actions = _stack_obs("action", torch.long)                          # [T+1, B]
    beh_logits = _stack_obs("behaviour_logits", torch.float32)          # [T+1, B, 64]
    exec_trajs = _stack_obs("executed_traj", torch.float32)             # [T+1, B, 8, 3]
    rewards = _stack_obs("reward", torch.float32)[:T]                   # [T, B]
    is_terminal = _stack_obs("is_terminal", torch.bool)[:T]             # [T, B]
    is_first_step = _stack_obs("is_first_step", torch.bool)[:T]         # [T, B]
    valid_transition = _stack_obs("is_valid_transition", torch.bool)[:T]  # [T, B]

    return {
        "observations": observations,
        "actions": actions,
        "executed_trajs": exec_trajs,
        "rewards": rewards,
        "is_terminal": is_terminal,
        "is_first_step": is_first_step,
        "valid_transition": valid_transition,
        "behaviour_agent_out": {"logits": beh_logits},
        "realized_ego_traj": _stack_obs("realized_ego_traj", torch.float32)[:T],
        "future_dino_emb": _stack_obs("future_dino_emb", torch.float32)[:T],
        "future_dino_valid": _stack_obs("future_dino_valid", torch.float32)[:T],
        "reactive_boxes": _stack_obs("reactive_boxes", torch.float32)[:T],
        "reactive_bmask": _stack_obs("reactive_bmask", torch.bool)[:T],
        "reactive_step_mask": _stack_obs("reactive_step_mask", torch.bool)[:T],
        "temperature": _stack_obs("temperature"),
        "policy_version": _stack_obs("policy_version", torch.long),
        "prev_greedy_ego": _stack_obs("prev_greedy_ego"),
        "progress_valid": _stack_obs("progress_valid", torch.bool)[:T],
        "stop_in_window": _stack_obs("stop_in_window", torch.bool)[:T],
        "event_ahead": _stack_obs("event_ahead", torch.bool)[:T],
        "wait_waived": _stack_obs("wait_waived", torch.bool)[:T],
        "drivable_patch": _stack_obs("drivable_patch", torch.uint8)[:T],
        "drivable_valid": _stack_obs("drivable_valid", torch.bool)[:T],
    }


class CausalLookaheadRolloutBuffer:
    """8-step (4.0s at 2Hz) causal lookahead buffer for a single CARLA environment stream.

    Guarantees that EVERY terminal transition step and final penalty enters `rewards[:T]`
    and `is_terminal[:T]` with `is_valid_transition = True`, regardless of episode length
    (even for short episodes L < T or remainder lengths like L = 16, 17, 24, 25, 33).
    """

    def __init__(
        self,
        unroll_length: int = 16,
        max_segments: int = 64,
        max_route_pts: int = 32,
        max_actors: int = 24,
        horizon_steps: int = 8,
        future_emb_step: int = 4,
        env_id: int = 0,
    ):
        self.unroll_length = int(unroll_length)
        if self.unroll_length < 1:
            raise ValueError("unroll_length must be positive")
        self.max_segments = int(max_segments)
        # A final push plus the lookahead flush can emit several windows.
        if self.max_segments < 1 + (horizon_steps + self.unroll_length) // self.unroll_length:
            raise ValueError("Replay capacity must cover the windows emitted by a single terminal flush")
        self.max_route_pts = int(max_route_pts)
        self.max_actors = int(max_actors)
        self.horizon_steps = int(horizon_steps)     # 8 steps = 4.0s at 2Hz
        self.future_emb_step = int(future_emb_step) # 4 steps = 2.0s at 2Hz
        self.env_id = int(env_id)

        self.staging: List[Dict[str, Any]] = []
        self.committed_episode: List[Dict[str, Any]] = []
        self._next_win_start: int = 0
        self._last_covered_transition_idx: int = -1
        self.segments: deque = deque(maxlen=self.max_segments)
        self.priorities: deque = deque(maxlen=self.max_segments)

    def reset_incomplete_episode(self) -> None:
        """Discard unfinished staging/committed buffers cleanly on abnormal disconnect or
        unexpected episode boundary so two different routes can NEVER be stitched into one
        future trajectory or actor lookahead window.
        """
        self.staging.clear()
        self.committed_episode.clear()
        self._next_win_start = 0
        self._last_covered_transition_idx = -1

    def amend_last_step_terminal(self, delta_reward: float, progress_blocked: bool = False,
                                 safety_event: bool = False) -> bool:
        """Attribute a boundary event to the last action that actually ran."""
        records = self.staging or self.committed_episode
        if not records:  # Episode ended before the first action took effect.
            return False
        rec = records[-1]
        rec["reward"] = np.float32(float(rec["reward"]) + float(delta_reward))
        rec["is_terminal"] = True
        rec["progress_blocked"] = progress_blocked or rec.get("progress_blocked", False)
        rec["safety_event"] = safety_event or rec.get("safety_event", False)
        return True

    def push_step(self, step_record: Dict[str, Any]) -> int:
        # Structural invariant: a new episode's first step can NEVER append onto an unclosed episode.
        if bool(step_record.get("is_first_step", False)) and (
            len(self.staging) > 0 or len(self.committed_episode) > 0
        ):
            self.reset_incomplete_episode()
        self.staging.append(step_record)
        n_newly_segments = 0
        while len(self.staging) > self.horizon_steps:
            ready_step = self._finalize_staged_step(0)
            self.committed_episode.append(ready_step)
            self.staging.pop(0)
            n_newly_segments += self._try_emit_sliding_segments()
        return n_newly_segments

    def finish_episode(self, terminal_bootstrap_obs: Optional[Dict[str, Any]] = None) -> int:
        """Flush all remaining staged steps at episode end, append a bootstrap step after
        the final executed step so the terminal step is never stranded at index T, and
        emit a tail-aligned (or padded) segment covering the terminal transition.
        """
        n_newly_segments = 0
        if len(self.staging) == 0 and len(self.committed_episode) == 0:
            return 0

        while len(self.staging) > 0:
            if len(self.staging) == 1:
                self.staging[0]["is_terminal"] = True
            ready_step = self._finalize_staged_step(0)
            self.committed_episode.append(ready_step)
            self.staging.pop(0)

        if len(self.committed_episode) > 0:
            # Ensure the last real executed step is marked terminal
            self.committed_episode[-1]["is_terminal"] = True
            last_real_idx = len(self.committed_episode) - 1

            # Append a post-terminal bootstrap observation step so last_real_idx sits in [0..T-1]
            boot_step = copy.deepcopy(terminal_bootstrap_obs or self.committed_episode[-1])
            boot_step["reward"] = np.float32(0.0)
            boot_step["is_terminal"] = False
            boot_step["is_first_step"] = False
            boot_step["is_valid_transition"] = False
            self.committed_episode.append(boot_step)

            # First emit any standard sliding windows
            n_newly_segments += self._try_emit_sliding_segments()

            # If the terminal transition `last_real_idx` was not covered in the [0..T-1] transition
            # portion of an emitted segment, emit a tail-aligned (or padded) segment now!
            if self._last_covered_transition_idx < last_real_idx:
                need = self.unroll_length + 1
                total_len = len(self.committed_episode)
                if total_len >= need:
                    tail_seg = [copy.deepcopy(s) for s in self.committed_episode[-need:]]
                    # Mask out prefix transitions that were already trained on in an earlier window
                    start_idx = total_len - need
                    for local_t in range(self.unroll_length):
                        global_t = start_idx + local_t
                        if global_t <= self._last_covered_transition_idx:
                            tail_seg[local_t]["is_valid_transition"] = False
                    self._append_segment(tail_seg)
                    self._last_covered_transition_idx = last_real_idx
                    n_newly_segments += 1
                else:
                    # Short episode (total_len < T + 1): pad suffix with masked bootstrap steps
                    pad_count = need - total_len
                    padded_seg = [copy.deepcopy(s) for s in self.committed_episode]
                    for _ in range(pad_count):
                        p_step = copy.deepcopy(boot_step)
                        p_step["is_valid_transition"] = False
                        p_step["future_dino_valid"] = np.float32(0.0)
                        p_step["drivable_valid"] = False
                        padded_seg.append(p_step)
                    self._append_segment(padded_seg)
                    self._last_covered_transition_idx = last_real_idx
                    n_newly_segments += 1

        self.committed_episode.clear()
        self._next_win_start = 0
        self._last_covered_transition_idx = -1
        return n_newly_segments

    def _finalize_staged_step(self, idx: int) -> Dict[str, Any]:
        base = self.staging[idx]
        ref_pose = base["pose"]
        avail = len(self.staging) - 1 - idx

        # 1. Realized ego trajectory (8, 3) & observed step mask (8,)
        realized_traj = np.zeros((self.horizon_steps, 3), dtype=np.float32)
        reactive_step_mask = np.zeros((self.horizon_steps,), dtype=bool)
        last_ego_pose = np.zeros(3, dtype=np.float32)
        last_delta = np.zeros(3, dtype=np.float32)
        for k in range(1, self.horizon_steps + 1):
            if k <= avail:
                ego_k = world_to_ego_pose_np(ref_pose, self.staging[idx + k]["pose"])
                if k == 1:
                    last_delta = ego_k.copy()
                else:
                    last_delta = ego_k - last_ego_pose
                    last_delta[2] = _wrap_angle_np(float(last_delta[2]))
                last_ego_pose = ego_k
                reactive_step_mask[k - 1] = True
            else:
                last_ego_pose = last_ego_pose + last_delta
                last_ego_pose[2] = _wrap_angle_np(float(last_ego_pose[2]))
            realized_traj[k - 1] = last_ego_pose

        # 2. +2.0s (t + 4) future DINOv2 front-camera embedding (384,)
        if self.future_emb_step <= avail:
            fut_dino = self.staging[idx + self.future_emb_step]["front_dino"].copy()
            fut_valid = 1.0
        else:
            fut_dino = np.zeros(384, dtype=np.float32)
            fut_valid = 0.0

        # 3. 4.0s (steps 0..8) reactive surrounding actor boxes (9, 24, 5).
        # Collect actors across ALL observed horizon frames k = 0..min(avail, horizon_steps)
        # (not just k=0!) so pedestrians/vehicles that appear or enter range at k >= 1
        # are ALWAYS assigned slots and never mislabeled as safe.
        boxes = np.zeros((self.horizon_steps + 1, self.max_actors, 5), dtype=np.float32)
        bmask = np.zeros((self.horizon_steps + 1, self.max_actors), dtype=bool)
        max_obs_k = min(avail, self.horizon_steps)
        actor_min_dist: Dict[int, float] = {}
        obs_maps: List[Dict[int, Dict[str, Any]]] = []
        for k in range(0, max_obs_k + 1):
            step_map: Dict[int, Dict[str, Any]] = {}
            for a in self.staging[idx + k].get("world_actors", []):
                aid = int(a["id"])
                step_map[aid] = a
                rel_p = world_to_ego_pose_np(ref_pose, a["pose"])
                d_ref = math.hypot(float(rel_p[0]), float(rel_p[1]))
                prev_d = actor_min_dist.get(aid)
                if prev_d is None or d_ref < prev_d:
                    actor_min_dist[aid] = d_ref
            obs_maps.append(step_map)

        actor_ids = [
            aid for aid, _ in sorted(actor_min_dist.items(), key=lambda kv: (kv[1], kv[0]))[: self.max_actors]
        ]

        for k in range(0, self.horizon_steps + 1):
            if k <= max_obs_k:
                step_actors_by_id = obs_maps[k]
                for ai, aid in enumerate(actor_ids):
                    act = step_actors_by_id.get(aid)
                    if act is not None:
                        rel_pose = world_to_ego_pose_np(ref_pose, act["pose"])
                        boxes[k, ai, :3] = rel_pose
                        boxes[k, ai, 3] = float(act["hlen"])
                        boxes[k, ai, 4] = float(act["hwid"])
                        bmask[k, ai] = True
            else:
                if k >= 2:
                    for ai in range(len(actor_ids)):
                        if bmask[k - 1, ai] and bmask[k - 2, ai]:
                            dxy = boxes[k - 1, ai, :2] - boxes[k - 2, ai, :2]
                            boxes[k, ai, :2] = boxes[k - 1, ai, :2] + dxy
                            boxes[k, ai, 2:] = boxes[k - 1, ai, 2:]
                            bmask[k, ai] = True
                        elif bmask[k - 1, ai]:
                            boxes[k, ai] = boxes[k - 1, ai]
                            bmask[k, ai] = True

        out = dict(base)
        out["realized_ego_traj"] = realized_traj
        out["wait_waived"] = bool(base.get("wait_waived", False))
        # Executed motion is only a proxy. Never extrapolate progress beyond the
        # episode, learn it across stop obligations, or rank a stationary queue by distance.
        out["stop_in_window"] = any(
            s.get("progress_blocked", False) for s in self.staging[idx:idx + self.horizon_steps + 1]
        )
        out["progress_valid"] = bool(
            reactive_step_mask.all()
            and np.linalg.norm(realized_traj[-1, :2]) > 5.0
            and not out["stop_in_window"]
        )
        out["reactive_step_mask"] = reactive_step_mask
        out["future_dino_emb"] = fut_dino
        out["future_dino_valid"] = np.float32(fut_valid)
        out["reactive_boxes"] = boxes
        out["reactive_bmask"] = bmask
        out["is_valid_transition"] = bool(base.get("is_valid_transition", True))
        out["drivable_valid"] = bool(base.get("drivable_valid", True))
        if "executed_traj" not in out:
            out["executed_traj"] = np.zeros((self.horizon_steps, 3), dtype=np.float32)
        out["env_id"] = self.env_id
        dense.annotate_step(out, self.staging[idx:idx + dense.HORIZON])
        return out

    def _compute_segment_priority(self, seg: List[Dict[str, Any]]) -> float:
        has_term = any(
            bool(s.get("is_terminal", False)) and bool(s.get("is_valid_transition", True))
            for s in seg[:-1]
        )
        mean_actors = float(np.mean([len(s.get("world_actors", [])) for s in seg]))
        prio = 1.0 + 0.15 * min(mean_actors, 10.0)
        if has_term:
            prio += 2.0
        return prio

    def _append_segment(self, seg: List[Dict[str, Any]]) -> None:
        # Draw identity for diagnostics, independent of Python/NumPy training RNG.
        seg[0]["window_id"] = uuid.uuid4().hex[:16]
        self.segments.append(seg)
        self.priorities.append(self._compute_segment_priority(seg))

    def _try_emit_sliding_segments(self) -> int:
        need = self.unroll_length + 1
        # Keep t+T for bootstrapping. Every physical transition belongs to one
        # training window, including a partially masked tail in finish_episode.
        stride = self.unroll_length
        emitted = 0
        while self._next_win_start + need <= len(self.committed_episode):
            win = [
                copy.deepcopy(s)
                for s in self.committed_episode[self._next_win_start : self._next_win_start + need]
            ]
            self._append_segment(win)
            # Transitions covered in this window are indices [_next_win_start .. _next_win_start + T - 1]
            self._last_covered_transition_idx = max(
                self._last_covered_transition_idx,
                self._next_win_start + self.unroll_length - 1,
            )
            self._next_win_start += stride
            emitted += 1
        return emitted

    def __len__(self) -> int:
        return len(self.segments)

    def sample_rollout_batch(
        self, batch_size: int, device: torch.device, latest_only: bool = False, lead_index: int = -1,
    ) -> Dict[str, Any]:
        if not self.segments or batch_size < 1:
            raise ValueError("Cannot sample an empty batch")
        chosen = [self.segments[lead_index]]
        if not latest_only and batch_size > 1 and len(self.segments) > 1:
            pool = list(range(len(self.segments)))
            pool.remove(lead_index % len(self.segments))
            prios = np.array([self.priorities[i] for i in pool], dtype=np.float64)
            extra = np.random.choice(pool, size=min(batch_size - 1, len(pool)),
                                     replace=False, p=prios / prios.sum())
            chosen.extend(self.segments[i] for i in extra)
        return _pack_segments_to_batch(chosen, self.unroll_length, device)


class MultiEnvCausalBufferPool:
    """Multi-environment rollout buffer pool for parallel CARLA servers."""

    def __init__(
        self,
        num_envs: int = 4,
        unroll_length: int = 16,
        max_segments_per_env: int = 32,
        max_route_pts: int = 32,
    ):
        self.num_envs = int(num_envs)
        self.unroll_length = int(unroll_length)
        self.max_segments_per_env = int(max_segments_per_env)
        self.max_route_pts = int(max_route_pts)
        self.env_buffers: Dict[int, CausalLookaheadRolloutBuffer] = {}
        self.last_updated_env_id: int = 0

    def get_env_buffer(self, env_id: int) -> CausalLookaheadRolloutBuffer:
        env_id = int(env_id)
        if env_id not in self.env_buffers:
            self.env_buffers[env_id] = CausalLookaheadRolloutBuffer(
                unroll_length=self.unroll_length,
                max_segments=self.max_segments_per_env,
                max_route_pts=self.max_route_pts,
                env_id=env_id,
            )
        return self.env_buffers[env_id]

    def push_step(self, env_id: int, step_record: Dict[str, Any]) -> int:
        buf = self.get_env_buffer(env_id)
        n_new = buf.push_step(step_record)
        if n_new > 0:
            self.last_updated_env_id = int(env_id)
        return n_new

    def finish_episode(
        self, env_id: int, terminal_bootstrap_obs: Optional[Dict[str, Any]] = None
    ) -> int:
        buf = self.get_env_buffer(env_id)
        n_new = buf.finish_episode(terminal_bootstrap_obs=terminal_bootstrap_obs)
        if n_new > 0:
            self.last_updated_env_id = int(env_id)
        return n_new

    def reset_incomplete_episode(self, env_id: int) -> None:
        buf = self.get_env_buffer(env_id)
        buf.reset_incomplete_episode()

    def amend_last_step_terminal(
        self, env_id: int, delta_reward: float, progress_blocked: bool = False, safety_event: bool = False
    ) -> bool:
        buf = self.get_env_buffer(env_id)
        return buf.amend_last_step_terminal(delta_reward, progress_blocked, safety_event)

    def total_segments(self) -> int:
        return sum(len(b) for b in self.env_buffers.values())

    def active_env_ids(self) -> List[int]:
        return [eid for eid, b in sorted(self.env_buffers.items()) if len(b) > 0]

    def choose_segments(self, batch_size: int, lead_env=None, lead_index=-1, min_policy_version=None):
        """Select immutable window references under the pool lock. Pack on the trainer."""
        active = self.active_env_ids()
        if not active:
            raise ValueError("No segments available")
        if lead_env is None:
            lead_env = self.last_updated_env_id if self.last_updated_env_id in active else active[-1]
        buf = self.env_buffers[lead_env]
        chosen = [buf.segments[lead_index]]
        available = {e: list(range(len(self.env_buffers[e]))) for e in active}
        available[lead_env].remove(lead_index % len(buf))
        cycle = [e for e in active if e != lead_env] + [lead_env]
        if min_policy_version is not None:
            # A finished worker can leave a full ring behind for hours.
            # The fresh window is mandatory. Bound age only for replay draws.
            for eid in active:
                segments = self.env_buffers[eid].segments
                available[eid] = [i for i in available[eid]
                                  if segments[i][0].get("policy_version", 0) >= min_policy_version]
        count = min(batch_size, 1 + sum(map(len, available.values())))
        while len(chosen) < count:
            for eid in cycle:
                ids = available[eid]
                if not ids:
                    continue
                ebuf = self.env_buffers[eid]
                prios = np.array([ebuf.priorities[i] for i in ids], dtype=np.float64)
                idx = int(np.random.choice(ids, p=prios / prios.sum()))
                ids.remove(idx)
                chosen.append(ebuf.segments[idx])
                if len(chosen) == count:
                    break
        return chosen

    def sample_stratified_batch(
        self, batch_size: int, device: torch.device
    ) -> Dict[str, Any]:
        return _pack_segments_to_batch(self.choose_segments(batch_size), self.unroll_length, device)


class ClippedAdamW(torch.optim.AdamW):
    """AdamW combined with DiscoRL element-wise update clipping [-lr*max_abs_update, lr*max_abs_update]."""

    def __init__(
        self,
        params,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        max_abs_update: float = 1.0,
    ):
        super().__init__(params, lr=lr, weight_decay=weight_decay)
        self.max_abs_update = max_abs_update

    @torch.no_grad()
    def step(self, closure=None):
        old_data = {
            p: p.data.clone()
            for group in self.param_groups
            for p in group["params"]
            if p.grad is not None
        }
        loss = super().step(closure)
        if self.max_abs_update is not None:
            for group in self.param_groups:
                max_delta = float(group["lr"]) * float(self.max_abs_update)
                for p in group["params"]:
                    if p in old_data:
                        delta = (p.data - old_data[p]).clamp(-max_delta, max_delta)
                        p.data.copy_(old_data[p] + delta)
        return loss


def bounded_q_bonus(expected_q: torch.Tensor) -> torch.Tensor:
    q = expected_q.float()
    scale = q.detach().std(dim=-1, unbiased=False, keepdim=True).clamp_min(1.0)
    return torch.tanh((q - q.detach().mean(dim=-1, keepdim=True)) / scale)


class DiscoWorld4ScorerLearner:
    """Dual-Pathway Learner fusing Disco103 Meta-Network with World4Scorer (24GB VRAM optimized)."""

    def __init__(
        self,
        model: World4ScorerDiscoModel,
        disco_ckpt_path: str,
        vocab_npz_path: str,
        device: str = "cuda",
        warmup_steps: int = 200,
        lr_scorer: float = 5e-5,
        lr_disco_heads: float = 3e-4,
        lr_generator: float = 1e-5,
        use_bf16: bool = True,
        path_b_max_bs: int = 1,
        route_align_weight: float = 4.0,
        inertial_weight: float = 0.0,
        explore_topk: int = 8,
        path_b_q_weight: float = 0.05,
        path_b_inertial_weight: float = 0.5,
        residual_cap: Optional[float] = None,
        reference_ckpt: Optional[str] = None,
        reference_kl_weight: float = 0.0,
        reference_scorer_weight: float = 0.0,
        dense_config: Optional[Dict[str, Any]] = None,
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        if residual_cap is not None:
            if model._loaded_learner_state is not None and residual_cap != model.residual_cap:
                raise ValueError("Cannot change residual_cap while restoring the learner")
            model.residual_cap = float(residual_cap)
        self.reference_kl_weight = float(reference_kl_weight)
        self.reference_scorer_weight = float(reference_scorer_weight)
        self.reference = None
        if self.reference_kl_weight or self.reference_scorer_weight:
            if not reference_ckpt:
                raise ValueError("A reference scorer requires the original pretraining checkpoint")
            # Reload the same pretraining anchor even when the learner resumes.
            # No additional image encoder, generator, optimizer or RPC payload.
            raw = torch.load(reference_ckpt, map_location="cpu", weights_only=False)
            state = raw.get("state_dict", raw)
            self.reference = torch.nn.ModuleDict()
            for key in ("pos_embed", "future_predictor", "scorer"):
                module = copy.deepcopy(getattr(model.w4s, key)).eval().requires_grad_(False)
                prefix = key + "."
                module.load_state_dict({k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)})
                self.reference[key] = module
            del raw, state
        loaded_state = self.model._loaded_learner_state
        self.model._loaded_learner_state = None
        self.target_model = copy.deepcopy(self.model).to(self.device).eval().requires_grad_(False)
        self.vocab = Vocab(vocab_npz_path)
        self.warmup_steps = int(warmup_steps)
        self.use_bf16 = bool(use_bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.path_b_max_bs = max(1, int(path_b_max_bs))
        self.route_align_weight = float(route_align_weight)
        self.inertial_weight = float(inertial_weight)
        self.explore_topk = int(explore_topk)
        self.path_b_q_weight = float(path_b_q_weight)
        self.path_b_inertial_weight = float(path_b_inertial_weight)
        if not 1 <= self.explore_topk <= self.model.cfg.proposal_num:
            raise ValueError("explore_topk must be within the candidate set")
        self.step_count = 0
        self.dense_config = dict(dense_config or {})
        self.dense_enabled = False
        self.bank = dense.InteractionBank(per_class=self.dense_config.get("per_class", 4),
                                          seed=self.dense_config.get("seed", 42))

        # 1. Load Disco103 Meta-Network (frozen meta-weights)
        settings = disco_agent_lib.get_settings_disco()
        self.hyper_params = settings.hyper_params.to_dict()
        self.hyper_params["aux_policy_cost"] = 0.05
        self.update_rule = disco_rule_lib.DiscoUpdateRule(**settings.update_rule)
        self.meta_params, _ = self.update_rule.load_checkpoint(disco_ckpt_path, device=self.device)
        for p in self.update_rule.meta_net.parameters():
            p.requires_grad_(False)
        self.update_rule.meta_net.eval()

        self.meta_state = dict(
            rnn_state=disco_utils.to_tensor(self.update_rule.meta_net.initial_state(), self.device),
            adv_ema_state=disco_utils.to_tensor(self.update_rule._adv_ema.init_state(), self.device),
            td_ema_state=disco_utils.to_tensor(self.update_rule._td_ema.init_state(), self.device),
        )

        # 2. Disjoint Parameter Groups:
        # Exclude `hist_encoding` from `gen_params` so Path B cannot alter ego_token entering Scorer.
        self.gen_params = (
            list(self.model.w4s.init_feature.parameters())
            + list(self.model.w4s.trajectory_decoder.parameters())
            + list(self.model.w4s.traj_head.parameters())
        )
        self.scorer_wm_params = (
            list(self.model.w4s.pos_embed.parameters())
            + list(self.model.w4s.future_predictor.parameters())
            + list(self.model.w4s.scorer.parameters())
        )
        self.disco_head_params = (
            list(self.model.delta_rl_head.parameters())
            + list(self.model.disco_y_head.parameters())
            + list(self.model.disco_z_head.parameters())
            + list(self.model.disco_q_head.parameters())
            + list(self.model.disco_aux_pi_head.parameters())
        )

        self.opt_path_a = ClippedAdamW(
            [
                {"params": self.scorer_wm_params, "lr": lr_scorer},
                {"params": self.disco_head_params, "lr": lr_disco_heads},
            ],
            weight_decay=1e-4,
            max_abs_update=1.0,
        )
        self.opt_path_b = ClippedAdamW(
            [{"params": self.gen_params, "lr": lr_generator}],
            weight_decay=1e-4,
            max_abs_update=0.5,
        )

        # 3. If model loaded a checkpoint with saved learner_state, restore full training state
        if loaded_state is not None:
            self.load_learner_state(loaded_state)

    @classmethod
    def from_config(cls, cfg, **kwargs):
        return cls(**kwargs,
                   warmup_steps=int(cfg.get("warmup_steps", 200)),
                   lr_scorer=float(cfg.get("lr_scorer", 5e-5)),
                   lr_disco_heads=float(cfg.get("lr_disco_heads", 3e-4)),
                   lr_generator=float(cfg.get("lr_generator", 1e-5)),
                   path_b_max_bs=int(cfg.get("path_b_max_bs", 1)),
                   route_align_weight=float(cfg.get("route_align_weight", 4.0)),
                   inertial_weight=float(cfg.get("inertial_weight", 0.0)),
                   explore_topk=int(cfg.get("explore_topk", 8)),
                   path_b_q_weight=float(cfg.get("path_b_q_weight", 0.05)),
                   path_b_inertial_weight=float(cfg.get("path_b_inertial_weight", 0.5)),
                   residual_cap=cfg.get("residual_cap"),
                   reference_ckpt=cfg.get("ckpt"),
                   reference_kl_weight=float(cfg.get("reference_kl_weight", 0.0)),
                   reference_scorer_weight=float(cfg.get("reference_scorer_weight", 0.0)),
                   dense_config=cfg.get("dense"))

    def begin_epoch(self, epoch):
        start = int(self.dense_config.get("start_epoch", 0))
        self.dense_enabled = start > 0 and int(epoch) >= start
        if self.dense_enabled and (self.reference is None or self.model.residual_cap <= 0):
            raise ValueError("Dense training needs a frozen reference scorer and positive residual cap")
        self.model.joint_residual_gradient = self.dense_enabled
        return self.dense_enabled

    def _replay_policy(self, model, batch, proposal_pool=None):
        # Collection uses eval-mode fp32. Keep identical dropout and numerical
        # settings for policy probabilities even when auxiliary losses use AMP.
        model.eval()
        with torch.autocast(self.device.type, enabled=False):
            return model.unroll(
                batch["observations"], detach_traj=True,
                temperature=batch["temperature"],
                route_align_weight=self.route_align_weight, inertial_weight=self.inertial_weight,
                executed_actions=batch["actions"], executed_trajs=batch["executed_trajs"],
                proposal_pool=proposal_pool,
            )

    def export_learner_state(self) -> Dict[str, Any]:
        """Serialize full learner state (step_count, optimizers, target_model, Disco103 meta_state)."""
        return {
            "step_count": int(self.step_count),
            "interaction_bank": self.bank.state_dict() if len(self.bank) else None,
            "opt_path_a": self.opt_path_a.state_dict(),
            "opt_path_b": self.opt_path_b.state_dict(),
            "target_w4s": {k: v.detach().cpu() for k, v in self.target_model.w4s.state_dict().items()},
            "target_disco_heads": {
                name: {k: v.detach().cpu() for k, v in getattr(self.target_model, name).state_dict().items()}
                for name in ("delta_rl_head", "disco_y_head", "disco_z_head", "disco_q_head", "disco_aux_pi_head")
            },
            "meta_rnn_hidden": self.meta_state["rnn_state"].hidden.detach().cpu(),
            "meta_rnn_cell": self.meta_state["rnn_state"].cell.detach().cpu(),
            "adv_ema": {
                "m1": self.meta_state["adv_ema_state"].moment1.detach().cpu(),
                "m2": self.meta_state["adv_ema_state"].moment2.detach().cpu(),
                "dp": float(self.meta_state["adv_ema_state"].decay_product),
            },
            "td_ema": {
                "m1": self.meta_state["td_ema_state"].moment1.detach().cpu(),
                "m2": self.meta_state["td_ema_state"].moment2.detach().cpu(),
                "dp": float(self.meta_state["td_ema_state"].decay_product),
            },
            "meta_net_buffers": {
                k: v.detach().cpu() for k, v in self.update_rule.meta_net.named_buffers()
            },
        }

    def load_learner_state(self, state: Dict[str, Any]) -> None:
        from disco_rl.networks.action_models import LSTMState
        self.step_count = int(state.get("step_count", 0))
        if state.get("interaction_bank"):
            self.bank.load_state_dict(state["interaction_bank"])
        if "opt_path_a" in state:
            self.opt_path_a.load_state_dict(state["opt_path_a"])
        if "opt_path_b" in state:
            self.opt_path_b.load_state_dict(state["opt_path_b"])
        if "target_w4s" in state:
            self.target_model.w4s.load_state_dict(state["target_w4s"], strict=False)
        if "target_disco_heads" in state:
            for name, sd in state["target_disco_heads"].items():
                getattr(self.target_model, name).load_state_dict(sd, strict=True)
        if "meta_rnn_hidden" in state and "meta_rnn_cell" in state:
            self.meta_state["rnn_state"] = LSTMState(
                hidden=state["meta_rnn_hidden"].to(self.device),
                cell=state["meta_rnn_cell"].to(self.device),
            )
        if "adv_ema" in state:
            ae = state["adv_ema"]
            self.meta_state["adv_ema_state"] = disco_types.EmaState(
                moment1=ae["m1"].to(self.device),
                moment2=ae["m2"].to(self.device),
                decay_product=float(ae["dp"]),
            )
        if "td_ema" in state:
            te = state["td_ema"]
            self.meta_state["td_ema_state"] = disco_types.EmaState(
                moment1=te["m1"].to(self.device),
                moment2=te["m2"].to(self.device),
                decay_product=float(te["dp"]),
            )
        if "meta_net_buffers" in state:
            buf_dict = dict(self.update_rule.meta_net.named_buffers())
            for k, v in state["meta_net_buffers"].items():
                if k in buf_dict:
                    buf_dict[k].data.copy_(v.to(self.device))

    @torch.no_grad()
    def _forward_meta_net_masked(
        self,
        rule_inputs: disco_types.UpdateRuleInputs,
        rnn_state,
        valid_mask: torch.Tensor,
    ):
        """Run Disco103 MetaNet with exact `valid_mask` pooling for the slow `MetaLSTM`
        so padded/masked suffix transitions NEVER corrupt `meta_state['rnn_state']`.
        """
        from disco_rl.networks.action_models import LSTMState

        meta_net = self.update_rule.meta_net
        x, policy_emb = meta_net.encoder(rule_inputs, None)
        time_steps, batch_sz = x.shape[:2]
        carry = meta_net.trajectory.initial_state(batch_sz)
        reverse_outputs = []
        for t in range(time_steps - 1, -1, -1):
            reset = rule_inputs.is_terminal[t].bool().unsqueeze(-1)
            carry = LSTMState(*(torch.where(reset, torch.zeros_like(s), s) for s in carry))
            output, carry = meta_net.trajectory(x[t], carry)
            reverse_outputs.append(output)
        x_out = torch.stack(reverse_outputs[::-1]) * meta_net.state_projection(rnn_state.hidden)
        num_actions = rule_inputs.agent_out["logits"].shape[-1]
        action_x = x_out.unsqueeze(2).expand(-1, -1, num_actions, -1)
        if policy_emb is not None:
            action_x = torch.cat((action_x, policy_emb), dim=-1)
        meta_out = dict(
            pi=meta_net.pi_head(meta_net.policy_target(action_x)).squeeze(-1),
            y=meta_net.y_head(x_out),
            z=meta_net.z_head(x_out),
            meta_input_emb=meta_net.meta_input(x_out),
        )

        # Update slow MetaLSTM strictly over valid transitions (`valid_mask`)
        meta_rnn = meta_net.meta_rnn
        mx, _ = meta_rnn.encoder(rule_inputs, None)
        mx = torch.cat(
            (mx, meta_out["meta_input_emb"], meta_rnn.encoder.y_net(meta_out["y"].softmax(-1))),
            dim=-1,
        )
        emb = meta_rnn.embedding(mx)  # [T, B, D]
        w = valid_mask.float().unsqueeze(-1)
        w_sum = w.sum()
        if float(w_sum.item()) > 0.5:
            pooled = (emb * w).sum(dim=(0, 1)) / w_sum
            new_rnn_state = meta_rnn.core(pooled, rnn_state)[1]
        else:
            new_rnn_state = rnn_state
        return meta_out, new_rnn_state

    @torch.no_grad()
    def _run_disco_meta_net(
        self, rollout_batch: Dict[str, Any], agent_out: Dict[str, torch.Tensor], *, advance_state: bool = True
    ) -> Dict[str, torch.Tensor]:
        """Unroll Disco103 backward trajectory LSTM + MetaLSTM and compute Retrace Q targets.
        Sanitizes invalid padding transitions before Retrace, EMA updates, and MetaLSTM pooling
        so padded rows have strictly zero effect on Q targets, EMA statistics, and slow RNN state.
        """
        target_out = self._replay_policy(self.target_model, rollout_batch, agent_out["proposals"])
        def sampled_q(out):
            logits = disco_utils.batch_lookup(out["replay_q"][:-1], rollout_batch["actions"][:-1])
            return value_utils.get_values_from_net_outs(
                logits.float(), categorical_value=True, nonlinear_transform=True,
                max_abs_value=self.update_rule._max_abs_value,
            )

        # Value expectations, Retrace and the frozen meta net see each policy's
        # own Top-K distribution. The separate KL call retains dense logits.
        agent_out = dict(agent_out)
        for out in (agent_out, target_out):
            out["logits"] = build_truncated_behaviour_logits(out["logits"], self.explore_topk)
        valid_mask = rollout_batch.get(
            "valid_transition",
            torch.ones_like(rollout_batch["rewards"], dtype=torch.bool),
        ).bool()
        clean_rewards = torch.where(
            valid_mask, rollout_batch["rewards"], torch.zeros_like(rollout_batch["rewards"])
        )
        clean_is_terminal = torch.where(
            valid_mask, rollout_batch["is_terminal"], torch.ones_like(rollout_batch["is_terminal"])
        )

        rule_inputs = disco_types.UpdateRuleInputs(
            observations=rollout_batch["observations"],
            actions=rollout_batch["actions"],                # [T+1, B]
            rewards=clean_rewards,                           # [T, B]
            is_terminal=clean_is_terminal,                   # [T, B]
            agent_out={k: agent_out[k].detach().float() for k in ("logits", "y", "z", "q", "aux_pi")},
            behaviour_agent_out={
                "logits": rollout_batch["behaviour_agent_out"]["logits"].float()
            },
        )
        value_outs, _, _ = value_utils.get_value_outs(
            value_net_out=None,
            target_value_net_out=None,
            q_net_out=rule_inputs.agent_out["q"],
            target_q_net_out=target_out["q"].float(),
            sampled_q=sampled_q(agent_out), target_sampled_q=sampled_q(target_out),
            rollout=rule_inputs,
            pi_logits=rule_inputs.agent_out["logits"],
            discount=self.update_rule._value_discount,
            lambda_=self.hyper_params["value_fn_td_lambda"],
            nonlinear_transform=True,
            categorical_value=True,
            max_abs_value=self.update_rule._max_abs_value,
            drop_last=False,
            adv_ema_state=None,
            adv_ema_fn=None,
            td_ema_state=None,
            td_ema_fn=None,
        )

        # Update adv/td EMA statistics STRICTLY over valid transitions (`valid_mask`)
        adv_ema = self.meta_state["adv_ema_state"]
        td_ema = self.meta_state["td_ema_state"]
        if bool(valid_mask.any().item()):
            adv_ema = self.update_rule._adv_ema.update_state(value_outs.adv[valid_mask], adv_ema, None)
            td_ema = self.update_rule._td_ema.update_state(value_outs.q_td[valid_mask], td_ema, None)
            value_outs.normalized_adv = torch.where(
                valid_mask,
                self.update_rule._adv_ema.normalize(value_outs.adv, adv_ema),
                torch.zeros_like(value_outs.adv),
            )
            value_outs.normalized_qv_adv = self.update_rule._adv_ema.normalize(value_outs.qv_adv, adv_ema)
            value_outs.normalized_q_td = torch.where(
                valid_mask,
                self.update_rule._td_ema.normalize(value_outs.q_td, td_ema, subtract_mean=False),
                torch.zeros_like(value_outs.q_td),
            )
            value_outs.adv = torch.where(valid_mask, value_outs.adv, torch.zeros_like(value_outs.adv))
            value_outs.q_td = torch.where(valid_mask, value_outs.q_td, torch.zeros_like(value_outs.q_td))

        rule_inputs.extra_from_rule = dict(
            v_scalar=value_outs.value,
            adv=value_outs.adv,
            normalized_adv=value_outs.normalized_adv,
            q=value_outs.target_q_value,
            qv_adv=value_outs.qv_adv,
            normalized_qv_adv=value_outs.normalized_qv_adv,
            target_out={k: target_out[k].detach().float() for k in ("logits", "y", "z", "q", "aux_pi")},
        )
        meta_out, new_rnn_state = self._forward_meta_net_masked(
            rule_inputs, self.meta_state["rnn_state"], valid_mask
        )
        meta_out["q_target"] = value_outs.q_target
        meta_out["q_value"] = value_outs.q_value
        meta_out["q_td"] = value_outs.q_td
        meta_out["normalized_q_td"] = value_outs.normalized_q_td
        meta_out["qv_adv"] = value_outs.qv_adv
        meta_out["normalized_qv_adv"] = value_outs.normalized_qv_adv

        meta_out["rho"] = value_outs.rho
        meta_out["value"] = value_outs.value
        meta_out["target_value"] = value_outs.target_value
        if advance_state:
            self.meta_state["rnn_state"] = disco_utils.detach(new_rnn_state)
            self.meta_state["adv_ema_state"] = disco_utils.detach(adv_ema)
            self.meta_state["td_ema_state"] = disco_utils.detach(td_ema)
        return meta_out

    def _reference_loss(self, batch, out, valid):
        """Constrain drift on the SAME current candidates as the dense policy KL."""
        if self.reference is None:
            return 0.0, {}
        with torch.autocast(self.device.type, enabled=False):
            with torch.no_grad():
                props = out["proposals"][:-1][valid].float()
                features = out["scene_features"][:-1][valid].float()
                ego = out["ego_token"][:-1][valid].float()
                ref = self.reference
                states = ref["future_predictor"](ref["pos_embed"](props.flatten(2)), features) + ego
                teacher = ref["scorer"](props, states)[0]
                j = self.model.compute_stabilized_phys_score(teacher)
                scores = w4s_policy.total_utility(
                    j, out["b_route"][:-1][valid], out["psi_inert"][:-1][valid],
                    torch.zeros_like(j), self.route_align_weight, self.inertial_weight)
                ref_pi = F.softmax(scores / batch["temperature"][:-1][valid].unsqueeze(-1), dim=-1)
                if self.dense_enabled:
                    frozen = scores.new_zeros((*valid.shape, scores.shape[-1]))
                    frozen[valid] = scores
                    out["reference_logits"] = frozen
            logits = out["logits"][:-1][valid].float()
            kl = F.kl_div(logits.log_softmax(-1), ref_pi, reduction="batchmean")
            error = []
            for k in SUB_KEYS:
                per_row = F.smooth_l1_loss(out["pred_logit"][k][:-1][valid].float(),
                                           teacher[k].float(), reduction="none").mean(-1)
                if k == "ego_progress":
                    per_row = per_row * batch["progress_valid"][valid].float()
                error.append(per_row.mean())
            drift = torch.stack(error).mean()
            loss = self.reference_kl_weight * kl + self.reference_scorer_weight * drift
            return loss, {
                "reference_kl": kl.detach(), "reference_scorer": drift.detach(),
                "reference_flip_rate": (logits.argmax(-1) != ref_pi.argmax(-1)).float().mean(),
            }

    def _compute_world_model_losses(
        self, rollout_batch: Dict[str, Any], agent_out: Dict[str, Any]
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """Compute World4Scorer L_out, masked for drivable_valid, observed future horizon,
        & valid_transition, plus L_Q_cf and L_fut. Uses `scored_proposals` so the executed
        action slot's geometric labels match the exact recorded `executed_traj` used by the scorer.
        """
        T, B = rollout_batch["rewards"].shape
        N_tb = T * B
        props = agent_out.get("scored_proposals", agent_out["proposals"])[:-1].reshape(N_tb, 64, 8, 3)
        pred_logit = {k: agent_out["replay_pred_logit"][k][:-1].reshape(N_tb, 64) for k in SUB_KEYS}
        q_logits = agent_out["replay_q"][:-1].reshape(N_tb, 64, -1)

        boxes = rollout_batch["reactive_boxes"].reshape(N_tb, 9, 24, 5)
        bmask = rollout_batch["reactive_bmask"].reshape(N_tb, 9, 24)
        obs_step_mask = rollout_batch.get(
            "reactive_step_mask", torch.ones((T, B, 8), dtype=torch.bool, device=self.device)
        ).reshape(N_tb, 8)
        obs_future_frac = obs_step_mask.float().mean(dim=-1)  # (N_tb,) 0.0 when 0 future frames observed
        gt_ref = rollout_batch["realized_ego_traj"].reshape(N_tb, 8, 3)
        progress_valid = rollout_batch["progress_valid"].reshape(N_tb).float()
        drive = rollout_batch["drivable_patch"].reshape(N_tb, DRIVE_NF, DRIVE_NL)
        drivable_valid = rollout_batch.get(
            "drivable_valid", torch.ones((T, B), dtype=torch.bool, device=self.device)
        ).reshape(N_tb).float()
        valid_trans = rollout_batch.get(
            "valid_transition", torch.ones((T, B), dtype=torch.bool, device=self.device)
        ).reshape(N_tb).float()

        # Mask out extrapolated (unobserved post-termination) actor boxes so counterfactual labels
        # never supervise on hallucinated post-episode trajectories
        bmask_masked = bmask.clone()
        bmask_masked[:, 1:, :] = bmask_masked[:, 1:, :] & obs_step_mask.unsqueeze(-1)

        def _masked_sub_bce(logits_dict: Dict[str, torch.Tensor], labels_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
            total_bce = torch.tensor(0.0, device=self.device)
            active_heads = 0.0
            for k in SUB_KEYS:
                if k == "drivable_area_compliance":
                    row_w = valid_trans * drivable_valid
                elif k == "ego_progress":
                    row_w = valid_trans * progress_valid
                elif k in ("no_at_fault_collisions", "time_to_collision_within_bound"):
                    # Zero weight when 0 future frames were observed (prevents terminal steps
                    # from injecting 64 false "all safe" positive examples into NOC/TTC heads).
                    row_w = valid_trans * obs_future_frac
                else:
                    row_w = valid_trans
                if row_w.sum() < 1e-4:
                    continue
                per_row = F.binary_cross_entropy_with_logits(
                    logits_dict[k].float(), labels_dict[k].float(), reduction="none"
                ).mean(dim=-1)  # (N_tb,)
                total_bce = total_bce + (per_row * row_w).sum() / row_w.sum().clamp_min(1e-4)
                active_heads += 1.0
            return total_bce / max(active_heads, 1.0)

        # 1. Counterfactual consequence BCE on the model's own 64 proposals
        with torch.no_grad():
            lb_own = label_candidates(props.detach().float(), boxes, bmask_masked, gt_ref, drive=drive, center_offset=0.)
        bce_own = _masked_sub_bce(pred_logit, lb_own)

        # 2. Counterfactual consequence BCE on 64 vocabulary trajectories
        ego_vel = rollout_batch["observations"]["ego_status"][:-1, :, 3:5]
        v0 = ego_vel.norm(dim=-1).reshape(N_tb).clamp(0.0, 20.0)
        with torch.no_grad():
            vpool = torch.stack(
                [torch.from_numpy(self.vocab.round1(float(v0[i]))[0]) for i in range(N_tb)]
            ).to(self.device, dtype=props.dtype)
            lb_vocab = label_candidates(vpool.float(), boxes, bmask_masked, gt_ref, drive=drive, center_offset=0.)

        sf_flat = rollout_batch["observations"]["scene_features"][:-1].reshape(N_tb, 64, 256)
        ego_flat = agent_out["ego_token"][:-1].reshape(N_tb, 1, 256)
        emb_v = self.model.w4s.pos_embed(vpool.reshape(N_tb, 64, -1).detach())
        with ATTENTION_BACKEND_LOCK, sdpa_kernel([SDPBackend.MATH]):
            tr_v = self.model.w4s.future_predictor(emb_v, sf_flat)
            logit_v = self.model.w4s.scorer(vpool, tr_v + ego_flat)[0]
        bce_vocab = _masked_sub_bce(logit_v, lb_vocab)
        loss_out = 0.5 * (bce_own + bce_vocab)

        # 3. Immediate-Horizon (0.5s..1.0s, steps k=1,2) Counterfactual Safety Q-Anchor L_Q_cf:
        # Only penalize candidates that collide in the immediate 1.0s (where traffic reactivity
        # cannot avoid collision) or go off-road when drivable_valid is True.
        with torch.no_grad():
            p_det = props.detach().float()
            ego_y_short = p_det[:, :, :2, 2]
            ego_c_short = p_det[:, :, :2, :2]
            a_c_short = boxes[:, 1:3, :, :2].float()
            a_y_short = boxes[:, 1:3, :, 2].float()
            a_e_short = boxes[:, 1:3, :, 3:5].float()
            a_m_short = bmask_masked[:, 1:3, :] & torch.isfinite(boxes[:, 1:3]).all(-1)

            c1 = ego_c_short.unsqueeze(3)
            y1 = ego_y_short.unsqueeze(3)
            c2 = a_c_short.unsqueeze(1)
            y2 = a_y_short.unsqueeze(1)
            hb = a_e_short.unsqueeze(1)
            ov = _rect_overlap(
                c1, y1, (torch.full_like(y1, EGO_HL), torch.full_like(y1, EGO_HW)),
                c2, y2, (hb[..., 0], hb[..., 1]),
            ) & a_m_short.unsqueeze(1)
            rel = c2 - c1
            fwd = rel[..., 0] * torch.cos(y1) + rel[..., 1] * torch.sin(y1)
            imm_hit = (ov & (fwd > -0.5)).any(-1).any(-1)  # (N_tb, 64)
            # Restrict the Q anchor to the same first second as collision checks.
            imm_offroad = (_on_drivable(drive, ego_c_short) < 0.5).any(-1) & drivable_valid[:, None].bool()
            unsafe_mask = (imm_hit | imm_offroad) & (valid_trans[:, None] > 0.5)
            # Executed slots have an observed Retrace target. Never pull the
            # same Q distribution towards a competing synthetic -5 label.
            executed = rollout_batch["actions"][:-1].reshape(N_tb, 1).long()
            unsafe_mask.scatter_(1, executed, False)

        if unsafe_mask.any():
            r_fail = torch.full(
                (int(unsafe_mask.sum()),), -5.0, device=self.device, dtype=torch.float32
            )
            loss_q_cf = value_utils.value_loss_from_target(
                q_logits[unsafe_mask].float(),
                r_fail,
                nonlinear_transform=True,
                categorical_value=True,
                max_abs_value=self.model.max_abs_value,
            ).mean()
        else:
            loss_q_cf = torch.tensor(0.0, device=self.device)

        # 4. +2.0s Realized Future Visual JEPA Alignment Loss L_fut
        real_traj = gt_ref
        fut_dino = rollout_batch["future_dino_emb"].reshape(N_tb, 384)
        fut_valid = rollout_batch["future_dino_valid"].reshape(N_tb) * valid_trans
        q_exec = self.model.w4s.pos_embed(real_traj.reshape(N_tb, 1, -1).detach())
        lat_exec = self.model.w4s.future_predictor(q_exec, sf_flat.detach())
        lam = float(self.model.cfg.get("realized_lambda", 0.05))
        lat_exec = lam * lat_exec + (1.0 - lam) * lat_exec.detach()
        pred_emb = self.model.w4s.future_predictor.realized_head(lat_exec[:, 0])
        cos = F.cosine_similarity(pred_emb.float(), fut_dino.float(), dim=-1)
        loss_fut = ((1.0 - cos) * fut_valid).sum() / fut_valid.sum().clamp_min(1.0)

        fut_w = float(self.model.cfg.get("realized_weight", 0.1))
        total_wm = loss_out + fut_w * loss_fut + 0.1 * loss_q_cf
        return total_wm, {
            "loss_out": loss_out.detach(),
            "loss_fut": loss_fut.detach(),
            "loss_q_cf": loss_q_cf.detach(),
        }

    @staticmethod
    def window_metrics(batch):
        """Count each fresh transition once, independent of replay and Path A repeats."""
        valid = batch["valid_transition"][:, 0]
        stop = batch["stop_in_window"][:, 0] & valid
        ep = batch["progress_valid"][:, 0] & valid
        counts = torch.stack([
            valid.sum(), stop.sum(), ep.sum(), (stop & ep).sum(),
            (valid & batch["is_terminal"][:, 0]).sum(), (valid & batch["drivable_valid"][:, 0]).sum(),
            (valid & batch["wait_waived"][:, 0]).sum(),
        ]).tolist()
        return dict(zip(("transitions", "stop_windows", "progress_labels",
                         "blocked_progress_labels", "terminal_transitions", "drivable_labels", "waived_wait_steps"), counts))

    @staticmethod
    def latest_batch(batch):
        """Slot 0 is the segment that triggered this update, not a replay draw.

        The lookahead delay can still make these data off-policy. Keep behaviour
        probabilities and policy versions for this slice as well.
        """
        return disco_utils.tree_map(lambda t: t[:, :1], batch)

    def _bank_forward(self, frame, coordinate_grad):
        # No stale RL quantities enter this pass. Re-evaluate the current
        # generator, priors and ranker on a recorded training observation.
        with torch.autocast(self.device.type, enabled=False):
            return self.model.forward_flat(
                frame, detach_traj=not coordinate_grad, diag_grad_self_attn=coordinate_grad,
                temperature=1., route_align_weight=self.route_align_weight,
                inertial_weight=self.inertial_weight)

    def _dense_path_a(self, batch, out, context):
        cfg = self.dense_config
        data = dense.frame_data(batch)
        views = {k: out[k][:-1].flatten(0, 1) for k in ("proposals", "total_utility", "j_phys")}
        margin, flags = dense.selection_loss(views, data)
        preactivation = out["raw_delta_rl"][:-1].float()
        penalty = dense.residual_loss(preactivation, self.model.residual_cap, batch["valid_transition"])
        saturated = (out["delta_rl"][:-1].detach().abs() > .95 * self.model.residual_cap).float()
        B = batch["rewards"].shape[1]
        fresh = slice(None, None, B)
        metrics = dense.selector_metrics(flags, out["reference_logits"][:, 0], fresh)
        archive = None
        if context is not None:
            archive = self.bank.sample(int(cfg.get("bank_batch", 8)), self.step_count,
                                       context["max_replay_lag"], self.device)
            self.bank.observe({k: v[fresh] for k, v in data.items()}, {k: v[fresh] for k, v in flags.items()},
                              context["skill"], context["route"], self.step_count)
        old_loss = penalty.new_zeros(())
        old_pairs = 0
        if archive is not None:
            old_loss, old_flags = dense.selection_loss(self._bank_forward(archive, False), archive)
            old_pairs = int(old_flags["pair"].sum())
        loss = (float(cfg.get("selection_weight", .2)) * (margin + .5 * old_loss)
                + float(cfg.get("residual_weight", .025)) * penalty)
        metrics.update(loss_selection=margin.detach(), loss_raw_guard=penalty.detach(),
                       residual_saturation=saturated[batch["valid_transition"]].mean(),
                       loss_archive_selection=old_loss.detach(), bank_size=len(self.bank),
                       archive_samples=0 if archive is None else len(archive["ego_status"]),
                       archive_pairs=old_pairs)
        return loss, metrics, archive, flags["relevant"]

    def _policy_target(self, batch, meta, out, valid, critical):
        target, metrics = dense.prior_target(
            meta["pi"], out["reference_logits"], batch["temperature"][:-1],
            critical, valid, self.dense_config)
        # Only the dense policy target changes. Leave the reverse LSTM,
        # Top-K Retrace, Q/z/y supervision and rollout probabilities intact.
        return dict(meta, pi=target), metrics

    def _dense_path_b(self, batch, b_lim, out, reference, elite_idx, elite_weights, archive):
        data = dense.frame_data(batch, slice(0, b_lim))
        safety, flags, metrics = dense.generation_loss(out, data, reference, elite_idx)
        weights = dense.suppress_unsafe(flags, elite_idx, elite_weights)
        if archive is not None:
            old = self._bank_forward(archive, True)
            with torch.no_grad():
                fixed = self.model.forward_ref_proposals(archive["scene_features"], archive["ego_status"])
            repair, _, _ = dense.generation_loss(old, archive, fixed.float())
            # Bound stale interaction updates on the original scene's modes.
            # The action identities of this example never enter Retrace.
            drift = F.smooth_l1_loss(old["proposals"].float(), fixed.float(), beta=.2)
            safety = safety + .5 * (repair + drift)
            metrics["archive_clearance_guard"] = repair.detach()
        metrics["suppressed_elite_mass"] = (elite_weights - weights).sum(-1).mean()
        return (float(self.dense_config.get("generation_weight", .3)) * safety,
                weights, flags, metrics)

    def update_step(
        self,
        rollout_batch: Dict[str, Any],
        on_policy_batch: Optional[Dict[str, Any]] = None,
        run_path_b: Optional[bool] = None,
        top_k_elite: int = 8,
        dense_context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, float]:
        """Update the scorer on replay, then optionally the generator on fresh data."""
        self.step_count += 1
        if run_path_b is None:
            run_path_b = self.step_count > self.warmup_steps

        self.model.train()
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if self.use_bf16
            else torch.amp.autocast(self.device.type, enabled=False)
        )

        # =====================================================================
        # PATH A: Update World Model, Physical Scorer, Delta_RL & Disco Heads
        # =====================================================================
        for p in self.gen_params:
            p.requires_grad_(False)
        for p in self.scorer_wm_params + self.disco_head_params:
            p.requires_grad_(True)

        self.opt_path_a.zero_grad(set_to_none=True)
        with amp_ctx:
            agent_out_a = self._replay_policy(self.model, rollout_batch)
            meta_out = self._run_disco_meta_net(rollout_batch, agent_out_a)

            valid_trans_bool = rollout_batch.get(
                "valid_transition", torch.ones_like(rollout_batch["rewards"], dtype=torch.bool)
            ).bool()
            clean_rewards = torch.where(
                valid_trans_bool, rollout_batch["rewards"], torch.zeros_like(rollout_batch["rewards"])
            )
            clean_is_terminal = torch.where(
                valid_trans_bool, rollout_batch["is_terminal"], torch.ones_like(rollout_batch["is_terminal"])
            )
            rule_inputs = disco_types.UpdateRuleInputs(
                observations=rollout_batch["observations"],
                actions=rollout_batch["actions"],
                rewards=clean_rewards,
                is_terminal=clean_is_terminal,
                # The KL sees dense, unmodified policy logits. Action-conditioned
                # losses gather the recorded slot from the second scoring pass.
                agent_out=dict(logits=agent_out_a["logits"], y=agent_out_a["y"],
                               z=agent_out_a["replay_z"], q=agent_out_a["replay_q"],
                               aux_pi=agent_out_a["replay_aux_pi"]),
                behaviour_agent_out={
                    "logits": rollout_batch["behaviour_agent_out"]["logits"].float()
                },
            )
            raw_pi = meta_out["pi"]
            anchor, log_anchor = self._reference_loss(rollout_batch, agent_out_a, valid_trans_bool)
            protection, dense_metrics, archive = 0., {}, None
            if self.dense_enabled:
                with torch.autocast(self.device.type, enabled=False):
                    protection, dense_metrics, archive, critical = self._dense_path_a(
                        rollout_batch, agent_out_a, dense_context)
                    meta_out, target_metrics = self._policy_target(
                        rollout_batch, meta_out, agent_out_a, valid_trans_bool, critical)
                    dense_metrics.update(target_metrics)
            loss_disco_kl, _ = self.update_rule.agent_loss(
                rule_inputs, meta_out, self.hyper_params, backprop=False
            )
            loss_disco_q, _ = self.update_rule.agent_loss_no_meta(
                rule_inputs, meta_out, self.hyper_params
            )
            # Every real executed transition (including step t=0 of a 1-step terminal episode!)
            # has valid_transition=True and MUST contribute to loss_disco; only padded/already-trained
            # transitions carry valid_transition=False.
            valid_mask = valid_trans_bool.float()
            loss_disco = dense.weighted_rl_loss(
                loss_disco_kl + loss_disco_q, valid_mask, rollout_batch.get("draw_coefficient"))

            loss_wm, log_wm = self._compute_world_model_losses(rollout_batch, agent_out_a)
            loss_path_a = loss_disco + loss_wm + anchor + protection

        loss_path_a.backward()
        gnorm_a = torch.nn.utils.clip_grad_norm_(self.scorer_wm_params + self.disco_head_params, 5.0)
        if torch.isfinite(gnorm_a):
            self.opt_path_a.step()
        else:
            self.opt_path_a.zero_grad(set_to_none=True)

        lag = self.step_count - 1 - rollout_batch["policy_version"][:-1]
        with torch.no_grad():
            delta = agent_out_a["delta_rl"][:-1][valid_trans_bool]
            utility = agent_out_a["total_utility"][:-1][valid_trans_bool]
            flips = (utility.argmax(-1) != (utility - delta).argmax(-1)).float()
        logs: Dict[str, float] = {
            "step": float(self.step_count),
            "loss_path_a": float(loss_path_a.detach()),
            "loss_disco": float(loss_disco.detach()),
            "loss_disco_meta": float(loss_disco_kl.detach()[valid_trans_bool].mean()),
            "loss_disco_q": float(loss_disco_q.detach()[valid_trans_bool].mean()),
            "meta_entropy": float(torch.distributions.Categorical(
                logits=raw_pi.detach()[valid_trans_bool].float()).entropy().mean()),
            "policy_lag_max": float(lag[valid_trans_bool].max()),
            "rho_mean": float(meta_out["rho"][valid_trans_bool].mean()),
            "rho_zero_fraction": float((meta_out["rho"][valid_trans_bool] == 0).float().mean()),
            "gnorm_a": float(gnorm_a.detach()),
            "delta_rl_abs_mean": float(agent_out_a["delta_rl"][:-1].detach()[valid_trans_bool].abs().mean()),
            "progress_supervised_fraction": float(rollout_batch["progress_valid"][valid_trans_bool].float().mean()),
            "policy_lag_mean": float(lag[valid_trans_bool].float().mean()),
            "delta_rl_span": float((delta.amax(-1) - delta.amin(-1)).mean()),
            "delta_rl_flip_rate": float(flips.mean()),
            "delta_rl_raw_abs": float(agent_out_a["raw_delta_rl"][:-1].detach()[valid_trans_bool].abs().mean()),
            **{k: float(v) for k, v in {**log_wm, **log_anchor, **dense_metrics}.items()},
        }
        # A change of Top-K support is different from a mismatched temperature.
        # Report the triggering segment and replay draws separately, including
        # their valid counts so padded tails can be aggregated without bias.
        if on_policy_batch is not None and on_policy_batch["actions"].is_set_to(rollout_batch["actions"][:, :1]):
            for group, cols in (("fresh", slice(0, 1)), ("replay", slice(1, None))):
                mask = valid_trans_bool[:, cols]
                rho = meta_out["rho"][:, cols][mask]
                if rho.numel():
                    logs[f"{group}_count"] = rho.numel()
                    logs[f"{group}_rho_zero_fraction"] = float((rho == 0).float().mean())
                    logs[f"{group}_policy_lag_mean"] = float(lag[:, cols][mask].float().mean())
        del agent_out_a, rule_inputs

        # =====================================================================
        # PATH B: Freeze World Model/Scorer, Enable Coordinate Grad + Diag Self-Attn
        # =====================================================================
        if run_path_b:
            for p in self.scorer_wm_params + self.disco_head_params:
                p.requires_grad_(False)
            for p in self.gen_params:
                p.requires_grad_(True)

            self.opt_path_b.zero_grad(set_to_none=True)

            batch_b = on_policy_batch if on_policy_batch is not None else rollout_batch
            b_lim = min(self.path_b_max_bs, batch_b["actions"].shape[1])
            obs_b_seq = {k: v[:-1, :b_lim] for k, v in batch_b["observations"].items()}
            obs_b_seq["prev_plan_ego"] = batch_b["prev_greedy_ego"][:-1, :b_lim]
            valid_b = batch_b["valid_transition"][:, :b_lim].float()
            if batch_b["actions"].is_set_to(rollout_batch["actions"][:, :b_lim]) or batch_b is rollout_batch:
                meta_b = meta_out
            else:
                # Independent fresh data must not advance the same slow state twice.
                with torch.no_grad(), amp_ctx:
                    out_b_replay = self._replay_policy(self.model, batch_b)
                    meta_b = self._run_disco_meta_net(batch_b, out_b_replay, advance_state=False)
                    if self.dense_enabled:
                        mask_b = batch_b["valid_transition"].bool()
                        self._reference_loss(batch_b, out_b_replay, mask_b)
                        critical_b = dense.classify(
                            out_b_replay["proposals"][:-1].flatten(0, 1),
                            out_b_replay["total_utility"][:-1].flatten(0, 1), dense.frame_data(batch_b))
                        meta_b, _ = self._policy_target(
                            batch_b, meta_b, out_b_replay, mask_b, critical_b["relevant"])
            pi_hat_seq = meta_b["pi"][:, :b_lim].detach()

            Tb, Bb = obs_b_seq["ego_status"].shape[:2]
            N_b = Tb * Bb
            flat_obs_b = {k: v.reshape(N_b, *v.shape[2:]) for k, v in obs_b_seq.items()}
            flat_valid_b = valid_b.reshape(N_b)
            flat_valid_denom = flat_valid_b.sum().clamp_min(1.0)

            with amp_ctx:
                out_b = self.model.forward_flat(
                    flat_obs_b, detach_traj=False, diag_grad_self_attn=True,
                    temperature=batch_b["temperature"][:-1, :b_lim],
                    route_align_weight=self.route_align_weight, inertial_weight=self.inertial_weight,
                )
                tau_pred = out_b["proposals"].float()          # (N_b, 64, 8, 3)
                j_phys = out_b["j_phys"].float()               # (N_b, 64)
                total_utility = out_b["total_utility"].float() # (N_b, 64)
                expected_q = out_b["expected_q"].float()       # (N_b, 64)

                # (a) Level 1: Disco103 meta-target pi_hat Top-K elite & optimal trajectory refinement
                pi_probs = F.softmax(pi_hat_seq.float(), dim=-1).reshape(N_b, 64)
                k_el = max(1, min(int(top_k_elite), 64))
                topk_vals, topk_idx = torch.topk(pi_probs, k=k_el, dim=-1)
                elite_weights = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                with torch.no_grad():
                    tau_ref = self.model.forward_ref_proposals(
                        flat_obs_b["scene_features"], flat_obs_b["ego_status"]
                    ).float()
                guard_b, dense_b = 0., {}
                if self.dense_enabled:
                    with torch.autocast(self.device.type, enabled=False):
                        guard_b, elite_weights, flags_b, dense_b = self._dense_path_b(
                            batch_b, b_lim, out_b, tau_ref, topk_idx, elite_weights, archive)
                    # Remove the incentive to increase the scorer on a known
                    # high-risk trajectory. Keep all other multimodal gradients.
                    j_phys = j_phys.masked_fill(flags_b["risky"] & flags_b["valid"][:, None], 0.)
                # No gradients through pool statistics. Use a unit scale floor
                # for near-tied predictions and bound each Q bonus in [-w, w].
                q_bonus = bounded_q_bonus(expected_q)
                elite_obj = torch.gather(total_utility + self.path_b_q_weight * q_bonus, dim=-1, index=topk_idx)
                loss_elite = -((elite_weights * elite_obj).sum(dim=-1) * flat_valid_b).sum() / flat_valid_denom

                # (b) Level 2: World4Scorer all-64 multimodal physical self-improvement
                loss_multimodal = -0.15 * (j_phys.mean(dim=-1) * flat_valid_b).sum() / flat_valid_denom

                # (c) Level 3: Dynamic Scene-Conditional Mode-Slot Trust Tube (frozen ref G_theta0)
                per_row_l1 = F.smooth_l1_loss(tau_pred, tau_ref, beta=0.2, reduction="none").mean(dim=(1, 2, 3))
                loss_anchor_l1 = (per_row_l1 * flat_valid_b).sum() / flat_valid_denom
                r_tube = torch.linspace(0.20, 1.60, 8, device=self.device, dtype=torch.float32).view(1, 1, 8)
                disp_xy = torch.sqrt((tau_pred[..., :2] - tau_ref[..., :2]).square().sum(dim=-1) + 1e-12)
                per_row_tube = F.relu(disp_xy - r_tube).square().mean(dim=(1, 2))
                loss_tube = (per_row_tube * flat_valid_b).sum() / flat_valid_denom
                loss_trust = 1.0 * loss_anchor_l1 + 2.0 * loss_tube

                # (d) Level 4: Differentiable cross-frame 3.5s overlap continuity loss
                elite_inert_pen = -torch.gather(out_b["psi_inert"].float(), dim=-1, index=topk_idx)
                loss_inertial = (
                    self.path_b_inertial_weight * ((elite_weights * elite_inert_pen).sum(dim=-1) * flat_valid_b).sum() / flat_valid_denom
                )

                if self.dense_enabled:
                    loss_trust = loss_trust * float(self.dense_config.get("trust_weight", 2.))
                loss_path_b = loss_elite + loss_multimodal + loss_trust + loss_inertial + guard_b

            loss_path_b.backward()
            gnorm_b = torch.nn.utils.clip_grad_norm_(self.gen_params, 2.0)
            if torch.isfinite(gnorm_b):
                self.opt_path_b.step()
            else:
                self.opt_path_b.zero_grad(set_to_none=True)

            logs.update(
                **{k: float(v) for k, v in dense_b.items()},
                loss_path_b=float(loss_path_b.detach()),
                loss_elite=float(loss_elite.detach()),
                loss_multimodal=float(loss_multimodal.detach()),
                loss_trust=float(loss_trust.detach()),
                loss_inertial=float(loss_inertial.detach()),
                gnorm_b=float(gnorm_b.detach()),
                generator_xy_shift=float(disp_xy.detach()[flat_valid_b.bool()].mean()),
                tube_violation_rate=float((disp_xy.detach() > r_tube)[flat_valid_b.bool()].float().mean()),
                q_bonus_abs_max=float(self.path_b_q_weight * q_bonus.detach()[flat_valid_b.bool()].abs().max()),
            )

        # 3. Polyak EMA Target Network Update (coeff = 0.9)
        coeff = float(self.hyper_params["target_params_coeff"])
        with torch.no_grad():
            for p_tgt, p_on in zip(self.target_model.parameters(), self.model.parameters()):
                p_tgt.data.mul_(coeff).add_(p_on.data, alpha=1.0 - coeff)

        return logs
