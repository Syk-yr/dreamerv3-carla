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
    EGO_R2C,
    _rect_overlap,
    _on_drivable,
)
from b2d_vocab import Vocab
from w4s_disco_model import World4ScorerDiscoModel, SUB_KEYS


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
) -> Tuple[float, bool]:
    """Scale-calibrated, model-independent multi-environment driving reward across all 44 Bench2Drive skills.

    - Uses a FIXED reference speed (`FIXED_PROGRESS_REF_SPEED = 6.0 m/s`) rather than model-predicted
      candidate speeds, so identical driving outcomes ALWAYS yield identical progress rewards across
      policies and training updates (`safe_ref_speed` arg is retained only for API compatibility).
    - Both ego displacement and `route_pts_ahead` are evaluated in the SAME `cur_pose` ego frame.
    - Standing still (route_disp <= 0.05 m) NEVER gives positive reward: 0.0 when blocked
      within 10 m ahead, -0.05 when unobstructed.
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
            break
        if 0.0 < ax < 10.0 and abs(ay) < (1.1 + float(a["hwid"])):
            corridor_blocked = True

    # 2. Fixed-scale progress reward: strictly <= 0 when stationary
    if route_disp <= 0.05 and actual_speed < 0.25:
        r_prog = 0.0 if corridor_blocked else -0.05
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
    has_collision = off_collision or approx_collision
    # Add geometric collision penalty only if not already penalized by official_events["collision"]
    r_safety = -10.0 if (approx_collision and not off_collision) else 0.0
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
        "route_ref_traj": _stack_obs("route_ref_traj", torch.float32)[:T],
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
        self.max_segments = int(max_segments)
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

    def amend_last_step_terminal(self, delta_reward: float) -> bool:
        """Amend the most recently pushed real executed step (on a replan-boundary termination
        where the newly planned action executed 0 physics ticks) by adding `delta_reward`
        and marking it terminal.
        """
        if len(self.staging) > 0:
            self.staging[-1]["reward"] = np.float32(float(self.staging[-1]["reward"]) + float(delta_reward))
            self.staging[-1]["is_terminal"] = True
            return True
        if len(self.committed_episode) > 0:
            self.committed_episode[-1]["reward"] = np.float32(
                float(self.committed_episode[-1]["reward"]) + float(delta_reward)
            )
            self.committed_episode[-1]["is_terminal"] = True
            return True
        return False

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
        self.segments.append(seg)
        self.priorities.append(self._compute_segment_priority(seg))

    def _try_emit_sliding_segments(self) -> int:
        need = self.unroll_length + 1
        stride = max(1, self.unroll_length // 2)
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
        self, batch_size: int, device: torch.device, latest_only: bool = False
    ) -> Dict[str, Any]:
        assert len(self.segments) > 0, "No completed rollout segments in buffer."
        if latest_only:
            chosen = [self.segments[-1]]
        else:
            n_avail = len(self.segments)
            indices = [n_avail - 1]
            if batch_size > 1:
                pool = list(range(max(0, n_avail - 1))) or [n_avail - 1]
                prios = np.array([self.priorities[i] for i in pool], dtype=np.float64)
                probs = prios / prios.sum()
                extra = np.random.choice(
                    pool,
                    size=batch_size - 1,
                    replace=len(pool) < (batch_size - 1),
                    p=probs,
                )
                indices.extend(int(i) for i in extra)
            chosen = [self.segments[i] for i in indices]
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

    def amend_last_step_terminal(self, env_id: int, delta_reward: float) -> bool:
        buf = self.get_env_buffer(env_id)
        return buf.amend_last_step_terminal(delta_reward)

    def total_segments(self) -> int:
        return sum(len(b) for b in self.env_buffers.values())

    def active_env_ids(self) -> List[int]:
        return [eid for eid, b in sorted(self.env_buffers.items()) if len(b) > 0]

    def sample_stratified_batch(
        self, batch_size: int, device: torch.device
    ) -> Dict[str, Any]:
        active = self.active_env_ids()
        assert len(active) > 0, "No segments available in MultiEnvCausalBufferPool."

        lead_env = (
            self.last_updated_env_id
            if self.last_updated_env_id in active
            else active[-1]
        )
        chosen_segments: List[List[Dict[str, Any]]] = [
            self.env_buffers[lead_env].segments[-1]
        ]

        other_envs = [e for e in active if e != lead_env]
        env_cycle = other_envs + [lead_env]

        for slot in range(1, batch_size):
            eid = env_cycle[(slot - 1) % len(env_cycle)]
            ebuf = self.env_buffers[eid]
            n_seg = len(ebuf.segments)
            prios = np.array(ebuf.priorities, dtype=np.float64)
            probs = prios / prios.sum()
            pick_idx = int(np.random.choice(n_seg, p=probs))
            chosen_segments.append(ebuf.segments[pick_idx])

        return _pack_segments_to_batch(chosen_segments, self.unroll_length, device)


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
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.target_model = copy.deepcopy(self.model).to(self.device).eval().requires_grad_(False)
        self.vocab = Vocab(vocab_npz_path)
        self.warmup_steps = int(warmup_steps)
        self.use_bf16 = bool(use_bf16 and self.device.type == "cuda" and torch.cuda.is_bf16_supported())
        self.path_b_max_bs = max(1, int(path_b_max_bs))
        self.step_count = 0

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
        if getattr(self.model, "_loaded_learner_state", None) is not None:
            self.load_learner_state(self.model._loaded_learner_state)

    def export_learner_state(self) -> Dict[str, Any]:
        """Serialize full learner state (step_count, optimizers, target_model, Disco103 meta_state)."""
        return {
            "step_count": int(self.step_count),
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
        self, rollout_batch: Dict[str, Any], agent_out: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Unroll Disco103 backward trajectory LSTM + MetaLSTM and compute Retrace Q targets.
        Sanitizes invalid padding transitions before Retrace, EMA updates, and MetaLSTM pooling
        so padded rows have strictly zero effect on Q targets, EMA statistics, and slow RNN state.
        """
        target_out = self.target_model.unroll(
            rollout_batch["observations"],
            detach_traj=True,
            executed_actions=rollout_batch.get("actions"),
            executed_trajs=rollout_batch.get("executed_trajs"),
        )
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

        self.meta_state["rnn_state"] = disco_utils.detach(new_rnn_state)
        self.meta_state["adv_ema_state"] = disco_utils.detach(adv_ema)
        self.meta_state["td_ema_state"] = disco_utils.detach(td_ema)
        return meta_out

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
        pred_logit = {k: agent_out["pred_logit"][k][:-1].reshape(N_tb, 64) for k in SUB_KEYS}
        q_logits = agent_out["q"][:-1].reshape(N_tb, 64, -1)

        boxes = rollout_batch["reactive_boxes"].reshape(N_tb, 9, 24, 5)
        bmask = rollout_batch["reactive_bmask"].reshape(N_tb, 9, 24)
        obs_step_mask = rollout_batch.get(
            "reactive_step_mask", torch.ones((T, B, 8), dtype=torch.bool, device=self.device)
        ).reshape(N_tb, 8)
        obs_future_frac = obs_step_mask.float().mean(dim=-1)  # (N_tb,) 0.0 when 0 future frames observed
        gt_ref = rollout_batch["route_ref_traj"].reshape(N_tb, 8, 3)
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
            lb_own = label_candidates(props.detach().float(), boxes, bmask_masked, gt_ref, drive=drive)
        bce_own = _masked_sub_bce(pred_logit, lb_own)

        # 2. Counterfactual consequence BCE on 64 vocabulary trajectories
        ego_vel = rollout_batch["observations"]["ego_status"][:-1, :, 3:5]
        v0 = ego_vel.norm(dim=-1).reshape(N_tb).clamp(0.0, 20.0)
        with torch.no_grad():
            vpool = torch.stack(
                [torch.from_numpy(self.vocab.round1(float(v0[i]))[0]) for i in range(N_tb)]
            ).to(self.device, dtype=props.dtype)
            lb_vocab = label_candidates(vpool.float(), boxes, bmask_masked, gt_ref, drive=drive)

        sf_flat = rollout_batch["observations"]["scene_features"][:-1].reshape(N_tb, 64, 256)
        ego_flat = agent_out["ego_token"][:-1].reshape(N_tb, 1, 256)
        emb_v = self.model.w4s.pos_embed(vpool.reshape(N_tb, 64, -1).detach())
        with sdpa_kernel([SDPBackend.MATH]):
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
            ego_c_short = p_det[:, :, :2, :2] + EGO_R2C * torch.stack(
                [torch.cos(ego_y_short), torch.sin(ego_y_short)], dim=-1
            )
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
            imm_offroad = (
                (lb_own["drivable_area_compliance"] < 0.5)
                & (drivable_valid[:, None] > 0.5)
            )
            unsafe_mask = (imm_hit | imm_offroad) & (valid_trans[:, None] > 0.5)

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
        real_traj = rollout_batch["realized_ego_traj"].reshape(N_tb, 8, 3)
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

    def update_step(
        self,
        rollout_batch: Dict[str, Any],
        on_policy_batch: Optional[Dict[str, Any]] = None,
        run_path_b: Optional[bool] = None,
        top_k_elite: int = 8,
    ) -> Dict[str, float]:
        """Execute one full Path A + Path B update iteration within <2.5GB VRAM."""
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
            agent_out_a = self.model.unroll(
                rollout_batch["observations"],
                detach_traj=True,
                executed_actions=rollout_batch.get("actions"),
                executed_trajs=rollout_batch.get("executed_trajs"),
            )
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
                agent_out={k: agent_out_a[k].float() for k in ("logits", "y", "z", "q", "aux_pi")},
                behaviour_agent_out={
                    "logits": rollout_batch["behaviour_agent_out"]["logits"].float()
                },
            )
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
            loss_disco = ((loss_disco_kl + loss_disco_q) * valid_mask).sum() / valid_mask.sum().clamp_min(1.0)

            loss_wm, log_wm = self._compute_world_model_losses(rollout_batch, agent_out_a)
            loss_path_a = loss_disco + loss_wm

        loss_path_a.backward()
        gnorm_a = torch.nn.utils.clip_grad_norm_(self.scorer_wm_params + self.disco_head_params, 5.0)
        if torch.isfinite(gnorm_a):
            self.opt_path_a.step()
        else:
            self.opt_path_a.zero_grad(set_to_none=True)

        logs: Dict[str, float] = {
            "step": float(self.step_count),
            "loss_path_a": float(loss_path_a.detach()),
            "loss_disco": float(loss_disco.detach()),
            "gnorm_a": float(gnorm_a.detach()),
            **{k: float(v) for k, v in log_wm.items()},
        }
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

            b_lim = self.path_b_max_bs
            if on_policy_batch is not None:
                obs_b_seq = {k: v[:-1, :b_lim] for k, v in on_policy_batch["observations"].items()}
                valid_b = on_policy_batch.get(
                    "valid_transition", torch.ones_like(on_policy_batch["is_first_step"])
                )[:, :b_lim].float()
                with torch.no_grad(), amp_ctx:
                    out_on_a = self.model.unroll(on_policy_batch["observations"], detach_traj=True)
                    meta_on = self._run_disco_meta_net(on_policy_batch, out_on_a)
                pi_hat_seq = meta_on["pi"][:, :b_lim].detach()
            else:
                obs_b_seq = {k: v[:-1, :b_lim] for k, v in rollout_batch["observations"].items()}
                valid_b = rollout_batch.get(
                    "valid_transition", torch.ones_like(rollout_batch["is_first_step"])
                )[:, :b_lim].float()
                pi_hat_seq = meta_out["pi"][:, :b_lim].detach()

            Tb, Bb = obs_b_seq["ego_status"].shape[:2]
            N_b = Tb * Bb
            flat_obs_b = {k: v.reshape(N_b, *v.shape[2:]) for k, v in obs_b_seq.items()}
            flat_valid_b = valid_b.reshape(N_b)
            flat_valid_denom = flat_valid_b.sum().clamp_min(1.0)

            with amp_ctx:
                out_b = self.model.forward_flat(
                    flat_obs_b, detach_traj=False, diag_grad_self_attn=True
                )
                tau_pred = out_b["proposals"].float()          # (N_b, 64, 8, 3)
                j_phys = out_b["j_phys"].float()               # (N_b, 64)
                total_utility = out_b["total_utility"].float() # (N_b, 64)
                expected_q = out_b["expected_q"].float()       # (N_b, 64)

                # (a) Level 1: Disco103 meta-target pi_hat Top-K elite & optimal trajectory refinement
                pi_probs = F.softmax(pi_hat_seq.float(), dim=-1).reshape(N_b, 64)
                k_el = min(int(top_k_elite), 64)
                topk_vals, topk_idx = torch.topk(pi_probs, k=k_el, dim=-1)
                elite_weights = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-6)
                elite_obj = torch.gather(total_utility + 0.25 * expected_q, dim=-1, index=topk_idx)
                loss_elite = -((elite_weights * elite_obj).sum(dim=-1) * flat_valid_b).sum() / flat_valid_denom

                # (b) Level 2: World4Scorer all-64 multimodal physical self-improvement
                loss_multimodal = -0.15 * (j_phys.mean(dim=-1) * flat_valid_b).sum() / flat_valid_denom

                # (c) Level 3: Dynamic Scene-Conditional Mode-Slot Trust Tube (frozen ref G_theta0)
                with torch.no_grad():
                    tau_ref = self.model.forward_ref_proposals(
                        flat_obs_b["scene_features"], flat_obs_b["ego_status"]
                    ).float()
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
                    0.5 * ((elite_weights * elite_inert_pen).sum(dim=-1) * flat_valid_b).sum() / flat_valid_denom
                )

                loss_path_b = loss_elite + loss_multimodal + loss_trust + loss_inertial

            loss_path_b.backward()
            gnorm_b = torch.nn.utils.clip_grad_norm_(self.gen_params, 2.0)
            if torch.isfinite(gnorm_b):
                self.opt_path_b.step()
            else:
                self.opt_path_b.zero_grad(set_to_none=True)

            logs.update(
                loss_path_b=float(loss_path_b.detach()),
                loss_elite=float(loss_elite.detach()),
                loss_multimodal=float(loss_multimodal.detach()),
                loss_trust=float(loss_trust.detach()),
                loss_inertial=float(loss_inertial.detach()),
                gnorm_b=float(gnorm_b.detach()),
            )

        # 3. Polyak EMA Target Network Update (coeff = 0.9)
        coeff = float(self.hyper_params["target_params_coeff"])
        with torch.no_grad():
            for p_tgt, p_on in zip(self.target_model.parameters(), self.model.parameters()):
                p_tgt.data.mul_(coeff).add_(p_on.data, alpha=1.0 - coeff)

        return logs
