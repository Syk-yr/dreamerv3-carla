#!/usr/bin/env python3
"""bench2drive/disco_multi_env_server.py

Centralized Single-GPU Inference & Multi-Environment DiscoRL Learner Server.
"""
import argparse
import copy
import queue
import socket
import traceback
import xml.etree.ElementTree as ET
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
import json
from multiprocessing.connection import Listener
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any, Dict

import numpy as np
import torch

_B2D = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_B2D)
_DINO = os.environ.get(
    "DINO_WEIGHTS",
    os.path.join(_REPO, "weights/vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors"),
)
for p in (_B2D, _REPO, os.path.join(_B2D, "b2d_agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

import model_config  # noqa: E402
import disco_dense as dense  # noqa: E402
from disco_rl.utils import tree_map  # noqa: E402
from disco_metrics import append_jsonl  # noqa: E402
from route_target import TARGET_DIM  # noqa: E402
from w4s_disco_model import (  # noqa: E402
    World4ScorerDiscoModel,
    build_truncated_behaviour_logits,
)
from disco_w4s_learner import (  # noqa: E402
    ATTENTION_BACKEND_LOCK,
    DiscoWorld4ScorerLearner,
    FIXED_PROGRESS_REF_SPEED,
    MultiEnvCausalBufferPool,
    _pack_segments_to_batch,
)

MODEL_W, MODEL_H = 1148, 672
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)

ENV_TEMP_SCHEDULE = {
    0: 0.45,
    1: 0.35,
    2: 0.60,
    3: 0.50,
}


def resolve_repo_path(p: str) -> str:
    """Deterministically resolve relative paths even when the target file does not exist yet."""
    if not p or os.path.isabs(p):
        return p
    if p.startswith(("bench2drive/", "disco_rl/", "leaderboard/", "navsim/", "weights/")):
        return os.path.join(_REPO, p)
    c_repo = os.path.join(_REPO, p)
    if os.path.exists(c_repo):
        return c_repo
    return os.path.join(_B2D, p)


def check_resume(cfg, model):
    """Never skip routes on the basis of a stale or unrelated learner."""
    if not (cfg.get("resume") and cfg.get("expected_train_sha256")):
        return
    if model.checkpoint_train_sha256 != cfg["expected_train_sha256"]:
        raise ValueError("Resume checkpoint belongs to a different training suite")
    state = model._loaded_learner_state
    if not state or not {"step_count", "opt_path_a", "opt_path_b", "target_w4s"} <= state.keys():
        raise ValueError("Missing learner state in the resume checkpoint")
    if state["step_count"] < cfg.get("completed_step", 0):
        raise ValueError("Checkpoint is older than the completed epoch record")


class CentralDiscoWorld4ScorerServer:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # Serialize actor access and per-environment book-keeping only.
        self.lock = threading.Lock()
        self.stopping = threading.Event()
        self.training = threading.Event()
        self.failure = None
        max_pending = int(cfg.get("max_pending_updates", 32))
        if max_pending < 1:
            raise ValueError("max_pending_updates must be positive")
        self.jobs = queue.Queue(maxsize=max_pending)
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint")
        self.write_future = None
        self.example_future = None
        self.example_paths = set()
        self.last_save = -1
        self.temp_schedule = cfg.get("env_temp_schedule", list(ENV_TEMP_SCHEDULE.values()))

        self.num_envs = int(cfg.get("num_envs", 3))
        self.unroll_length = int(cfg.get("unroll_length", 16))
        self.batch_size = int(cfg.get("batch_size", 4))
        self.explore_topk = int(cfg.get("explore_topk", 8))
        self.path_a_repeats = int(cfg.get("path_a_repeats", 2))
        self.save_every_updates = int(cfg.get("save_every_updates", 10))
        if min(self.num_envs, self.unroll_length, self.batch_size, self.path_a_repeats, self.save_every_updates) < 1:
            raise ValueError("Environment count, batch size, unroll length and update/save intervals must be positive")
        self.route_align_weight = float(cfg.get("route_align_weight", 4.0))
        self.inertial_weight = float(cfg.get("inertial_weight", 0.0))

        base_ckpt = resolve_repo_path(
            cfg.get("ckpt", "bench2drive/b2d_agent/weights/w4s_b2d_route_tp_ep14.ckpt")
        )
        disco_ckpt = resolve_repo_path(cfg.get("disco_ckpt", "disco_rl/checkpoint/disco_103.npz"))
        vocab_npz = resolve_repo_path(cfg.get("vocab_npz", "bench2drive/b2d_shapes.npz"))
        self.save_ckpt_path = resolve_repo_path(
            cfg.get("save_ckpt", "bench2drive/runs/disco_rl/w4s_disco_latest.ckpt")
        )

        init_ckpt = (
            self.save_ckpt_path
            if (cfg.get("resume", True) and os.path.exists(self.save_ckpt_path))
            else base_ckpt
        )

        m_cfg = model_config.build_b2d_config(_DINO, ego_status_dim=11 + TARGET_DIM)
        self.model = World4ScorerDiscoModel(m_cfg, base_ckpt_path=init_ckpt).to(self.dev)
        check_resume(cfg, self.model)
        self.learner = DiscoWorld4ScorerLearner.from_config(
            cfg,
            model=self.model,
            disco_ckpt_path=disco_ckpt,
            vocab_npz_path=vocab_npz,
            device=str(self.dev),
        )
        self.actor = copy.deepcopy(self.model).eval().requires_grad_(False)
        trained = {id(p) for p in self.learner.gen_params + self.learner.scorer_wm_params +
                   self.learner.disco_head_params}
        self._published_params = [(src, dst) for src, dst in zip(self.model.parameters(), self.actor.parameters())
                                  if id(src) in trained]
        self.actor_version = self.learner.step_count
        self.initial_step = self.actor_version
        self.epoch = 0
        self.skill_by_route = {}
        self.metrics = cfg.get("metrics_jsonl", self.save_ckpt_path + ".jsonl")
        self.infer_stream = None
        if self.dev.type == "cuda":
            self.infer_stream = torch.cuda.Stream(priority=-1)
            self.infer_stream.wait_stream(torch.cuda.current_stream())
        self.pool = MultiEnvCausalBufferPool(
            num_envs=self.num_envs,
            unroll_length=self.unroll_length,
            max_segments_per_env=int(cfg.get("max_segments_per_env", 24)),
            max_route_pts=int(cfg.get("max_route_pts", 32)),
        )
        self.pending_records: Dict[int, Dict[str, Any]] = {}
        self.active_episode_ids: Dict[int, str] = {}
        self.trainer = threading.Thread(target=self._train_loop, name="disco-learner", daemon=True)
        vram_mb = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0
        print(
            f"[central-server] Loaded {init_ckpt} on {self.dev} "
            f"(step={self.learner.step_count}, VRAM={vram_mb:.1f} MB, num_envs={self.num_envs})",
            flush=True,
        )

    def _actor_stream(self):
        return torch.cuda.stream(self.infer_stream) if self.infer_stream is not None else nullcontext()

    @torch.no_grad()
    def _publish(self):
        # Scorer training (and all optimiser mutations) finishes before copying.
        if self.infer_stream is not None:
            torch.cuda.current_stream().synchronize()
        with self.lock, self._actor_stream():
            for src, dst in self._published_params:
                dst.copy_(src)
            for src, dst in zip(self.model.buffers(), self.actor.buffers()):
                dst.copy_(src)
            if self.infer_stream is not None:
                self.infer_stream.synchronize()
            self.actor_version = self.learner.step_count

    def begin_epoch(self):
        """Called by the supervisor after flush and before spawning new workers."""
        with open(resolve_repo_path(self.cfg["routes_manifest"])) as f:
            info = json.load(f)
        if self.active_episode_ids or self.training.is_set() or not self.jobs.empty():
            raise RuntimeError("Cannot change epoch while training is active")
        self.epoch = int(info["epoch"])
        self.skill_by_route = {
            "RouteScenario_" + r.get("id"): r.find("scenarios/scenario").get("type")
            for r in ET.parse(resolve_repo_path(info["train_xml"])).iterfind("route")
        }
        enabled = self.learner.begin_epoch(self.epoch)
        print(f"[central-server] epoch={self.epoch} dense={enabled} step={self.actor_version}", flush=True)
        return {"epoch": self.epoch, "dense": enabled, "step": self.actor_version}

    def _enqueue_windows(self, env_id, count):
        for idx in range(-count, 0):
            # Hold references to the exact triggering window, even if the ring
            # evicts it while the GPU is busy. No tensor packing in the RPC.
            lag_limit = self.cfg.get("max_replay_lag")
            earliest = self.actor_version - int(lag_limit) if lag_limit is not None else None
            draw = None
            if self.learner.dense_enabled:
                draw = dense.draw_recent(self.pool, self.batch_size, env_id, idx, earliest,
                                         mix=self.cfg["dense"].get("replay_mix", .65))
                segments = draw.segments
            else:
                segments = self.pool.choose_segments(self.batch_size, env_id, idx, min_policy_version=earliest)
            try:
                self.jobs.put_nowait((env_id, segments, draw))
            except queue.Full as exc:
                raise RuntimeError("Learner queue full, refusing to silently drop rollout windows") from exc

    def _preprocess_rgb(self, rgb_uint8: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(rgb_uint8).to(self.dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0
        if x.shape[-2:] != (MODEL_H, MODEL_W):
            x = torch.nn.functional.interpolate(
                x, size=(MODEL_H, MODEL_W), mode="bicubic", align_corners=False, antialias=True
            )
        mean = _MEAN.to(self.dev)
        std = _STD.to(self.dev)
        return ((x.unsqueeze(0) - mean) / std).clamp(-5.0, 5.0)

    def _abort_incomplete_env_episode_locked(self, env_id: int) -> None:
        """Drop stale pending record & reset incomplete buffer staging for `env_id`
        so an abnormally disconnected or switched route can NEVER stitch into the next route.
        """
        self.pending_records.pop(env_id, None)
        self.active_episode_ids.pop(env_id, None)
        self.pool.reset_incomplete_episode(env_id)

    def handle_step(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """Process one 2Hz replan request from CARLA worker `env_id`."""
        started = time.monotonic()
        during_update = self.training.is_set()
        during_write = self.write_future is not None and not self.write_future.done()
        with self.lock, self._actor_stream():
            lock_wait = time.monotonic() - started
            if self.stopping.is_set():
                raise ConnectionAbortedError("Server stopping")
            env_id = int(req.get("env_id", 0))
            if not 0 <= env_id < self.num_envs:
                raise ValueError(f"Invalid environment {env_id}")
            mode = req.get("mode", "train")
            ep_id = req.get("episode_id")
            is_first = bool(req.get("is_first_step", False))

            # 0. Guard against abnormal worker disconnect / episode switch without finish_episode
            if mode == "train":
                prev_ep = self.active_episode_ids.get(env_id)
                if is_first or (ep_id is not None and prev_ep is not None and ep_id != prev_ep):
                    self._abort_incomplete_env_episode_locked(env_id)
                if ep_id is not None:
                    self.active_episode_ids[env_id] = str(ep_id)

            # 1. Close out previous pending step for this env_id ONLY if it belongs to the same episode
            if mode == "train" and env_id in self.pending_records and req.get("has_prev_reward", False):
                prev_rec = self.pending_records.pop(env_id)
                if ep_id is None or prev_rec.get("episode_id") == ep_id:
                    prev_rec["reward"] = np.float32(req.get("prev_reward", 0.0))
                    prev_rec["is_terminal"] = False
                    prev_rec["safety_event"] = bool(req.get("safety_event"))
                    prev_rec["progress_blocked"] |= bool(req["prev_blocked"])
                    prev_rec["wait_waived"] = bool(req["wait_waived"])
                    n_new = self.pool.push_step(env_id, prev_rec)
                    self._enqueue_windows(env_id, n_new)

            # 2. Extract visual cache & run policy forward pass in eval mode
            img_t = self._preprocess_rgb(req["rgb_images"])
            ego_vec = torch.from_numpy(req["ego_status"]).to(self.dev).unsqueeze(0)
            route_pts = torch.from_numpy(req["route_pts"]).to(self.dev).unsqueeze(0)
            route_mask = torch.from_numpy(req["route_mask"]).to(self.dev).unsqueeze(0)
            prev_plan_ego = torch.from_numpy(req["prev_plan_ego"]).to(self.dev).unsqueeze(0)
            has_prev = torch.tensor([bool(req["has_prev"])], dtype=torch.bool, device=self.dev)

            env_temp = float(self.temp_schedule[env_id % len(self.temp_schedule)]
                             if self.temp_schedule else self.cfg.get("explore_temp", 0.5))

            with ATTENTION_BACKEND_LOCK, torch.no_grad():
                scene_feats, front_dino = self.actor.extract_visual_cache(img_t)
                obs_t = {
                    "scene_features": scene_feats,
                    "ego_status": ego_vec,
                    "route_pts": route_pts,
                    "route_mask": route_mask,
                    "prev_plan_ego": prev_plan_ego,
                    "has_prev": has_prev,
                }
                out = self.actor.forward_flat(
                    obs_t,
                    detach_traj=True,
                    diag_grad_self_attn=False,
                    temperature=env_temp if mode == "train" else 1.0,
                    route_align_weight=self.route_align_weight,
                    inertial_weight=self.inertial_weight,
                )

            props = out["proposals"][0].float().cpu().numpy()        # (64, 8, 3)
            logits_t = out["logits"][0].float()                      # (64,)
            utility_np = out["total_utility"][0].float().cpu().numpy()
            if not (np.isfinite(props).all() and np.isfinite(utility_np).all()):
                raise FloatingPointError(f"Non-finite action in env {env_id}")
            safe_ref_speed = FIXED_PROGRESS_REF_SPEED

            if mode == "train":
                beh_logits_t = build_truncated_behaviour_logits(logits_t, self.explore_topk)
                probs = torch.softmax(beh_logits_t, dim=-1)
                bi = int(torch.multinomial(probs, 1).item())
                action_prob = float(probs[bi].item())
            else:
                beh_logits_t = logits_t
                bi = int(np.argmax(utility_np))
                action_prob = 1.0

            # 3. Stage step record with exact truncated behaviour_logits, executed_traj, and policy_version
            if mode == "train":
                self.pending_records[env_id] = {
                    "episode_id": ep_id,
                    "route_id": req.get("route_id"),
                    "town": req.get("town"),
                    "during_update": during_update,
                    "during_write": during_write,
                    "lock_wait_ms": 1e3 * lock_wait,
                    "pose": req["pose"].astype(np.float32),
                    "scene_features": scene_feats[0].float().cpu().numpy(),
                    "front_dino": front_dino[0].float().cpu().numpy(),
                    "ego_status": req["ego_status"].astype(np.float32),
                    "route_pts": req["route_pts"].astype(np.float32),
                    "route_mask": req["route_mask"].astype(bool),
                    "temperature": np.float32(env_temp),
                    "progress_blocked": bool(req["progress_blocked"]),
                    "prev_greedy_ego": req["prev_greedy_ego"].astype(np.float32),
                    "prev_plan_ego": req["prev_plan_ego"].astype(np.float32),
                    "has_prev": bool(req["has_prev"]),
                    "action": np.int64(bi),
                    "action_prob": np.float32(action_prob),
                    "executed_traj": props[bi].astype(np.float32).copy(),
                    "policy_version": self.actor_version,
                    "behaviour_logits": beh_logits_t.cpu().numpy(),
                    "reward": np.float32(0.0),
                    "is_terminal": False,
                    "is_first_step": is_first,
                    "is_valid_transition": True,
                    "world_actors": req.get("world_actors", []),
                    "drivable_patch": req["drivable_patch"].astype(np.uint8),
                    "drivable_valid": bool(req.get("drivable_valid", False)),
                }

            return {
                "selected_idx": bi,
                "selected_traj": props[bi],
                "greedy_traj": props[int(np.argmax(utility_np))],
                "policy_version": self.actor_version,
                "action_prob": action_prob,
                "safe_ref_speed": safe_ref_speed,
            }

    def handle_finish_episode(self, req: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            if self.stopping.is_set():
                raise ConnectionAbortedError("Server stopping")
            env_id = int(req.get("env_id", 0))
            if not 0 <= env_id < self.num_envs:
                raise ValueError(f"Invalid environment {env_id}")
            ep_id = req.get("episode_id")
            active_ep = self.active_episode_ids.get(env_id)
            if ep_id is not None and active_ep is not None and ep_id != active_ep:
                return {"status": "ignored_stale_episode", "total_segments": self.pool.total_segments()}

            attribute_to_prev = bool(req.get("attribute_to_prev", False))
            final_reward = float(req.get("final_reward", 0.0))
            n_new = 0
            if attribute_to_prev:
                # Replan-boundary termination before newly planned action executed any physics tick:
                # discard unexecuted pending_record and amend the previous executed step.
                self.pending_records.pop(env_id, None)
                self.pool.amend_last_step_terminal(env_id, final_reward, bool(req["prev_blocked"]),
                                                   bool(req.get("safety_event")))
            elif env_id in self.pending_records:
                rec = self.pending_records.pop(env_id)
                rec["reward"] = np.float32(final_reward)
                rec["is_terminal"] = True
                rec["safety_event"] = bool(req.get("safety_event"))
                rec["progress_blocked"] |= bool(req["prev_blocked"])
                rec["wait_waived"] = bool(req["wait_waived"])
                n_new = self.pool.push_step(env_id, rec)
            n_flushed = self.pool.finish_episode(env_id)
            self.active_episode_ids.pop(env_id, None)
            self._enqueue_windows(env_id, n_new + n_flushed)
            return {"status": "ok", "total_segments": self.pool.total_segments()}

    def _save_training_examples(self, segment):
        """A small training-only diagnostic set, never an evaluation source.

        At most one record per route and kind, chosen before any learned
        predictions are inspected. No image data or test observations.
        """
        route = segment[0]["route_id"]
        folder = Path(self.metrics).parent / f"epoch_{self.epoch:03d}" / "training_examples"
        fields = ("scene_features", "ego_status", "route_pts", "route_mask", "has_prev", "prev_plan_ego",
                  "reactive_boxes", "reactive_bmask", "reactive_step_mask", "realized_ego_traj",
                  "drivable_patch", "drivable_valid", "progress_valid", "stop_in_window", "event_ahead")
        for step in segment[:-1]:
            if not step["is_valid_transition"] or not step["reactive_step_mask"][:dense.HORIZON].all():
                continue
            if step["event_ahead"]:
                kind = "event"
            elif step["stop_in_window"]:
                kind = "stop"
            elif step["close_pass"]:
                kind = "close"
            elif np.linalg.norm(step["realized_ego_traj"][dense.HORIZON - 1, :2]) > 3.:
                kind = "motion"
            else:
                continue
            dest = folder / f"{route}_{kind}.npz"
            if dest in self.example_paths:
                continue
            self.example_paths.add(dest)
            if dest.exists():
                continue
            if self.example_future is not None:
                self.example_future.result()
            data = {k: step[k] for k in fields}
            data.update(valid_transition=True, policy_version=step["policy_version"],
                        route=route, skill=self.skill_by_route[route], kind=kind)
            self.example_future = self.writer.submit(self._write_example, dest, data)

    @staticmethod
    def _write_example(dest, data):
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".part")
        with tmp.open("wb") as stream:
            np.savez(stream, **data)
        os.replace(tmp, dest)

    def _run_updates(self, env_id, segments, draw=None):
        start = time.monotonic()
        first = segments[0][0]
        route = first.get("route_id")
        context = None
        batch = _pack_segments_to_batch(segments, self.unroll_length, self.dev)
        if draw is not None:
            if self.cfg["dense"].get("save_training_examples", False):
                self._save_training_examples(segments[0])
            batch["draw_coefficient"] = torch.tensor(draw.coefficients, device=self.dev)[None, :]
            context = dict(route=route, skill=self.skill_by_route[route],
                           max_replay_lag=int(self.cfg.get("max_replay_lag", 24)))
        fresh = self.learner.latest_batch(batch)
        for repeat in range(self.path_a_repeats):
            last = repeat == self.path_a_repeats - 1
            logs = self.learner.update_step(
                rollout_batch=batch, on_policy_batch=fresh,
                run_path_b=last and self.learner.step_count >= self.learner.warmup_steps,
                top_k_elite=self.explore_topk, dense_context=context if repeat == 0 else None,
            )
            step = self.learner.step_count
            if last:
                self._publish()
            logs.update(kind="update", env_id=env_id, step=step, pending=self.jobs.qsize(),
                        batch_envs=[int(seg[0]["env_id"]) for seg in segments],
                        temperature=float(batch["temperature"][0, 0]),
                        elapsed_s=round(time.monotonic() - start, 4))
            if self.dev.type == "cuda":
                logs["cuda_allocated_mb"] = round(torch.cuda.memory_allocated() / 2**20, 1)
                logs["cuda_reserved_mb"] = round(torch.cuda.memory_reserved() / 2**20, 1)
                logs["cuda_peak_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
            if repeat == 0:
                logged = [row for row in segments[0][:-1] if row["is_valid_transition"]]
                logs["fresh"] = dict(
                    self.learner.window_metrics(batch),
                    reward_sum=sum(float(r["reward"]) for r in logged),
                    reward_min=min(float(r["reward"]) for r in logged),
                    static_obstacle_steps=sum(any(a.get("static") for a in r["world_actors"]) for r in logged),
                    low_speed_steps=sum(float(np.linalg.norm(r["ego_status"][3:5])) < .25 for r in logged),
                    rpc_during_update=sum(r["during_update"] for r in logged),
                    rpc_during_write=sum(r["during_write"] for r in logged),
                    max_actor_wait_ms=round(max(r["lock_wait_ms"] for r in logged), 3),
                )
            logs.update(route_id=route, episode_id=first.get("episode_id"), skill=self.skill_by_route.get(route),
                        town=first.get("town"), repeat=repeat, epoch=self.epoch, dense=self.learner.dense_enabled)
            if draw is not None:
                logs["replay_draw"] = draw.stats
                logs["window_ids"] = [s[0]["window_id"] for s in segments]
                logs["window_priority"] = [dense.window_info(s)[1] for s in segments]
                logs["window_uses"] = [dense.window_info(s)[0] for s in segments]
                logs["window_coefficients"] = draw.coefficients
            append_jsonl(self.metrics, logs)
            if step % self.save_every_updates == 0:
                self._schedule_save()
        print(f"[update {step}] env={env_id} A={logs['loss_path_a']:.4f} "
              f"B={logs.get('loss_path_b', 0):.4f} rho={logs['rho_mean']:.3f} "
              f"pending={self.jobs.qsize()} elapsed={logs['elapsed_s']}s", flush=True)

    def _schedule_save(self):
        step = self.learner.step_count
        if step == self.last_save or step == self.initial_step:
            return
        if self.write_future is not None:
            self.write_future.result()  # bound host RAM to one checkpoint in flight
        path = resolve_repo_path(self.cfg.get("routes_manifest", "leaderboard/data/bench2drive_rl_manifest.json"))
        with open(path) as f:
            manifest = json.load(f)
        # Optimiser state_dict tensors alias live parameters/moments. Freeze
        # them on the trainer thread before handing ownership to the writer.
        state = self.learner.export_learner_state()
        state = tree_map(lambda x: x.detach().to("cpu", copy=True) if torch.is_tensor(x) else x, state)
        payload = self.model.export_checkpoint_payload(extra={
            "disco_step": step, "learner_state": state, "route_manifest": manifest,
            "policy_config": dict(residual_cap=self.model.residual_cap, route_align_weight=self.route_align_weight,
                                  inertial_weight=self.inertial_weight,
                                  max_route_pts=int(self.cfg.get("max_route_pts", 32))),
            "replay_policy": "current_pool_recorded_action_rescore",
        })
        if self.dev.type == "cpu":
            payload = copy.deepcopy(payload)
        self.write_future = self.writer.submit(self._atomic_save, payload)
        self.last_save = step

    def _atomic_save(self, payload):
        os.makedirs(os.path.dirname(self.save_ckpt_path), exist_ok=True)
        tmp = self.save_ckpt_path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, self.save_ckpt_path)
        print(f"[checkpoint] step={payload['disco_step']} -> {self.save_ckpt_path}", flush=True)

    def _train_loop(self):
        job = None
        try:
            while True:
                job = self.jobs.get()
                if job is None or isinstance(job, Future):
                    self._schedule_save()
                    if self.write_future is not None:
                        self.write_future.result()
                    if self.example_future is not None:
                        self.example_future.result()
                    if job is None:
                        return
                    job.set_result({"status": "flushed", "step": self.learner.step_count})
                else:
                    self.training.set()
                    try:
                        self._run_updates(*job)
                    finally:
                        self.training.clear()
        except BaseException as exc:
            self.failure = exc
            traceback.print_exc()
            if isinstance(job, Future):
                job.set_exception(exc)
            self.stopping.set()

    def flush(self):
        done = Future()
        self.jobs.put(done, timeout=30)
        while not done.done():
            if self.failure is not None:
                raise RuntimeError("Learner failed") from self.failure
            if self.stopping.wait(0.1) and not done.done():
                raise ConnectionAbortedError("Server stopped during flush")
        return done.result()

    def _client_thread(self, conn):
        conn_env_id = None
        conn_ep_id = None
        try:
            while not self.stopping.is_set():
                try:
                    msg = conn.recv()
                except EOFError:
                    break
                cmd = msg.get("cmd", "")
                if cmd == "step":
                    conn_env_id = int(msg.get("env_id", 0))
                    conn_ep_id = msg.get("episode_id")
                    conn.send(self.handle_step(msg))
                elif cmd == "finish_episode":
                    conn.send(self.handle_finish_episode(msg))
                    conn_ep_id = None
                elif cmd == "begin_epoch":
                    conn.send(self.begin_epoch())
                elif cmd == "ping":
                    conn.send({"status": "alive", "step": self.actor_version})
                elif cmd == "flush":
                    conn.send(self.flush())
                elif cmd == "shutdown":
                    conn.send({"status": "shutting_down"})
                    self.stopping.set()
                    break
                else:
                    raise ValueError(f"Unknown RPC {cmd}")
        except (EOFError, ConnectionError):
            pass
        except Exception as e:
            traceback.print_exc()
            self.failure = e
            self.stopping.set()
        finally:
            if conn_env_id is not None and conn_ep_id is not None:
                with self.lock:
                    if self.active_episode_ids.get(conn_env_id) == conn_ep_id:
                        print(
                            f"[central-server] Worker env={conn_env_id} disconnected mid-episode "
                            f"({conn_ep_id}); resetting incomplete staging buffer.",
                            flush=True,
                        )
                        self._abort_incomplete_env_episode_locked(conn_env_id)
            conn.close()

    def serve(self, address: str):
        if not address.startswith("127.0.0.1:") and os.path.exists(address):
            os.remove(address)
        family = "AF_INET" if address.startswith("127.0.0.1:") else "AF_UNIX"
        bind_addr = (
            ("127.0.0.1", int(address.split(":")[1]))
            if family == "AF_INET"
            else address
        )
        listener = Listener(bind_addr, family=family, backlog=16)
        print(f"[central-server] Listening on {address} (family={family})", flush=True)
        listener._listener._socket.settimeout(0.5)
        self.trainer.start()
        try:
            while not self.stopping.is_set():
                try:
                    conn = listener.accept()
                except socket.timeout:
                    continue
                threading.Thread(target=self._client_thread, args=(conn,), daemon=True).start()
        finally:
            self.stopping.set()
            listener.close()
            # Finish any in-flight step first, then let the trainer acquire the
            # actor lock to publish while we wait for queue capacity.
            with self.lock:
                pass
            while self.trainer.is_alive():
                try:
                    self.jobs.put(None, timeout=1)
                    break
                except queue.Full:
                    continue
            self.trainer.join()
            self.writer.shutdown(wait=True)
        if self.failure is not None:
            raise RuntimeError("Central server failed") from self.failure


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--config",
        default=os.path.join(_B2D, "b2d_agent", "disco_config.json"),
    )
    ap.add_argument("--socket", default="/tmp/disco_w4s_server.sock")
    args = ap.parse_args()

    with open(args.config, "r") as f:
        cfg = json.load(f)

    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)
    server = CentralDiscoWorld4ScorerServer(cfg)

    def _sig_handler(signum, frame):
        server.stopping.set()

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)
    server.serve(args.socket)


if __name__ == "__main__":
    main()
