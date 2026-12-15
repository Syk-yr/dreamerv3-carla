#!/usr/bin/env python3
"""bench2drive/disco_multi_env_server.py

Centralized Single-GPU Inference & Multi-Environment DiscoRL Learner Server.
"""
import argparse
import json
from multiprocessing.connection import Listener
import os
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
from route_target import TARGET_DIM  # noqa: E402
from w4s_disco_model import (  # noqa: E402
    World4ScorerDiscoModel,
    build_truncated_behaviour_logits,
)
from disco_w4s_learner import (  # noqa: E402
    DiscoWorld4ScorerLearner,
    FIXED_PROGRESS_REF_SPEED,
    MultiEnvCausalBufferPool,
)

MODEL_W, MODEL_H = 1148, 672
_MEAN = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(1, 1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(1, 1, 3, 1, 1)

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


class CentralDiscoWorld4ScorerServer:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = cfg
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()

        self.num_envs = int(cfg.get("num_envs", 4))
        self.unroll_length = int(cfg.get("unroll_length", 16))
        self.batch_size = int(cfg.get("batch_size", 4))
        self.explore_topk = int(cfg.get("explore_topk", 8))
        self.path_a_repeats = int(cfg.get("path_a_repeats", 2))
        self.save_every_updates = int(cfg.get("save_every_updates", 10))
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
        self.learner = DiscoWorld4ScorerLearner(
            model=self.model,
            disco_ckpt_path=disco_ckpt,
            vocab_npz_path=vocab_npz,
            device=str(self.dev),
            warmup_steps=int(cfg.get("warmup_steps", 200)),
            lr_scorer=float(cfg.get("lr_scorer", 5e-5)),
            lr_disco_heads=float(cfg.get("lr_disco_heads", 3e-4)),
            lr_generator=float(cfg.get("lr_generator", 1e-5)),
            use_bf16=True,
            path_b_max_bs=int(cfg.get("path_b_max_bs", 1)),
        )
        self.pool = MultiEnvCausalBufferPool(
            num_envs=self.num_envs,
            unroll_length=self.unroll_length,
            max_segments_per_env=int(cfg.get("max_segments_per_env", 24)),
            max_route_pts=int(cfg.get("max_route_pts", 32)),
        )
        self.pending_records: Dict[int, Dict[str, Any]] = {}
        self.active_episode_ids: Dict[int, str] = {}
        self.running = True
        vram_mb = torch.cuda.memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0
        print(
            f"[central-server] Loaded {init_ckpt} on {self.dev} "
            f"(step={self.learner.step_count}, VRAM={vram_mb:.1f} MB, num_envs={self.num_envs})",
            flush=True,
        )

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
        with self.lock:
            env_id = int(req.get("env_id", 0))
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
                    n_new = self.pool.push_step(env_id, prev_rec)
                    if n_new > 0 and self.pool.total_segments() >= 1:
                        self._run_updates()

            # 2. Extract visual cache & run policy forward pass in eval mode
            self.model.eval()
            img_t = self._preprocess_rgb(req["rgb_images"])
            ego_vec = torch.from_numpy(req["ego_status"]).to(self.dev).unsqueeze(0)
            route_pts = torch.from_numpy(req["route_pts"]).to(self.dev).unsqueeze(0)
            route_mask = torch.from_numpy(req["route_mask"]).to(self.dev).unsqueeze(0)
            prev_plan_ego = torch.from_numpy(req["prev_plan_ego"]).to(self.dev).unsqueeze(0)
            has_prev = torch.tensor([bool(req["has_prev"])], dtype=torch.bool, device=self.dev)

            env_temp = ENV_TEMP_SCHEDULE.get(
                env_id % len(ENV_TEMP_SCHEDULE),
                float(self.cfg.get("explore_temp", 0.5)),
            )

            with torch.no_grad():
                scene_feats, front_dino = self.model.extract_visual_cache(img_t)
                obs_t = {
                    "scene_features": scene_feats,
                    "ego_status": ego_vec,
                    "route_pts": route_pts,
                    "route_mask": route_mask,
                    "prev_plan_ego": prev_plan_ego,
                    "has_prev": has_prev,
                }
                out = self.model.forward_flat(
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
                    "pose": req["pose"].astype(np.float32),
                    "scene_features": scene_feats[0].float().cpu().numpy(),
                    "front_dino": front_dino[0].float().cpu().numpy(),
                    "ego_status": req["ego_status"].astype(np.float32),
                    "route_pts": req["route_pts"].astype(np.float32),
                    "route_mask": req["route_mask"].astype(bool),
                    "route_ref_traj": req["route_ref_traj"].astype(np.float32),
                    "prev_plan_ego": req["prev_plan_ego"].astype(np.float32),
                    "has_prev": bool(req["has_prev"]),
                    "action": np.int64(bi),
                    "action_prob": np.float32(action_prob),
                    "executed_traj": props[bi].astype(np.float32).copy(),
                    "policy_version": int(self.learner.step_count),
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
                "action_prob": action_prob,
                "safe_ref_speed": safe_ref_speed,
            }

    def handle_finish_episode(self, req: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            env_id = int(req.get("env_id", 0))
            ep_id = req.get("episode_id")
            active_ep = self.active_episode_ids.get(env_id)
            if ep_id is not None and active_ep is not None and ep_id != active_ep:
                return {"status": "ignored_stale_episode", "total_segments": self.pool.total_segments()}

            attribute_to_prev = bool(req.get("attribute_to_prev", False))
            final_reward = float(req.get("final_reward", 0.0))
            if attribute_to_prev:
                # Replan-boundary termination before newly planned action executed any physics tick:
                # discard unexecuted pending_record and amend the previous executed step.
                self.pending_records.pop(env_id, None)
                self.pool.amend_last_step_terminal(env_id, final_reward)
            elif env_id in self.pending_records:
                rec = self.pending_records.pop(env_id)
                rec["reward"] = np.float32(final_reward)
                rec["is_terminal"] = True
                self.pool.push_step(env_id, rec)
            n_flushed = self.pool.finish_episode(env_id)
            self.active_episode_ids.pop(env_id, None)
            if n_flushed > 0 and self.pool.total_segments() >= 1:
                self._run_updates()
                self._atomic_save()
            return {"status": "ok", "total_segments": self.pool.total_segments()}

    def _run_updates(self):
        t0 = time.time()
        logs = {}
        eff_bs = min(self.batch_size, max(1, self.pool.total_segments()))
        for r_idx in range(self.path_a_repeats):
            batch = self.pool.sample_stratified_batch(eff_bs, self.dev)
            is_last = r_idx == (self.path_a_repeats - 1)
            logs = self.learner.update_step(
                rollout_batch=batch,
                run_path_b=is_last and (self.learner.step_count >= self.learner.warmup_steps),
                top_k_elite=self.explore_topk,
            )
        dt = time.time() - t0
        vram_gb = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
        print(
            f"[central-disco update #{int(logs.get('step', 0))}] "
            f"active_envs={self.pool.active_env_ids()} "
            f"segs={self.pool.total_segments()} "
            f"pathA={logs.get('loss_path_a', 0.0):.4f} "
            f"disco={logs.get('loss_disco', 0.0):.4f} "
            f"out={logs.get('loss_out', 0.0):.4f} "
            f"fut={logs.get('loss_fut', 0.0):.4f} "
            f"q_cf={logs.get('loss_q_cf', 0.0):.4f} "
            f"pathB={logs.get('loss_path_b', 0.0):.4f} "
            f"peak_vram={vram_gb:.2f}GB ({dt:.2f}s)",
            flush=True,
        )
        if int(logs.get("step", 0)) % self.save_every_updates == 0:
            self._atomic_save()

    def _atomic_save(self):
        os.makedirs(os.path.dirname(self.save_ckpt_path), exist_ok=True)
        route_manifest = {}
        man_path = resolve_repo_path(
            self.cfg.get("routes_manifest", "leaderboard/data/bench2drive_rl_manifest.json")
        )
        if os.path.exists(man_path):
            try:
                with open(man_path, "r") as mf:
                    route_manifest = json.load(mf)
            except Exception:
                pass
        payload = self.model.export_checkpoint_payload(
            extra={
                "disco_step": self.learner.step_count,
                "learner_state": self.learner.export_learner_state(),
                "route_manifest": route_manifest,
            }
        )
        tmp = self.save_ckpt_path + ".tmp"
        torch.save(payload, tmp)
        os.replace(tmp, self.save_ckpt_path)
        print(
            f"[central-disco] saved stateful checkpoint (step={self.learner.step_count}) -> {self.save_ckpt_path}",
            flush=True,
        )

    def _client_thread(self, conn):
        conn_env_id = None
        conn_ep_id = None
        try:
            while self.running:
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
                elif cmd == "ping":
                    conn.send({"status": "alive", "step": self.learner.step_count})
                elif cmd == "shutdown":
                    self._atomic_save()
                    self.running = False
                    conn.send({"status": "shutting_down"})
                    break
        except Exception as e:
            print(f"[central-server] client thread error: {e}", flush=True)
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
        try:
            while self.running:
                conn = listener.accept()
                t = threading.Thread(target=self._client_thread, args=(conn,), daemon=True)
                t.start()
        finally:
            listener.close()
            if family == "AF_UNIX" and os.path.exists(address):
                os.remove(address)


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

    server = CentralDiscoWorld4ScorerServer(cfg)

    def _sig_handler(signum, frame):
        print("[central-server] Caught signal, saving checkpoint and exiting...", flush=True)
        server._atomic_save()
        os._exit(0)

    signal.signal(signal.SIGINT, _sig_handler)
    signal.signal(signal.SIGTERM, _sig_handler)
    server.serve(args.socket)


if __name__ == "__main__":
    main()
