#!/usr/bin/env python3
"""Build ID-tracked 24-agent World Model sidecar aligned row-for-row with ``samples.jsonl``.

STRICTLY ZERO RGB IMAGES: uses only ``anno/*.json.gz`` privileged actor geometry & kinematics.

Output ``agent_wm_sidecar.npz``:
  * ``agent_cur``:      ``(N, 24, 11)`` float16 in ego ``t=0`` math frame (+x fwd, +y left, +yaw CCW):
                        ``[rx, ry, cos_y, sin_y, vx, vy, half_len, half_wid, is_veh, is_walk, is_moving]``
  * ``agent_cur_mask``: ``(N, 24)`` bool
  * ``agent_fut``:      ``(N, 24, 8, 3)`` float16 — exact ID-tracked future ``(fx, fy, fyaw)`` at ``t + 5..40``
  * ``agent_fut_mask``: ``(N, 24, 8)`` bool
"""
import argparse
import gzip
import json
import math
import os
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

STRIDE = 5
FUT_STEPS = 8
MAX_AGENTS = 24
RADIUS_CUR = 50.0
RADIUS_FUT = 85.0
FEAT_DIM = 11


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _load_anno(path: str) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def _ego_xy_math(a: dict) -> Tuple[float, float]:
    for b in a.get("bounding_boxes", ()):
        if b.get("class") == "ego_vehicle":
            c = b["center"]
            return float(c[0]), -float(c[1])
    return float(a["x"]), -float(a["y"])


def _ego_heading_math(a: dict) -> float:
    return math.pi / 2.0 - float(a["theta"])


def _do_clip(job: Tuple[str, str, List[Tuple[int, int]]]):
    raw_root, clip, items = job
    anno_dir = os.path.join(raw_root, clip, "anno")
    cache: Dict[int, Optional[dict]] = {}

    def get_anno(frame_t: int) -> Optional[dict]:
        if frame_t not in cache:
            p = os.path.join(anno_dir, f"{frame_t:05d}.json.gz")
            cache[frame_t] = _load_anno(p) if os.path.isfile(p) else None
        return cache[frame_t]

    out = []
    for sample_idx, t in items:
        cur = np.zeros((MAX_AGENTS, FEAT_DIM), dtype=np.float16)
        cmask = np.zeros((MAX_AGENTS,), dtype=bool)
        fut = np.zeros((MAX_AGENTS, FUT_STEPS, 3), dtype=np.float16)
        fmask = np.zeros((MAX_AGENTS, FUT_STEPS), dtype=bool)

        a0 = get_anno(t)
        if a0 is None:
            out.append((sample_idx, cur, cmask, fut, fmask))
            continue

        x0, y0 = _ego_xy_math(a0)
        th0 = _ego_heading_math(a0)
        c0, s0 = math.cos(th0), math.sin(th0)

        # Optional t-1 frame for finite-difference velocity fallback when speed is missing.
        a_prev = get_anno(t - 1) if t >= 1 else None
        prev_map: Dict[str, Tuple[float, float]] = {}
        if a_prev is not None:
            for b in a_prev.get("bounding_boxes", ()):
                if b.get("class") in ("vehicle", "walker") and b.get("id") is not None:
                    prev_map[str(b["id"])] = (float(b["center"][0]), -float(b["center"][1]))

        cands = []
        for b in a0.get("bounding_boxes", ()):
            cls = b.get("class")
            if cls not in ("vehicle", "walker"):
                continue
            ext = b.get("extent") or [0.0, 0.0, 0.0]
            hl, hw = float(ext[0]), float(ext[1])
            if hl <= 0.0 or hw <= 0.0 or max(hl, hw) > 15.0:
                continue
            wx, wy = float(b["center"][0]), -float(b["center"][1])
            dx, dy = wx - x0, wy - y0
            rx, ry = c0 * dx + s0 * dy, -s0 * dx + c0 * dy
            d2 = rx * rx + ry * ry
            if d2 > RADIUS_CUR * RADIUS_CUR:
                continue
            yaw_carla_deg = float((b.get("rotation") or [0.0, 0.0, 0.0])[2])
            byaw = _wrap(-math.radians(yaw_carla_deg) - th0)
            aid = str(b.get("id")) if b.get("id") is not None else None

            raw_spd = b.get("speed", None)
            if raw_spd is not None and math.isfinite(float(raw_spd)):
                spd = float(raw_spd)
                vx = spd * math.cos(byaw)
                vy = spd * math.sin(byaw)
            elif aid is not None and aid in prev_map:
                px, py = prev_map[aid]
                wvx, wvy = (wx - px) / 0.1, (wy - py) / 0.1
                vx = c0 * wvx + s0 * wvy
                vy = -s0 * wvx + c0 * wvy
                spd = math.hypot(vx, vy)
            else:
                vx, vy, spd = 0.0, 0.0, 0.0

            is_veh = 1.0 if cls == "vehicle" else 0.0
            is_walk = 1.0 if cls == "walker" else 0.0
            is_mov = 1.0 if spd > 0.3 else 0.0
            cands.append((d2, aid, rx, ry, math.cos(byaw), math.sin(byaw), vx, vy, hl, hw, is_veh, is_walk, is_mov))

        cands.sort(key=lambda z: z[0])
        selected = cands[:MAX_AGENTS]
        aid_to_slot: Dict[str, int] = {}
        for slot, row in enumerate(selected):
            _, aid, rx, ry, cy, sy, vx, vy, hl, hw, is_veh, is_walk, is_mov = row
            cur[slot] = np.array([rx, ry, cy, sy, vx, vy, hl, hw, is_veh, is_walk, is_mov], dtype=np.float16)
            cmask[slot] = True
            if aid is not None:
                aid_to_slot[aid] = slot

        if aid_to_slot:
            for k in range(1, FUT_STEPS + 1):
                ak = get_anno(t + STRIDE * k)
                if ak is None:
                    continue
                for b in ak.get("bounding_boxes", ()):
                    aid = str(b.get("id")) if b.get("id") is not None else None
                    if aid is None or aid not in aid_to_slot:
                        continue
                    slot = aid_to_slot[aid]
                    wx, wy = float(b["center"][0]), -float(b["center"][1])
                    dx, dy = wx - x0, wy - y0
                    fx, fy = c0 * dx + s0 * dy, -s0 * dx + c0 * dy
                    if fx * fx + fy * fy > RADIUS_FUT * RADIUS_FUT:
                        continue
                    yaw_carla_deg = float((b.get("rotation") or [0.0, 0.0, 0.0])[2])
                    fyaw = _wrap(-math.radians(yaw_carla_deg) - th0)
                    fut[slot, k - 1] = np.array([fx, fy, fyaw], dtype=np.float16)
                    fmask[slot, k - 1] = True

        out.append((sample_idx, cur, cmask, fut, fmask))
    return out


def build_agent_wm_sidecar(raw_root: str, samples_jsonl: str, out_npz: str, workers: int = 32):
    t0 = time.time()
    rows = [json.loads(line) for line in open(samples_jsonl, encoding="utf-8")]
    n = len(rows)
    by_clip: Dict[str, List[Tuple[int, int]]] = {}
    for i, r in enumerate(rows):
        by_clip.setdefault(r["clip"], []).append((i, int(r["t"])))
    jobs = [(raw_root, clip, by_clip[clip]) for clip in sorted(by_clip)]

    agent_cur = np.zeros((n, MAX_AGENTS, FEAT_DIM), dtype=np.float16)
    agent_cur_mask = np.zeros((n, MAX_AGENTS), dtype=bool)
    agent_fut = np.zeros((n, MAX_AGENTS, FUT_STEPS, 3), dtype=np.float16)
    agent_fut_mask = np.zeros((n, MAX_AGENTS, FUT_STEPS), dtype=bool)

    print(f"[agent-wm] Building ID-tracked sidecar for {n} samples ({len(jobs)} clips) with {workers} workers...", flush=True)
    with Pool(processes=workers) as pool:
        for ci, res in enumerate(pool.imap_unordered(_do_clip, jobs, chunksize=4), 1):
            for i, cur, cmask, fut, fmask in res:
                agent_cur[i] = cur
                agent_cur_mask[i] = cmask
                agent_fut[i] = fut
                agent_fut_mask[i] = fmask
            if ci % 200 == 0 or ci == len(jobs):
                print(f"[agent-wm] {ci}/{len(jobs)} clips ({time.time() - t0:.1f}s)", flush=True)

    out_p = Path(out_npz)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_p.with_suffix(".tmp.npz")
    np.savez(
        tmp_p,
        agent_cur=agent_cur,
        agent_cur_mask=agent_cur_mask,
        agent_fut=agent_fut,
        agent_fut_mask=agent_fut_mask,
    )
    os.replace(tmp_p, out_p)
    avg_cur = float(agent_cur_mask.sum(axis=1).mean())
    fut_cov = float(agent_fut_mask.sum()) / max(float(agent_cur_mask.sum() * FUT_STEPS), 1.0)
    walkers = int((agent_cur[..., 9] > 0.5).sum())
    print(
        f"[agent-wm] DONE in {time.time()-t0:.1f}s -> {out_p} ({out_p.stat().st_size/1e6:.1f} MB) | "
        f"avg_agents={avg_cur:.2f} fut_id_cov={fut_cov:.3f} walker_slots={walkers}",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=str, required=True)
    parser.add_argument("--samples-jsonl", type=str, required=True)
    parser.add_argument("--out-npz", type=str, required=True)
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()
    build_agent_wm_sidecar(args.raw_root, args.samples_jsonl, args.out_npz, workers=args.workers)


if __name__ == "__main__":
    main()
