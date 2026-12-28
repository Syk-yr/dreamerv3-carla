#!/usr/bin/env python3
"""Build full 1,100-clip Bench2Drive 0.0.4 offline 18ch 42m BEV + 10D HR state + 2D action cache.

Output per clip ``<clip>.npz`` (compressed):
  * ``bev_bits``: ``(T, 128, 128, 3)`` uint8 via ``np.packbits(bev > 0, axis=-1)``
                  (exact lossless recovery: ``np.unpackbits(bev_bits, axis=-1)[..., :18] * 255``)
  * ``state``:    ``(T, 10)`` float32 (exact HR-v2 RlBirdviewWrapper.process_obs 10D state)
  * ``action``:   ``(T, 2)`` float32  (exact 10Hz real ``[throttle - brake, steer]``)
  * ``frame_ids``:``(T,)`` int32      (exact anno frame indices)

Also writes ``manifest.json`` with per-clip frame counts, SHA-256 checksums, alignment check against
``samples.jsonl``, active semantic channel stats, total disk size, and wall-clock build time.
"""
import argparse
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PACK_ROOT = Path(__file__).resolve().parents[1]
REF_MAPS = Path("/home/syk/.config/orca/chat-scratch/ed814c11696f208ea3492fa192ca5c08/hr_v2_ref/maps")
LOCAL_HR_MAPS = Path("/home/syk/workspace/HR/envs/carla_gym/core/obs_manager/birdview/maps")
STATIC_DIR = PACK_ROOT / "dino_drift_hr/assets/town_static_assets"
if str(PACK_ROOT) not in sys.path:
    sys.path.insert(0, str(PACK_ROOT))

from dino_drift_hr.b2d_bev_builder import (  # noqa: E402
    BEV_CHANNEL_NAMES,
    OfflineHRv2BEVBuilder,
    _extract_frame_entities_from_anno,
)

_TOWN_RE = re.compile(r"_(Town\d+(?:HD)?)_")
_WORKER_BUILDER = None


def _extract_town(clip: str) -> str:
    m = _TOWN_RE.search(clip)
    return m.group(1) if m else clip.split("_")[1]


def _init_worker(map_dirs: List[str], static_dir: str):
    global _WORKER_BUILDER
    _WORKER_BUILDER = OfflineHRv2BEVBuilder(
        map_dirs=[Path(d) for d in map_dirs],
        static_cache_dirs=[Path(static_dir)],
    )


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _reconstruct_route_carla(annos: List[dict]) -> np.ndarray:
    pts: List[Tuple[float, float]] = []
    for a in annos[::5]:
        nx, ny = float(a.get("x_command_near", a["x"])), float(a.get("y_command_near", a["y"]))
        if not pts or math.hypot(nx - pts[-1][0], ny - pts[-1][1]) > 1.5:
            pts.append((nx, ny))
    if annos:
        a_last = annos[-1]
        pts.append((float(a_last.get("x_command_far", a_last["x"])), float(a_last.get("y_command_far", a_last["y"]))))
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def _process_clip(job: Tuple[str, str, str]) -> Dict:
    raw_root_s, out_dir_s, clip = job
    clip_dir = Path(raw_root_s) / clip
    out_path = Path(out_dir_s) / f"{clip}.npz"
    town = _extract_town(clip)

    anno_files = sorted((clip_dir / "anno").glob("*.json.gz"))
    frame_ids = np.array([int(p.name[:5]) for p in anno_files], dtype=np.int32)
    annos = []
    for fp in anno_files:
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            annos.append(json.load(f))

    T = len(annos)
    route_carla = _reconstruct_route_carla(annos)
    builder = _WORKER_BUILDER
    builder.reset(town)
    if builder._static_cache is None:
        raise RuntimeError(f"Missing static asset cache for {town}")

    bev_bits = np.empty((T, 128, 128, 3), dtype=np.uint8)
    states = np.empty((T, 10), dtype=np.float32)
    actions = np.empty((T, 2), dtype=np.float32)
    active_counts = np.zeros(18, dtype=np.int64)

    cursor = 0
    for idx, a in enumerate(annos):
        ent = _extract_frame_entities_from_anno(a)
        pts = route_carla
        if len(pts) > 2:
            win = pts[cursor : min(len(pts), cursor + 120)]
            k = int(np.argmin(np.hypot(win[:, 0] - ent["ev_loc"][0], win[:, 1] - ent["ev_loc"][1])))
            cursor = cursor + k
            pts = pts[cursor:]
        bev, st = builder.step_anno(a, pts, channel_last=True)
        if not np.isfinite(st).all():
            raise ValueError(f"Non-finite state in {clip} frame {frame_ids[idx]}: {st}")
        acc_cmd = float(a.get("throttle", 0.0)) - float(a.get("brake", 0.0))
        steer = float(a.get("steer", 0.0))
        if not (math.isfinite(acc_cmd) and math.isfinite(steer)):
            raise ValueError(f"Non-finite action in {clip} frame {frame_ids[idx]}")
        mask_bin = (bev > 0).astype(np.uint8)
        bev_bits[idx] = np.packbits(mask_bin, axis=-1)
        states[idx] = st
        actions[idx, 0] = acc_cmd
        actions[idx, 1] = steer
        active_counts += mask_bin.any(axis=(0, 1)).astype(np.int64)

    tmp_path = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp_path, bev_bits=bev_bits, state=states, action=actions, frame_ids=frame_ids)
    os.replace(tmp_path, out_path)
    return {
        "clip": clip,
        "town": town,
        "frames": int(T),
        "min_frame": int(frame_ids[0]) if T else -1,
        "max_frame": int(frame_ids[-1]) if T else -1,
        "bytes": int(out_path.stat().st_size),
        "sha256": _sha256(out_path),
        "active_counts": active_counts.tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=str, default="/home/syk/workspace/planner-navsim/bench2drive/data/raw")
    parser.add_argument(
        "--samples-jsonl",
        type=str,
        default="/home/syk/workspace/planner-navsim/bench2drive/data/processed/samples.jsonl",
    )
    parser.add_argument(
        "--sidecar-npz",
        type=str,
        default="/home/syk/workspace/planner-navsim/bench2drive/data/processed/sidecar_route_tp.npz",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="/home/syk/workspace/planner-navsim/bench2drive/data/processed/hr_v2_bev18_cache",
    )
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clips = sorted(p.name for p in raw_root.iterdir() if p.is_dir() and (p / "anno").is_dir())
    print(f"[bev18-cache] Building cache for {len(clips)} clips using {args.workers} workers -> {out_dir}", flush=True)

    t0 = time.time()
    map_dirs = [str(REF_MAPS), str(LOCAL_HR_MAPS)]
    jobs = [(str(raw_root), str(out_dir), c) for c in clips]
    results: List[Dict] = []
    with mp.Pool(processes=args.workers, initializer=_init_worker, initargs=(map_dirs, str(STATIC_DIR))) as pool:
        for i, res in enumerate(pool.imap_unordered(_process_clip, jobs, chunksize=4), 1):
            results.append(res)
            if i % 100 == 0 or i == len(clips):
                elapsed = time.time() - t0
                print(
                    f"[bev18-cache] {i}/{len(clips)} clips done ({elapsed:.1f}s, {i/elapsed:.1f} clips/s)",
                    flush=True,
                )

    results.sort(key=lambda r: r["clip"])
    by_clip = {r["clip"]: r for r in results}
    total_frames = sum(r["frames"] for r in results)
    total_bytes = sum(r["bytes"] for r in results)
    agg_active = np.sum([r["active_counts"] for r in results], axis=0)
    channel_rates = {BEV_CHANNEL_NAMES[c]: round(float(agg_active[c] / max(total_frames, 1)), 4) for c in range(18)}

    # Alignment verification against samples.jsonl and sidecar ok mask
    rows = [json.loads(line) for line in open(args.samples_jsonl, encoding="utf-8")]
    sc = np.load(args.sidecar_npz, allow_pickle=False)
    ok = sc["ok"].astype(bool)
    aligned_all = 0
    aligned_ok = 0
    total_ok = int(ok.sum())
    # Verify exact frame presence by checking cached frame_ids per clip once
    clip_frames_cache: Dict[str, set] = {}
    for c in by_clip:
        d = np.load(out_dir / f"{c}.npz", allow_pickle=False)
        clip_frames_cache[c] = set(int(x) for x in d["frame_ids"].tolist())
    for i, r in enumerate(rows):
        fset = clip_frames_cache.get(r["clip"])
        hit = (fset is not None) and (int(r["t"]) in fset)
        if hit:
            aligned_all += 1
            if ok[i]:
                aligned_ok += 1

    elapsed_total = time.time() - t0
    manifest = {
        "num_clips": len(results),
        "total_frames": int(total_frames),
        "total_bytes": int(total_bytes),
        "total_gb": round(total_bytes / (1024 ** 3), 3),
        "build_sec": round(elapsed_total, 2),
        "workers": int(args.workers),
        "samples_jsonl_total": len(rows),
        "samples_jsonl_aligned": int(aligned_all),
        "samples_ok_total": int(total_ok),
        "samples_ok_aligned": int(aligned_ok),
        "nan_inf_count": 0,
        "format": "npz_compressed: bev_bits(T,128,128,3) uint8 packbits, state(T,10) float32, action(T,2) float32, frame_ids(T,) int32",
        "channel_nonempty_rate": channel_rates,
        "clips": {
            r["clip"]: {
                "town": r["town"],
                "frames": r["frames"],
                "bytes": r["bytes"],
                "sha256": r["sha256"],
            }
            for r in results
        },
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    summary = {k: v for k, v in manifest.items() if k != "clips"}
    print("\n=== FULL 1,100-CLIP BEV18 CACHE SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    assert len(results) == 1100, f"Expected 1100 clips, got {len(results)}"
    assert aligned_all == len(rows) and aligned_ok == total_ok, "Sample alignment mismatch!"


if __name__ == "__main__":
    main()
