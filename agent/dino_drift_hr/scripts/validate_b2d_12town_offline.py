#!/usr/bin/env python3
"""Validate OfflineHRv2BEVBuilder across real Bench2Drive 0.0.4 clips covering ALL 12 towns.

Samples 2 real clips per town (prioritizing T_Junction, ConstructionObstacleTwoWays,
DynamicObjectCrossing, SignalizedJunction*), runs full-clip 18ch 42m BEV + 10D HR state
reconstruction, verifies zero errors and zero NaN/Inf, measures active semantic channel
non-empty rates and wall-clock throughput, and projects full 1,100-clip cache build time.
"""
import argparse
import gzip
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

PACK_ROOT = Path(__file__).resolve().parents[1]
REF_MAPS = Path("/home/syk/.config/orca/chat-scratch/ed814c11696f208ea3492fa192ca5c08/hr_v2_ref/maps")
LOCAL_HR_MAPS = Path("/home/syk/workspace/HR/envs/carla_gym/core/obs_manager/birdview/maps")
if str(PACK_ROOT) not in sys.path:
    sys.path.insert(0, str(PACK_ROOT))

from dino_drift_hr.b2d_bev_builder import (  # noqa: E402
    BEV_CHANNEL_NAMES,
    OfflineHRv2BEVBuilder,
    _extract_frame_entities_from_anno,
)

B2D_TOWNS = [
    "Town01", "Town02", "Town03", "Town04", "Town05", "Town06",
    "Town07", "Town10HD", "Town11", "Town12", "Town13", "Town15",
]
PRIORITY_PATTERNS = (
    "T_Junction",
    "ConstructionObstacleTwoWays",
    "DynamicObjectCrossing",
    "SignalizedJunction",
)
_TOWN_RE = re.compile(r"_(Town\d+(?:HD)?)_")


def _extract_town(clip: str) -> str:
    m = _TOWN_RE.search(clip)
    return m.group(1) if m else "UNKNOWN"


def _select_clips(raw_root: Path, per_town: int = 2) -> Tuple[List[Tuple[str, str]], Dict[str, int]]:
    all_clips = sorted(p.name for p in raw_root.iterdir() if p.is_dir() and (p / "anno").is_dir())
    by_town: Dict[str, List[str]] = defaultdict(list)
    for c in all_clips:
        by_town[_extract_town(c)].append(c)

    selected: List[Tuple[str, str]] = []
    for town in B2D_TOWNS:
        cands = by_town.get(town, [])
        if not cands:
            continue
        # Prioritize target scenario families, ensuring scenario diversity within each town.
        picked: List[str] = []
        used_prefixes = set()
        for pat in PRIORITY_PATTERNS:
            for c in cands:
                if pat in c and c not in picked:
                    picked.append(c)
                    used_prefixes.add(c.split("_Town")[0])
                    break
            if len(picked) >= per_town:
                break
        if len(picked) < per_town:
            for c in cands:
                pref = c.split("_Town")[0]
                if c not in picked and pref not in used_prefixes:
                    picked.append(c)
                    used_prefixes.add(pref)
                if len(picked) >= per_town:
                    break
        if len(picked) < per_town:
            for c in cands:
                if c not in picked:
                    picked.append(c)
                if len(picked) >= per_town:
                    break
        for c in picked[:per_town]:
            selected.append((town, c))
    counts = {t: len(by_town.get(t, [])) for t in B2D_TOWNS}
    counts["TOTAL_RAW_CLIPS"] = len(all_clips)
    return selected, counts


def _reconstruct_clip_route_carla(annos: List[dict]) -> np.ndarray:
    pts: List[Tuple[float, float]] = []
    for a in annos[::5]:
        nx, ny = float(a.get("x_command_near", a["x"])), float(a.get("y_command_near", a["y"]))
        if not pts or math.hypot(nx - pts[-1][0], ny - pts[-1][1]) > 1.5:
            pts.append((nx, ny))
    if annos:
        a_last = annos[-1]
        pts.append((float(a_last.get("x_command_far", a_last["x"])), float(a_last.get("y_command_far", a_last["y"]))))
    return np.asarray(pts, dtype=np.float64) if pts else np.zeros((0, 2), dtype=np.float64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=str, default="/home/syk/workspace/planner-navsim/bench2drive/data/raw")
    parser.add_argument("--per-town", type=int, default=2)
    parser.add_argument("--out-json", type=str, default=str(PACK_ROOT / "offline_12town_validation.json"))
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    selected, town_clip_counts = _select_clips(raw_root, per_town=args.per_town)
    print(f"[val12] Total raw clips: {town_clip_counts['TOTAL_RAW_CLIPS']}, selected {len(selected)} clips across {len(set(t for t, _ in selected))} towns", flush=True)

    static_dir = PACK_ROOT / "dino_drift_hr/assets/town_static_assets"
    builder = OfflineHRv2BEVBuilder(
        map_dirs=[REF_MAPS, LOCAL_HR_MAPS],
        static_cache_dirs=[static_dir],
    )

    clip_reports = []
    total_frames = 0
    total_build_sec = 0.0
    total_io_sec = 0.0
    agg_active_counts = np.zeros(18, dtype=np.int64)
    agg_pixel_sums = np.zeros(18, dtype=np.int64)
    nan_inf_count = 0

    for town, clip in selected:
        adir = raw_root / clip / "anno"
        anno_files = sorted(adir.glob("*.json.gz"))
        t_io0 = time.perf_counter()
        annos = []
        for fp in anno_files:
            with gzip.open(fp, "rt", encoding="utf-8") as f:
                annos.append(json.load(f))
        t_io = time.perf_counter() - t_io0

        route_carla = _reconstruct_clip_route_carla(annos)
        t_b0 = time.perf_counter()
        builder.reset(town)
        assert builder._static_cache is not None, f"Static asset cache did not load for {town}!"

        clip_active = np.zeros(18, dtype=np.int64)
        cursor = 0
        for a in annos:
            ent = _extract_frame_entities_from_anno(a)
            pts = route_carla
            if len(pts) > 2:
                window = pts[cursor : min(len(pts), cursor + 120)]
                k = int(np.argmin(np.hypot(window[:, 0] - ent["ev_loc"][0], window[:, 1] - ent["ev_loc"][1])))
                cursor = cursor + k
                pts = pts[cursor:]
            bev, state = builder.step_anno(a, pts, channel_last=True)
            if bev.shape != (128, 128, 18) or bev.dtype != np.uint8:
                raise AssertionError(f"Bad BEV shape/dtype: {bev.shape} {bev.dtype}")
            if state.shape != (10,) or not np.isfinite(state).all():
                nan_inf_count += 1
                raise AssertionError(f"Non-finite state in {clip}: {state}")
            nonzero_ch = (bev > 0).any(axis=(0, 1))
            clip_active += nonzero_ch.astype(np.int64)
            agg_pixel_sums += (bev > 0).sum(axis=(0, 1)).astype(np.int64)
        t_build = time.perf_counter() - t_b0

        n_frames = len(annos)
        total_frames += n_frames
        total_io_sec += t_io
        total_build_sec += t_build
        agg_active_counts += clip_active
        rates = {BEV_CHANNEL_NAMES[c]: round(float(clip_active[c] / max(n_frames, 1)), 4) for c in range(18)}
        rep = {
            "town": town,
            "clip": clip,
            "frames": n_frames,
            "io_sec": round(t_io, 3),
            "build_sec": round(t_build, 3),
            "total_sec": round(t_io + t_build, 3),
            "ms_per_frame_build": round(1000.0 * t_build / max(n_frames, 1), 3),
            "ms_per_frame_total": round(1000.0 * (t_io + t_build) / max(n_frames, 1), 3),
            "channel_nonempty_rate": rates,
        }
        clip_reports.append(rep)
        print(
            f"[val12] {town:8s} | {clip[:42]:42s} | frames={n_frames:3d} | build={t_build:.2f}s ({rep['ms_per_frame_build']:.2f}ms/f) "
            f"| road={rates['road']:.2f} route={rates['route']:.2f} static={rates['static']:.2f} "
            f"veh={rates['veh_t0']:.2f} walk={rates['walk_t0']:.2f} tl_r/y/g={rates['tl_red']:.2f}/{rates['tl_yellow']:.2f}/{rates['tl_green']:.2f}",
            flush=True,
        )

    n_clips = len(clip_reports)
    mean_frames_per_clip = total_frames / max(n_clips, 1)
    mean_sec_per_clip_total = (total_io_sec + total_build_sec) / max(n_clips, 1)
    mean_sec_per_clip_build = total_build_sec / max(n_clips, 1)
    n_all = town_clip_counts["TOTAL_RAW_CLIPS"]

    summary = {
        "towns_covered": sorted(set(r["town"] for r in clip_reports)),
        "num_towns_covered": len(set(r["town"] for r in clip_reports)),
        "town_raw_clip_counts": town_clip_counts,
        "clips_validated": n_clips,
        "total_frames_validated": total_frames,
        "nan_inf_count": nan_inf_count,
        "mean_frames_per_clip": round(mean_frames_per_clip, 1),
        "mean_ms_per_frame_build": round(1000.0 * total_build_sec / max(total_frames, 1), 3),
        "mean_ms_per_frame_total": round(1000.0 * (total_io_sec + total_build_sec) / max(total_frames, 1), 3),
        "mean_sec_per_clip_build": round(mean_sec_per_clip_build, 3),
        "mean_sec_per_clip_total": round(mean_sec_per_clip_total, 3),
        "estimated_1100_clips_1worker_min": round(n_all * mean_sec_per_clip_total / 60.0, 2),
        "estimated_1100_clips_8workers_min": round(n_all * mean_sec_per_clip_total / 60.0 / 8.0, 2),
        "estimated_1100_clips_16workers_min": round(n_all * mean_sec_per_clip_total / 60.0 / 16.0, 2),
        "aggregate_channel_nonempty_rate": {
            BEV_CHANNEL_NAMES[c]: round(float(agg_active_counts[c] / max(total_frames, 1)), 4)
            for c in range(18)
        },
        "aggregate_channel_mean_active_px": {
            BEV_CHANNEL_NAMES[c]: round(float(agg_pixel_sums[c] / max(total_frames, 1)), 1)
            for c in range(18)
        },
        "clips": clip_reports,
    }
    Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== 12-TOWN OFFLINE VALIDATION SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "clips"}, indent=2))


if __name__ == "__main__":
    main()
