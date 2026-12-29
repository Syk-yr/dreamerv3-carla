"""In-RAM high-throughput Pure-BEV + Vector Dataset for HR-v3 (ZERO RGB image loading!).

Preloads all 47,450 bit-packed 18ch BEV frames (2.33 GB total) + sidecars (~0.8 GB) once into RAM
for >3,000 samples/s zero-I/O training on RTX 4090 (1 epoch = ~12 seconds!).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from agent.dino_drift_hr.dataset import split_clips_by_route


class HRv3BEVDataset(Dataset):
    """Pure BEV-18 + 24-agent vector + route/ego dataset (strictly ZERO RGB images)."""

    def __init__(
        self,
        processed_root: str,
        *,
        bev_cache_dir: Optional[str] = None,
        val: bool = False,
        val_every: int = 20,
        stratify_by_scenario: bool = True,
        augment: bool = False,
        preload_workers: int = 16,
        max_samples: Optional[int] = None,
        shared_arrays: Optional[Dict[str, np.ndarray]] = None,
    ):
        self.processed_root = Path(processed_root)
        self.val = bool(val)
        self.augment = bool(augment) and (not self.val)

        if shared_arrays is not None:
            self._data = shared_arrays
        else:
            self._data = self.load_all_to_ram(
                self.processed_root,
                bev_cache_dir=Path(bev_cache_dir) if bev_cache_dir else (self.processed_root / "hr_v2_bev18_cache"),
                preload_workers=preload_workers,
            )

        rows = self._data["rows"]
        ok = self._data["ok"]
        train_clips, val_clips = split_clips_by_route(
            (r["clip"] for r in rows), val_every=val_every, stratify_by_scenario=stratify_by_scenario
        )
        keep = val_clips if self.val else train_clips
        self.idx = [i for i, r in enumerate(rows) if r["clip"] in keep and bool(ok[i])]
        if max_samples is not None:
            self.idx = self.idx[: int(max_samples)]

    @staticmethod
    def load_all_to_ram(
        processed_root: Path,
        *,
        bev_cache_dir: Path,
        preload_workers: int = 16,
    ) -> Dict[str, np.ndarray]:
        t0 = time.perf_counter()
        rows = [json.loads(line) for line in open(processed_root / "samples.jsonl", encoding="utf-8")]
        n = len(rows)

        sc = np.load(processed_root / "sidecar_route_tp.npz", allow_pickle=False)
        ego = sc["ego"].astype(np.float32)
        fut = sc["fut"].astype(np.float32)
        ok = sc["ok"].astype(bool)

        bz = np.load(processed_root / "boxes_sidecar.npz", allow_pickle=False)
        boxes = bz["boxes"]    # (N, 9, 24, 5) fp16
        bmask = bz["bmask"]    # (N, 9, 24) bool

        drivable = np.load(processed_root / "drivable_sidecar.npy", mmap_mode="r")

        awm = np.load(processed_root / "agent_wm_sidecar.npz", allow_pickle=False)
        agent_cur = awm["agent_cur"]            # (N, 24, 11) fp16
        agent_cur_mask = awm["agent_cur_mask"]  # (N, 24) bool
        agent_fut = awm["agent_fut"]            # (N, 24, 8, 3) fp16
        agent_fut_mask = awm["agent_fut_mask"]  # (N, 24, 8) bool

        # Preload all bit-packed BEV-18 frames into a contiguous 2.33 GB uint8 array in ~5-8s.
        by_clip: Dict[str, List[Tuple[int, int]]] = {}
        for i, r in enumerate(rows):
            by_clip.setdefault(r["clip"], []).append((i, int(r["t"])))

        bev_bits = np.empty((n, 128, 128, 3), dtype=np.uint8)

        def _load_clip(item: Tuple[str, List[Tuple[int, int]]]):
            clip, pairs = item
            p = bev_cache_dir / f"{clip}.npz"
            with np.load(p, allow_pickle=False) as d:
                fids = d["frame_ids"]
                arr = d["bev_bits"]
                fmap = {int(fid): k for k, fid in enumerate(fids.tolist())}
                for sample_i, ft in pairs:
                    bev_bits[sample_i] = arr[fmap[ft]]

        with ThreadPoolExecutor(max_workers=int(preload_workers)) as ex:
            list(ex.map(_load_clip, by_clip.items()))

        dt = time.perf_counter() - t0
        print(
            f"[HRv3BEVDataset] Preloaded {n} BEV-18 + AgentWM samples in {dt:.1f}s "
            f"(bev_bits={bev_bits.nbytes/1e9:.2f} GB, ZERO RGB images)",
            flush=True,
        )
        return {
            "rows": rows,
            "ego": ego,
            "fut": fut,
            "ok": ok,
            "boxes": boxes,
            "bmask": bmask,
            "drivable": drivable,
            "agent_cur": agent_cur,
            "agent_cur_mask": agent_cur_mask,
            "agent_fut": agent_fut,
            "agent_fut_mask": agent_fut_mask,
            "bev_bits": bev_bits,
        }

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, j: int) -> Dict[str, torch.Tensor]:
        i = self.idx[j]
        d = self._data
        ego = d["ego"][i].copy()
        agent_cur = d["agent_cur"][i].astype(np.float32, copy=True)
        agent_cur_mask = d["agent_cur_mask"][i].copy()

        if self.augment:
            # Mild closed-loop robustness noise on ego kinematics/target point & agent boxes.
            ego[3:5] += np.random.normal(0.0, 0.12, size=2).astype(np.float32)
            ego[5:7] += np.random.normal(0.0, 0.15, size=2).astype(np.float32)
            ego[11:13] += np.random.normal(0.0, 0.25, size=2).astype(np.float32)
            valid = agent_cur_mask
            if valid.any():
                nv = int(valid.sum())
                agent_cur[valid, 0:2] += np.random.normal(0.0, 0.12, size=(nv, 2)).astype(np.float32)
                agent_cur[valid, 4:6] += np.random.normal(0.0, 0.20, size=(nv, 2)).astype(np.float32)
                # Drop 5% of non-closest agents so BEV & agent tokens both carry strong signal.
                if nv > 2:
                    drop = np.random.rand(24) < 0.05
                    drop[:2] = False
                    agent_cur_mask[drop] = False
                    agent_cur[drop] = 0.0

        return {
            "bev_bits": torch.from_numpy(d["bev_bits"][i]),
            "ego_status": torch.from_numpy(ego),
            "gt_trajectory": torch.from_numpy(d["fut"][i]),
            "boxes": torch.from_numpy(np.array(d["boxes"][i], copy=True)),
            "bmask": torch.from_numpy(np.array(d["bmask"][i], copy=True)),
            "drivable": torch.from_numpy(np.array(d["drivable"][i], copy=True)),
            "agent_cur": torch.from_numpy(agent_cur),
            "agent_cur_mask": torch.from_numpy(agent_cur_mask),
            "agent_fut": torch.from_numpy(np.array(d["agent_fut"][i], copy=True)),
            "agent_fut_mask": torch.from_numpy(np.array(d["agent_fut_mask"][i], copy=True)),
        }
