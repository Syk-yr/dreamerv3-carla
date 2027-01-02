#!/usr/bin/env python3
"""One-time frozen Stage-1 DINOv2 pooled patch extractor + exact original-DAC & SE(2) metadata builder.

Extracts from the frozen Stage-1 EMA checkpoint (zero parameter updates):
  * ``patches_6x10.npy``: ``[N, 240, 384]`` float16 pooled 4-view DINOv2 spatial patches
  * ``base_logits.npy``:  ``[N, 20, 5]`` float16 exact Stage-1 ``PhysSafetyScorerHead`` logits
  * ``orig_phys.npy``:    ``[N, 20, 5]`` float16 exact original physical GT ``(NC, orig_DAC, TTC, EP, Comfort)``
                          (strictly NO ``DAC_rc`` route-compliance leakage!)
  * ``rel_poses_3f.npy``: ``[N, 3, 3]`` float32 exact SE(2) ego odometry ``(dx, dy, dyaw)`` expressing
                          the current frame in each of ``(t-1.0s, t-0.5s, t)`` ego frames.
  * ``meta.json``:        SHA-256 hashes, config, and online parity check.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parents[3]
AGENT_ROOT = REPO_ROOT / "agent"
for _p in (str(REPO_ROOT), str(AGENT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agent.dino_drift_hr.config import B2D_CAMERA_ORDER, B2D_MODEL_SIZE, DinoDriftHRConfig  # noqa: E402
from agent.dino_drift_hr.dataset import gpu_decode_four_view  # noqa: E402
from agent.dino_drift_hr.distilled_scorer.model import compose_se2  # noqa: E402
from agent.dino_drift_hr.inference import load_inference_weights  # noqa: E402
from agent.dino_drift_hr.model import DinoDriftHRModel  # noqa: E402
from agent.dino_drift_hr.physical_metrics import label_candidates_physical  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _OrderedFourViewDataset(Dataset):
    def __init__(self, raw_root: Path, rows, sample_idx: np.ndarray, ego: np.ndarray):
        self.raw_root = raw_root
        self.rows = rows
        self.sample_idx = sample_idx
        self.ego = ego

    def __len__(self) -> int:
        return len(self.sample_idx)

    def __getitem__(self, pos: int):
        si = int(self.sample_idx[pos])
        r = self.rows[si]
        cam_root = self.raw_root / r["clip"] / "camera"
        t = int(r["t"])
        jpgs = []
        for cam in B2D_CAMERA_ORDER:
            with open(cam_root / cam / f"{t:05d}.jpg", "rb") as f:
                jpgs.append(torch.frombuffer(bytearray(f.read()), dtype=torch.uint8))
        return {"pos": pos, "jpgs": jpgs, "ego": torch.from_numpy(self.ego[si].copy())}


def _collate(batch):
    return {
        "pos": torch.tensor([b["pos"] for b in batch], dtype=torch.long),
        "jpgs": [b["jpgs"] for b in batch],
        "ego": torch.stack([b["ego"] for b in batch]),
    }


def build_rel_poses_3f(
    prev_cache_idx: np.ndarray,
    sample_idx: np.ndarray,
    is_val: np.ndarray,
    fut_all: np.ndarray,
    num_frames: int = 3,
) -> np.ndarray:
    """Compute exact SE(2) relative ego poses ``[N, T, 3]`` for ``T`` consecutive 2Hz keyframes.

    Index ``T-1`` is the current frame ``(0, 0, 0)``. Index ``k < T-1`` expresses the current
    frame in frame ``k``'s ego math frame. Left-replicated frames at clip start receive ``(0, 0, 0)``
    relative to the earliest valid frame in the chain. Zero train/val leakage is asserted.
    """
    N = len(prev_cache_idx)
    if not (
        len(is_val) == N
        and len(sample_idx) == N
        and np.all((prev_cache_idx >= -1) & (prev_cache_idx < np.arange(N)))
        and np.all((prev_cache_idx < 0) | (is_val[prev_cache_idx] == is_val))
    ):
        raise ValueError("Invalid prev_cache_idx or train/val boundary crossing")

    rel = np.zeros((N, int(num_frames), 3), dtype=np.float32)
    for i in range(N):
        # Walk backwards up to num_frames - 1 steps
        cur = i
        acc = np.zeros(3, dtype=np.float32)  # transform from `cur` to frame `i`
        for slot in range(num_frames - 2, -1, -1):
            p = int(prev_cache_idx[cur])
            if p >= 0:
                step_p_to_cur = fut_all[int(sample_idx[p]), 0].astype(np.float32)  # exact 0.5s odom
                acc = compose_se2(step_p_to_cur, acc)
                cur = p
            rel[i, slot] = acc
    return rel


@torch.no_grad()
def build_orig_phys_labels(
    candidates: np.ndarray,
    sample_idx: np.ndarray,
    processed_root: Path,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    """Compute exact original 5-dim physical GT ``(NC, orig_DAC, TTC, EP, Comfort)`` (zero DAC_rc)."""
    sc = np.load(processed_root / "sidecar_route_tp.npz", allow_pickle=False)
    fut = sc["fut"]
    bz = np.load(processed_root / "boxes_sidecar.npz", allow_pickle=False)
    boxes = bz["boxes"]
    bmask = bz["bmask"]
    drive = np.load(processed_root / "drivable_sidecar.npy", mmap_mode="r")

    N, M = candidates.shape[:2]
    out = np.empty((N, M, 5), dtype=np.float16)
    for start in range(0, N, batch_size):
        end = min(start + batch_size, N)
        sidx = sample_idx[start:end]
        p_t = torch.from_numpy(np.array(candidates[start:end], copy=True)).to(device=device, dtype=torch.float32)
        b_t = torch.from_numpy(np.array(boxes[sidx], copy=True)).to(device=device)
        m_t = torch.from_numpy(np.array(bmask[sidx], copy=True)).to(device=device)
        g_t = torch.from_numpy(np.array(fut[sidx], copy=True)).to(device=device, dtype=torch.float32)
        d_t = torch.from_numpy(np.array(drive[sidx], copy=True)).to(device=device)
        pm = label_candidates_physical(p_t, b_t, m_t, g_t, d_t)
        arr5 = torch.stack(
            [
                pm["no_at_fault_collisions"],
                pm["drivable_area_compliance"],
                pm["time_to_collision_within_bound"],
                pm["ego_progress"],
                pm["comfort"],
            ],
            dim=-1,
        )
        out[start:end] = arr5.clamp(0.0, 1.0).cpu().numpy().astype(np.float16)
    return out


def main():
    parser = argparse.ArgumentParser(description="Extract frozen Stage-1 DINOv2 pooled patch cache + exact metadata")
    parser.add_argument("--raw-root", type=str, required=True)
    parser.add_argument("--processed-root", type=str, required=True)
    parser.add_argument("--s1-cache-dir", type=str, required=True)
    parser.add_argument("--stage1-ckpt", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--pool-h", type=int, default=6)
    parser.add_argument("--pool-w", type=int, default=10)
    parser.add_argument("--num-frames", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--amp-dtype", type=str, default="auto", choices=("auto", "float16", "bfloat16"))
    parser.add_argument("--metadata-only", action="store_true", help="Only build orig_phys.npy and rel_poses_3f.npy")
    parser.add_argument("--extract-geo-bev", action="store_true", help="Also extract full-res 48x82 3D geometric BEV pillars (geo_bev_28x18.npy)")
    parser.add_argument("--geo-bev-h", type=int, default=28)
    parser.add_argument("--geo-bev-w", type=int, default=18)
    args = parser.parse_args()

    raw_root = Path(args.raw_root)
    proc_root = Path(args.processed_root)
    s1_dir = Path(args.s1_cache_dir)
    ckpt_path = Path(args.stage1_ckpt)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pool_size: Tuple[int, int] = (int(args.pool_h), int(args.pool_w))

    sample_idx = np.load(s1_dir / "sample_idx.npy")
    prev_cache_idx = np.load(s1_dir / "prev_cache_idx.npy")
    is_val = np.load(s1_dir / "is_val.npy").astype(bool)
    candidates = np.load(s1_dir / "candidates.npy", mmap_mode="r")
    phys_probs_ref = np.load(s1_dir / "phys_probs.npy", mmap_mode="r")
    N = len(sample_idx)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[patch-cache] N={N} pool={pool_size} device={device}", flush=True)

    # 1. Exact SE(2) relative ego poses for T frames
    t0 = time.perf_counter()
    sc = np.load(proc_root / "sidecar_route_tp.npz", allow_pickle=False)
    rel_poses = build_rel_poses_3f(prev_cache_idx, sample_idx, is_val, sc["fut"], num_frames=args.num_frames)
    np.save(out_dir / f"rel_poses_{args.num_frames}f.npy", rel_poses)
    print(f"[patch-cache] Saved rel_poses_{args.num_frames}f.npy {rel_poses.shape} in {time.perf_counter()-t0:.1f}s", flush=True)

    # 2. Exact original 5-dim physical GT (NO DAC_rc)
    t0 = time.perf_counter()
    orig_phys = build_orig_phys_labels(candidates, sample_idx, proc_root, device)
    np.save(out_dir / "orig_phys.npy", orig_phys)
    print(
        f"[patch-cache] Saved orig_phys.npy {orig_phys.shape} means={orig_phys.astype(np.float32).mean(axis=(0,1)).round(4)} "
        f"in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    if args.metadata_only:
        return

    # 3. Extract pooled 4-view DINOv2 spatial patch tokens + exact base_logits from frozen Stage-1 EMA
    use_amp = device.type == "cuda"
    native_bf16 = use_amp and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = (
        (torch.bfloat16 if native_bf16 else torch.float16)
        if args.amp_dtype == "auto"
        else getattr(torch, args.amp_dtype)
    )
    anchor_path = REPO_ROOT / "agent" / "dino_drift_hr" / "assets" / "anchor_traj_20_b2d.pt"
    mcfg = DinoDriftHRConfig(
        image_size=B2D_MODEL_SIZE,
        use_lora=True,
        lora_rank=32,
        anchor_path=str(anchor_path) if anchor_path.is_file() else None,
        use_aux_bev_head=False,
        condition_on_belief=False,
    )
    model = DinoDriftHRModel(mcfg, use_hr_teacher=False)
    load_inference_weights(model, str(ckpt_path), use_ema=True)
    model = model.to(device).eval().requires_grad_(False)

    rows = [json.loads(l) for l in open(proc_root / "samples.jsonl", encoding="utf-8")]
    ds = _OrderedFourViewDataset(raw_root, rows, sample_idx, sc["ego"].astype(np.float32))
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        collate_fn=_collate,
        persistent_workers=(args.num_workers > 0),
    )

    n_tok = 4 * pool_size[0] * pool_size[1]
    patch_path = out_dir / f"patches_{pool_size[0]}x{pool_size[1]}.npy"
    logits_path = out_dir / "base_logits.npy"
    patches_mm = np.lib.format.open_memmap(patch_path, mode="w+", dtype=np.float16, shape=(N, n_tok, 384))
    logits_mm = np.lib.format.open_memmap(logits_path, mode="w+", dtype=np.float16, shape=(N, 20, 5))

    geo_projector = None
    geo_mm = None
    geo_path = None
    if args.extract_geo_bev:
        from agent.dino_drift_hr.distilled_scorer.geo_bev import GeoBEVPillarProjector

        geo_projector = GeoBEVPillarProjector(bev_hw=(int(args.geo_bev_h), int(args.geo_bev_w))).to(device).eval()
        geo_path = out_dir / f"geo_bev_{int(args.geo_bev_h)}x{int(args.geo_bev_w)}.npy"
        geo_mm = np.lib.format.open_memmap(geo_path, mode="w+", dtype=np.float16, shape=(N, geo_projector.num_vis, 384))

    t0 = time.perf_counter()
    max_prob_diff = 0.0
    max_cand_diff = 0.0
    nan_count = 0
    done = 0
    with torch.no_grad():
        for bi, batch in enumerate(loader):
            pos = batch["pos"].numpy()
            imgs = gpu_decode_four_view(batch["jpgs"], device, image_size=B2D_MODEL_SIZE, clamp_val=5.0)
            ego = batch["ego"].to(device, non_blocking=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                if geo_projector is not None:
                    scene, patches, geo_vis = model.vision(
                        imgs, patch_pool_size=pool_size, geo_bev_projector=geo_projector
                    )
                else:
                    scene, patches = model.vision(imgs, patch_pool_size=pool_size)
                    geo_vis = None
                poses, modes, _, _ = model.planner(scene, ego, belief_feat=None, compute_overlap=False)
                base_logits = model.phys_scorer(modes, poses, scene)

            p_np = patches.detach().to(dtype=torch.float16).cpu().numpy()
            l_np = base_logits.detach().to(dtype=torch.float16).cpu().numpy()
            if not (np.isfinite(p_np).all() and np.isfinite(l_np).all()):
                nan_count += 1
            patches_mm[pos] = p_np
            logits_mm[pos] = l_np
            if geo_mm is not None and geo_vis is not None:
                g_np = geo_vis.detach().to(dtype=torch.float16).cpu().numpy()
                if not np.isfinite(g_np).all():
                    nan_count += 1
                geo_mm[pos] = g_np

            if bi < 4:
                probs_cur = torch.sigmoid(base_logits.float()).cpu().numpy()
                max_prob_diff = max(max_prob_diff, float(np.abs(probs_cur - phys_probs_ref[pos]).max()))
                max_cand_diff = max(max_cand_diff, float(np.abs(poses.float().cpu().numpy() - candidates[pos]).max()))

            done += len(pos)
            if bi == 3 or (bi + 1) % 100 == 0 or done == N:
                dt = max(time.perf_counter() - t0, 1e-6)
                print(
                    f"[patch-cache] {done}/{N} ({100*done/N:.1f}%) | {done/dt:.1f} samp/s | "
                    f"parity prob_diff={max_prob_diff:.4f} cand_diff={max_cand_diff:.4f}",
                    flush=True,
                )

    patches_mm.flush()
    logits_mm.flush()
    if geo_mm is not None:
        geo_mm.flush()
    meta = {
        "n_samples": N,
        "patch_pool_size": list(pool_size),
        "patch_shape": [N, n_tok, 384],
        "num_frames": int(args.num_frames),
        "stage1_ckpt": str(ckpt_path.resolve()),
        "stage1_sha256": _sha256(ckpt_path),
        "s1_sample_idx_sha256": _sha256(s1_dir / "sample_idx.npy"),
        "amp_dtype": str(amp_dtype),
        "nan_batches": nan_count,
        "parity_max_prob_diff": round(max_prob_diff, 6),
        "parity_max_cand_diff": round(max_cand_diff, 6),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[patch-cache] COMPLETE {json.dumps(meta)}", flush=True)


if __name__ == "__main__":
    main()
