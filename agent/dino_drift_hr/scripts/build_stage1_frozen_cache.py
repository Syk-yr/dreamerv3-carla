#!/usr/bin/env python3
"""Build FP16 frozen Stage-1 feature cache for all valid Bench2Drive samples (47,433).

Extracts minimal sufficient frozen outputs for Stage-2 (MR-CMBD + CLIV-Scorer):
  * ``scene.npy``       : (N, 64, 256) float16  — FourViewEncoder 64 scene tokens
  * ``candidates.npy``  : (N, 20, 8, 3) float16 — 20-mode trajectory proposals
  * ``phys_probs.npy``  : (N, 20, 5) float16    — PhysSafetyScorerHead (NC, DAC, TTC, EP, Comfort)
  * ``sample_idx.npy``  : (N,) int32            — exact row index in samples.jsonl / sidecars
  * ``prev_cache_idx.npy``: (N,) int32          — cache row index of (clip, t-5), or -1
  * ``is_val.npy``      : (N,) bool             — strict route-level split (42,925 train / 4,508 val)
  * ``meta.json``       : checksum, alignment, NaN/Inf audit, and online-vs-cached parity check
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

PACK_ROOT = Path(__file__).resolve().parents[2]
if str(PACK_ROOT) not in sys.path:
    sys.path.insert(0, str(PACK_ROOT))

from dino_drift_hr.config import B2D_CAMERA_ORDER, B2D_MODEL_SIZE, DinoDriftHRConfig  # noqa: E402
from dino_drift_hr.dataset import gpu_decode_four_view, split_clips_by_route  # noqa: E402
from dino_drift_hr.model import DinoDriftHRModel  # noqa: E402


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class _RawValidDataset(Dataset):
    def __init__(self, raw_root: Path, rows: List[Dict], ego: np.ndarray, valid_idx: List[int]):
        self.raw_root = raw_root
        self.rows = rows
        self.ego = ego
        self.valid_idx = valid_idx

    def __len__(self) -> int:
        return len(self.valid_idx)

    def __getitem__(self, c_pos: int):
        s_idx = self.valid_idx[c_pos]
        r = self.rows[s_idx]
        cam_root = self.raw_root / r["clip"] / "camera"
        t = int(r["t"])
        jpgs = []
        for cam in B2D_CAMERA_ORDER:
            with open(cam_root / cam / f"{t:05d}.jpg", "rb") as f:
                jpgs.append(torch.frombuffer(bytearray(f.read()), dtype=torch.uint8))
        return {"c_pos": c_pos, "jpgs": jpgs, "ego": torch.from_numpy(self.ego[s_idx].copy())}


def _collate(batch):
    return {
        "c_pos": [b["c_pos"] for b in batch],
        "jpgs": [b["jpgs"] for b in batch],
        "ego": torch.stack([b["ego"] for b in batch]),
    }


def _load_stage1_model(ckpt_path: Path, anchor_path: Path, device: torch.device, use_ema: bool) -> DinoDriftHRModel:
    mcfg = DinoDriftHRConfig(
        image_size=B2D_MODEL_SIZE,
        lora_rank=32,
        condition_on_belief=False,
        anchor_path=str(anchor_path),
        use_aux_bev_head=False,
    )
    model = DinoDriftHRModel(mcfg, load_visual_warmstart=False, use_hr_teacher=False)
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = dict(payload.get("state_dict", payload))
    if use_ema and isinstance(payload, dict) and payload.get("ema_state_dict"):
        sd.update(payload["ema_state_dict"])
    sd = {k: v for k, v in sd.items() if not k.startswith(("belief_adapter.aux_bev_head.", "future_dino_head."))}
    missing, _ = model.load_state_dict(sd, strict=False)
    core_missing = [k for k in missing if k.startswith(("vision.", "planner.", "phys_scorer."))]
    if core_missing:
        raise RuntimeError(f"Missing core keys in {ckpt_path}: {core_missing[:8]}")
    model.strip_training_heads()
    return model.to(device).eval().requires_grad_(False)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-root", type=str, required=True)
    ap.add_argument("--processed-root", type=str, required=True)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--anchor-path", type=str, required=True)
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--num-workers", type=int, default=12)
    ap.add_argument("--use-ema", action="store_true", default=True)
    ap.add_argument("--parity-samples", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    raw_root = Path(args.raw_root)
    proc_root = Path(args.processed_root)
    ckpt_path = Path(args.ckpt)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in open(proc_root / "samples.jsonl", encoding="utf-8")]
    sc = np.load(proc_root / "sidecar_route_tp.npz", allow_pickle=False)
    ego = sc["ego"].astype(np.float32)
    ok = sc["ok"].astype(bool)

    valid_idx = [i for i in range(len(rows)) if bool(ok[i])]
    N = len(valid_idx)
    train_clips, val_clips = split_clips_by_route((r["clip"] for r in rows), val_every=20, stratify_by_scenario=True)
    assert len(train_clips & val_clips) == 0

    key_to_cpos: Dict[Tuple[str, int], int] = {}
    is_val = np.zeros(N, dtype=bool)
    for c_pos, s_idx in enumerate(valid_idx):
        r = rows[s_idx]
        key_to_cpos[(r["clip"], int(r["t"]))] = c_pos
        is_val[c_pos] = r["clip"] in val_clips

    prev_cache_idx = np.full(N, -1, dtype=np.int32)
    for c_pos, s_idx in enumerate(valid_idx):
        r = rows[s_idx]
        p = key_to_cpos.get((r["clip"], int(r["t"]) - 5))
        if p is not None:
            prev_cache_idx[c_pos] = p

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8) else torch.float16
    model = _load_stage1_model(ckpt_path, Path(args.anchor_path), device, use_ema=bool(args.use_ema))

    # Pre-allocate memmaps directly on disk to keep host RAM low.
    scene_mm = np.lib.format.open_memmap(out_dir / "scene.npy", mode="w+", dtype=np.float16, shape=(N, 64, 256))
    cands_mm = np.lib.format.open_memmap(out_dir / "candidates.npy", mode="w+", dtype=np.float16, shape=(N, 20, 8, 3))
    phys_mm = np.lib.format.open_memmap(out_dir / "phys_probs.npy", mode="w+", dtype=np.float16, shape=(N, 20, 5))

    ds = _RawValidDataset(raw_root, rows, ego, valid_idx)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=_collate, pin_memory=False)

    done = 0
    nan_count = 0
    for step, batch in enumerate(loader, 1):
        imgs = gpu_decode_four_view(batch["jpgs"], device, image_size=B2D_MODEL_SIZE, clamp_val=5.0)
        ego_t = batch["ego"].to(device, non_blocking=True)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            scene = model.vision(imgs)                                              # [B, 64, 256]
            poses, modes, _, _ = model.planner(scene, ego_t, belief_feat=None, compute_overlap=False)
            phys_probs = torch.sigmoid(model.phys_scorer(modes, poses, scene).float())

        s_np = scene.detach().to(dtype=torch.float16).cpu().numpy()
        p_np = poses.detach().to(dtype=torch.float16).cpu().numpy()
        q_np = phys_probs.detach().to(dtype=torch.float16).cpu().numpy()
        if not (np.isfinite(s_np).all() and np.isfinite(p_np).all() and np.isfinite(q_np).all()):
            nan_count += 1
        c_pos = batch["c_pos"]
        scene_mm[c_pos] = s_np
        cands_mm[c_pos] = p_np
        phys_mm[c_pos] = q_np
        done += len(c_pos)
        if step % 100 == 0 or done == N:
            dt = time.time() - t0
            print(f"[stage1-cache] {done}/{N} ({100.0*done/N:5.1f}%) | {done/max(dt,1e-6):.1f} samp/s | elapsed={dt:.1f}s", flush=True)

    scene_mm.flush()
    cands_mm.flush()
    phys_mm.flush()
    del scene_mm, cands_mm, phys_mm

    np.save(out_dir / "sample_idx.npy", np.asarray(valid_idx, dtype=np.int32))
    np.save(out_dir / "prev_cache_idx.npy", prev_cache_idx)
    np.save(out_dir / "is_val.npy", is_val)

    # Strict same-batch-size online-vs-cached numerical parity verification on deterministic random batch.
    rng = np.random.default_rng(42)
    p_n = min(args.parity_samples, args.batch_size, N)
    check_pos = sorted(rng.choice(N, size=p_n, replace=False).tolist())
    scene_r = np.load(out_dir / "scene.npy", mmap_mode="r")
    cands_r = np.load(out_dir / "candidates.npy", mmap_mode="r")
    phys_r = np.load(out_dir / "phys_probs.npy", mmap_mode="r")
    items = [ds[cp] for cp in check_pos]
    imgs = gpu_decode_four_view([it["jpgs"] for it in items], device, image_size=B2D_MODEL_SIZE, clamp_val=5.0)
    ego_t = torch.stack([it["ego"] for it in items]).to(device)
    with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
        sc_on = model.vision(imgs)
        po_on, mo_on, _, _ = model.planner(sc_on, ego_t, belief_feat=None, compute_overlap=False)
        ph_on = torch.sigmoid(model.phys_scorer(mo_on, po_on, sc_on).float())
        emb_on, _ = model.belief_adapter(sc_on, ego_t, return_aux=False)
        sc_ca = torch.from_numpy(np.array(scene_r[check_pos], copy=True)).to(device=device, dtype=sc_on.dtype)
        emb_ca, _ = model.belief_adapter(sc_ca, ego_t, return_aux=False)
    mae_scene = float((sc_on.float().cpu().numpy() - scene_r[check_pos].astype(np.float32)).__abs__().mean())
    mae_cand = float((po_on.float().cpu().numpy() - cands_r[check_pos].astype(np.float32)).__abs__().mean())
    mae_phys = float((ph_on.float().cpu().numpy() - phys_r[check_pos].astype(np.float32)).__abs__().mean())
    mae_adapter = float((emb_on.float() - emb_ca.float()).abs().mean().item())
    cos_adapter = float(torch.nn.functional.cosine_similarity(emb_on.float(), emb_ca.float(), dim=-1).mean().item())

    total_bytes = sum(p.stat().st_size for p in out_dir.glob("*.npy"))
    meta = {
        "n_samples": N,
        "n_train": int((~is_val).sum()),
        "n_val": int(is_val.sum()),
        "prev_keyframe_hit_rate": round(float((prev_cache_idx >= 0).mean()), 5),
        "ckpt_path": str(ckpt_path),
        "ckpt_sha256": _sha256_file(ckpt_path),
        "use_ema": bool(args.use_ema),
        "amp_dtype": str(amp_dtype),
        "nan_batches": nan_count,
        "total_bytes": total_bytes,
        "total_gb": round(total_bytes / (1024 ** 3), 4),
        "elapsed_sec": round(time.time() - t0, 1),
        "throughput_samp_per_s": round(N / max(time.time() - t0, 1e-6), 2),
        "parity_n": len(check_pos),
        "parity_mae": {
            "scene": round(mae_scene, 6),
            "candidates": round(mae_cand, 6),
            "phys_probs": round(mae_phys, 6),
            "belief_adapter_embed": round(mae_adapter, 6),
            "belief_adapter_cos": round(cos_adapter, 7),
        },
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[stage1-cache] DONE: {json.dumps(meta, indent=2)}", flush=True)
    assert nan_count == 0, f"Detected {nan_count} non-finite batches!"
    assert mae_cand < 2e-3 and mae_phys < 1e-3 and cos_adapter > 0.9999, f"Parity check failed: {meta['parity_mae']}"


if __name__ == "__main__":
    main()
