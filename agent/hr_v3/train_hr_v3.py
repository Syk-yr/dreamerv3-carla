#!/usr/bin/env python3
"""Fast bf16 Trainer for HR-v3 (Pure BEV-18 + Object-Centric Vector World Model & Planner, ZERO RGB)."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent.hr_v3.dataset import HRv3BEVDataset  # noqa: E402
from agent.hr_v3.model import HRv3BEVWorldModelPlanner, HRv3Config  # noqa: E402


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.998):
        self.decay = float(decay)
        self.shadow = {
            k: v.detach().float().cpu().clone()
            for k, v in model.state_dict().items()
            if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = self.decay
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float().cpu(), alpha=1.0 - d)

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return self.shadow


@torch.no_grad()
def run_validation(
    model: HRv3BEVWorldModelPlanner,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    max_batches: int = 0,
) -> Dict[str, float]:
    model.eval()
    totals: Dict[str, float] = defaultdict(float)
    n_samples = 0
    for bi, batch in enumerate(val_loader):
        if max_batches > 0 and bi >= max_batches:
            break
        dev_batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        B = dev_batch["ego_status"].shape[0]
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            _, mets = model.forward_train(dev_batch)
        for k, v in mets.items():
            totals[k] += float(v.item()) * B
        n_samples += B
    model.train()
    return {k: round(v / max(n_samples, 1), 5) for k, v in sorted(totals.items())}


def main():
    parser = argparse.ArgumentParser(description="HR-v3 Pure-BEV World Model Planner Trainer (ZERO RGB)")
    parser.add_argument("--processed-root", type=str, required=True)
    parser.add_argument("--bev-cache-dir", type=str, default=None)
    parser.add_argument("--anchor-path", type=str, default=None)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.998)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--wm-agent-weight", type=float, default=0.5)
    parser.add_argument("--imit-weight", type=float, default=0.5)
    parser.add_argument("--stop-weight", type=float, default=0.25)
    parser.add_argument("--scorer-v2", action="store_true")
    parser.add_argument("--bev-dropout", type=float, default=0.0)
    parser.add_argument("--fusion-dropout", type=float, default=0.1)
    parser.add_argument("--label-smoothing", type=float, default=0.0)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--save-epochs", type=str, default="10,20,30,35")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--val-max-batches", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    native_bf16 = use_amp and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_epochs = {int(x) for x in args.save_epochs.split(",") if x.strip()}

    default_anchor = REPO_ROOT / "agent" / "dino_drift_hr" / "assets" / "anchor_traj_20_b2d.pt"
    anchor_path = args.anchor_path or (str(default_anchor) if default_anchor.is_file() else None)

    mcfg = HRv3Config(
        anchor_path=anchor_path,
        wm_agent_weight=args.wm_agent_weight,
        imit_weight=args.imit_weight,
        stop_weight=args.stop_weight,
        scorer_v2=args.scorer_v2,
        bev_dropout=args.bev_dropout,
        fusion_dropout=args.fusion_dropout,
        label_smoothing=args.label_smoothing,
    )
    model = HRv3BEVWorldModelPlanner(mcfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    ema = ModelEMA(model, decay=args.ema_decay)

    # Preload dataset once into RAM (shared by train & val datasets -> 3.1 GB total, zero I/O!).
    bev_dir = Path(args.bev_cache_dir) if args.bev_cache_dir else (Path(args.processed_root) / "hr_v2_bev18_cache")
    shared = HRv3BEVDataset.load_all_to_ram(Path(args.processed_root), bev_cache_dir=bev_dir, preload_workers=16)
    train_ds = HRv3BEVDataset(args.processed_root, val=False, augment=(not args.no_augment), shared_arrays=shared)
    val_ds = HRv3BEVDataset(args.processed_root, val=True, augment=False, shared_arrays=shared)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=max(2, args.num_workers // 2),
        pin_memory=True,
        drop_last=False,
        persistent_workers=(args.num_workers > 0),
    )

    steps_per_epoch = max(1, len(train_loader))
    total_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999))

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, total_steps - args.warmup_steps))
        return 0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Write eval_bench2drive-compatible config.json right into out_dir!
    config_json = {
        "model_type": "hr_v3_bev_wm",
        "modality": "BEV_18ch_42m_plus_24agent_vector_ZERO_RGB",
        "hr_v3_config": asdict(mcfg),
        "inference": {
            "use_ema": True,
            "amp": True,
            "amp_dtype": "auto",
            "imit_weight": 0.55,
            "wm_coll_weight": 1.5,
            "static_coll_weight": 2.0,
            "bev_road_weight": 0.8,
            "route_align": 2.5,
            "smooth_control": False,
            "use_wm_shield": True,
        },
        "train_meta": {
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "amp_dtype": str(amp_dtype),
            "params": int(n_params),
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "lr": args.lr,
        },
    }
    (out_dir / "config.json").write_text(json.dumps(config_json, indent=2), encoding="utf-8")
    print(f"[HR-v3] START params={n_params/1e6:.2f}M train={len(train_ds)} val={len(val_ds)} bs={args.batch_size} epochs={args.epochs}", flush=True)

    metrics_file = (out_dir / "metrics.jsonl").open("a", encoding="utf-8")
    best_val_score = float("inf")
    global_step = 0

    def _save_ckpt(name: str, epoch: int, val_mets: Optional[Dict[str, float]] = None):
        payload = {
            "model_type": "hr_v3_bev_wm",
            "epoch": int(epoch),
            "global_step": int(global_step),
            "hr_v3_config": asdict(mcfg),
            "state_dict": model.state_dict(),
            "ema_state_dict": ema.state_dict(),
            "val_metrics": val_mets,
        }
        tmp = out_dir / f".{name}.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, out_dir / name)

    t_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        t_ep0 = time.perf_counter()
        t_win0 = t_ep0
        win_samples = 0
        win_sums: Dict[str, float] = defaultdict(float)
        win_steps = 0

        for batch in train_loader:
            dev_batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                loss, mets = model.forward_train(dev_batch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite HR-v3 loss at epoch={epoch} step={global_step}: {mets}")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip).item())
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            ema.update(model)
            global_step += 1

            B = dev_batch["ego_status"].shape[0]
            win_samples += B
            for k, v in mets.items():
                win_sums[k] += float(v.item())
            win_steps += 1

            if global_step == 1 or global_step % args.log_every == 0 or (args.max_steps and global_step >= args.max_steps):
                dt = max(time.perf_counter() - t_win0, 1e-6)
                sps = win_samples / dt
                avg = {k: round(v / max(win_steps, 1), 4) for k, v in win_sums.items()}
                lr_now = optimizer.param_groups[0]["lr"]
                row = {"split": "train", "epoch": epoch, "step": global_step, "lr": round(lr_now, 7), "grad_norm": round(grad_norm, 3), "sps": round(sps, 1), **avg}
                metrics_file.write(json.dumps(row) + "\n")
                metrics_file.flush()
                print(
                    f"[ep={epoch:02d} step={global_step:05d}] tot={avg['total']:.4f} rec={avg['loss_rec']:.4f} "
                    f"wm={avg['loss_wm']:.4f}(mADE={avg['wm_mov_ade']:.3f}) phys={avg['loss_phys']:.4f} "
                    f"imit={avg['loss_imit']:.4f} oADE={avg['oracle_ade']:.3f} sADE={avg['sel_ade']:.3f} "
                    f"NC={avg['sel_nc']:.3f} DAC={avg['sel_dac']:.3f} stop={avg['stop_acc']:.3f} | {sps:.0f} samp/s",
                    flush=True,
                )
                t_win0 = time.perf_counter()
                win_samples = 0
                win_sums.clear()
                win_steps = 0

            if args.max_steps > 0 and global_step >= args.max_steps:
                break

        # Validate using EMA weights for clean generalization check!
        orig_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict({**orig_sd, **{k: v.to(device) for k, v in ema.state_dict().items()}}, strict=False)
        val_mets = run_validation(model, val_loader, device, amp_dtype, use_amp, max_batches=args.val_max_batches)
        model.load_state_dict(orig_sd, strict=True)

        ep_sec = time.perf_counter() - t_ep0
        row_v = {"split": "val_ema", "epoch": epoch, "step": global_step, "ep_sec": round(ep_sec, 1), **val_mets}
        metrics_file.write(json.dumps(row_v) + "\n")
        metrics_file.flush()
        print(
            f"[VAL-EMA ep={epoch:02d} ({ep_sec:.1f}s)] tot={val_mets['total']:.4f} "
            f"oADE={val_mets['oracle_ade']:.3f} sADE={val_mets['sel_ade']:.3f} "
            f"wmADE={val_mets['wm_ade']:.3f} wmMovADE={val_mets['wm_mov_ade']:.3f} "
            f"NC={val_mets['sel_nc']:.3f} DAC={val_mets['sel_dac']:.3f} stop={val_mets['stop_acc']:.3f}",
            flush=True,
        )

        # Track best EMA checkpoint by composite sADE - 2.0 * (NC + DAC) -> balances trajectory accuracy & safety.
        val_rank = float(val_mets["sel_ade"]) + 2.0 * (1.0 - float(val_mets["sel_nc"])) + 2.0 * (1.0 - float(val_mets["sel_dac"]))
        if val_rank < best_val_score:
            best_val_score = val_rank
            _save_ckpt("best_val.pt", epoch, val_mets)
            # Also expose numeric symlink 999999.pt for direct eval_bench2drive.py eval_checkpoint=999999!
            link_p = out_dir / "999999.pt"
            if link_p.is_symlink() or link_p.exists():
                link_p.unlink()
            link_p.symlink_to("best_val.pt")
        _save_ckpt("latest.pt", epoch, val_mets)
        if epoch in save_epochs:
            _save_ckpt(f"{epoch}.pt", epoch, val_mets)

        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    metrics_file.close()
    print(f"[HR-v3] TRAINING COMPLETE in {(time.perf_counter()-t_start)/60:.1f} min | best_rank={best_val_score:.4f}", flush=True)


if __name__ == "__main__":
    main()
