#!/usr/bin/env python3
"""Stage-1 Zero-W4S Training Entry Point for DinoDrift-HR (with real 42m BEV aux + PhysSafetyScorer).

Zero World4Scorer architecture or teacher calls:
  1. Pure visual DINOv2-S/14 + LoRA warm-start (226 keys via ``load_visual_backbone_weights``).
  2. Multi-modal 20-mode trajectory generation supervised by GT + physical-safety multi-positive
     pool (``boxes_sidecar + drivable_sidecar``) via ``matched_trajectory_loss``.
  3. Self-supervised ``+2s`` DINOv2 future feature regularization (``b2d_bank_f2s.pt``).
  4. Real 42m BEV geometry auxiliary supervision (32x32 6-ch semantic occupancy via
     ``hr_v2_bev18_cache``, training-only zero inference overhead).
  5. Built-in lightweight physical safety & driving scorer (``NC/DAC/TTC/EP/Comfort``).
"""
import argparse
import copy
import json
import math
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader

PACK_ROOT = Path(__file__).resolve().parents[1]
if str(PACK_ROOT) not in sys.path:
    sys.path.insert(0, str(PACK_ROOT))

from dino_drift_hr.config import DinoDriftHRConfig  # noqa: E402
from dino_drift_hr.dataset import B2DCachedStage1Dataset, collate_stage1, gpu_decode_four_view  # noqa: E402
from dino_drift_hr.model import DinoDriftHRModel  # noqa: E402


class ModelEMA:
    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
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


def _configure_stage1_params(model: DinoDriftHRModel, base_lr: float, lr_vision_mult: float, weight_decay: float):
    model.requires_grad_(False)
    vision_params = []
    head_params = []

    for name, p in model.vision.named_parameters():
        if any(tag in name for tag in ("linear_a_", "linear_b_", "scene_embeds", "neck")):
            p.requires_grad_(True)
            vision_params.append(p)

    for sub in (model.planner, model.belief_adapter, model.phys_scorer, model.future_dino_head):
        if sub is None:
            continue
        for p in sub.parameters():
            p.requires_grad_(True)
            head_params.append(p)

    param_groups = [
        {"params": head_params, "lr": base_lr, "weight_decay": weight_decay},
        {"params": vision_params, "lr": base_lr * lr_vision_mult, "weight_decay": weight_decay},
    ]
    n_vis = sum(p.numel() for p in vision_params)
    n_head = sum(p.numel() for p in head_params)
    return param_groups, n_vis, n_head


@torch.no_grad()
def run_validation(
    model: DinoDriftHRModel,
    val_loader: DataLoader,
    device: torch.device,
    image_size,
    amp_dtype: torch.dtype,
    use_amp: bool,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    # Keep belief_adapter in train-like aux output for val IoU measurement while disabling dropout/gridmask.
    model.eval()
    totals: Dict[str, float] = defaultdict(float)
    n_samples = 0
    for b_idx, batch in enumerate(val_loader):
        if max_batches is not None and b_idx >= max_batches:
            break
        imgs = gpu_decode_four_view(batch["jpgs"], device, image_size=image_size, clamp_val=5.0)
        dev_batch = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "jpgs"}
        dev_batch["image"] = imgs
        B = imgs.shape[0]
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            # Temporarily request aux_bev during eval to monitor val 32x32 BEV IoU & loss.
            orig_train = model.belief_adapter.training
            model.belief_adapter.train(True)
            _, mets = model.forward_stage1(dev_batch)
            model.belief_adapter.train(orig_train)
        for k, v in mets.items():
            totals[k] += float(v.item()) * B
        n_samples += B
    model.train()
    return {k: round(v / max(n_samples, 1), 5) for k, v in sorted(totals.items())}


def main():
    parser = argparse.ArgumentParser(description="DinoDrift-HR Stage-1 Zero-W4S Trainer")
    parser.add_argument("--raw-root", type=str, required=True)
    parser.add_argument("--processed-root", type=str, required=True)
    parser.add_argument("--bev-cache-dir", type=str, default=None)
    parser.add_argument("--visual-warmstart", type=str, required=True)
    parser.add_argument("--anchor-path", type=str, default=None)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-vision-mult", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=300)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--use-grid-mask", action="store_true")
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=0, help="If >0, stop after this many optimizer steps (smoke mode)")
    parser.add_argument("--val-max-batches", type=int, default=0, help="If >0, cap val batches for fast smoke")
    parser.add_argument("--save-epochs", type=str, default="5,10,15,20")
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

    mcfg = DinoDriftHRConfig(
        image_size=(1148, 672),
        use_lora=True,
        lora_rank=32,
        use_grid_mask=args.use_grid_mask,
        grad_checkpointing=args.grad_checkpointing,
        visual_warmstart_path=args.visual_warmstart,
        anchor_path=args.anchor_path,
        use_aux_bev_head=True,
        condition_on_belief=False,  # Stage-1 pure visual+BEV-aux; belief_projection stays clean for Stage-2
        loss_aux_bev_weight=0.5,
        stage1_rec_weight=1.0,
        stage1_drift_weight=0.05,
        stage1_overlap_weight=0.1,
        stage1_future_dino_weight=0.25,
    )
    model = DinoDriftHRModel(mcfg, load_visual_warmstart=True, use_hr_teacher=False).to(device)
    param_groups, n_vis, n_head = _configure_stage1_params(model, args.lr, args.lr_vision_mult, args.weight_decay)
    ema = ModelEMA(model, decay=args.ema_decay)

    train_ds = B2DCachedStage1Dataset(
        args.raw_root,
        args.processed_root,
        bev_cache_dir=args.bev_cache_dir,
        val=False,
        load_f2s_bank=True,
    )
    val_ds = B2DCachedStage1Dataset(
        args.raw_root,
        args.processed_root,
        bev_cache_dir=args.bev_cache_dir,
        val=True,
        load_f2s_bank=True,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_stage1,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=2 if args.num_workers > 0 else None,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=max(12, args.batch_size),
        shuffle=False,
        num_workers=max(4, args.num_workers // 2),
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_stage1,
        persistent_workers=(args.num_workers > 0),
    )

    eff_bs = args.batch_size * args.grad_accum
    steps_per_epoch = max(1, len(train_loader) // args.grad_accum)
    total_opt_steps = args.max_steps if args.max_steps > 0 else steps_per_epoch * args.epochs

    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)

    def lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, total_opt_steps - args.warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    run_meta = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "amp_dtype": str(amp_dtype),
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_bs": eff_bs,
        "steps_per_epoch": steps_per_epoch,
        "epochs": args.epochs,
        "trainable_vision_params": n_vis,
        "trainable_head_params": n_head,
        "grad_checkpointing": args.grad_checkpointing,
        "num_workers": args.num_workers,
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    print(f"[stage1-zero-w4s] START {json.dumps(run_meta)}", flush=True)

    metrics_file = (out_dir / "metrics.jsonl").open("a", encoding="utf-8")
    best_val_ade = float("inf")
    global_step = 0
    trainable_params = [p for g in param_groups for p in g["params"]]

    def _save_ckpt(name: str, epoch: int, val_mets: Optional[Dict[str, float]] = None):
        payload = {
            "stage": 1,
            "epoch": epoch,
            "global_step": global_step,
            "state_dict": model.state_dict(),
            "ema_state_dict": ema.state_dict(),
            "val_metrics": val_mets,
            "config": run_meta,
        }
        tmp = out_dir / f".{name}.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, out_dir / name)

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        t_ep0 = time.perf_counter()
        t_win0 = t_ep0
        win_samples = 0
        win_sums: Dict[str, float] = defaultdict(float)
        win_steps = 0

        for micro_idx, batch in enumerate(train_loader, 1):
            imgs = gpu_decode_four_view(batch["jpgs"], device, image_size=mcfg.image_size, clamp_val=5.0)
            dev_batch = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "jpgs"}
            dev_batch["image"] = imgs

            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                loss, mets = model.forward_stage1(dev_batch)
                scaled = loss / args.grad_accum

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch={epoch} step={global_step}: {mets}")

            scaler.scale(scaled).backward()
            win_samples += imgs.shape[0]
            for k, v in mets.items():
                win_sums[k] += float(v.item())
            win_steps += 1

            if micro_idx % args.grad_accum == 0:
                scaler.unscale_(optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip).item())
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                ema.update(model)
                global_step += 1

                if global_step == 1 or global_step % args.log_every == 0 or (args.max_steps and global_step >= args.max_steps):
                    dt = max(time.perf_counter() - t_win0, 1e-6)
                    sps = win_samples / dt
                    vram_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else 0.0
                    avg = {k: round(v / max(win_steps, 1), 4) for k, v in win_sums.items()}
                    lr_now = optimizer.param_groups[0]["lr"]
                    row = {
                        "split": "train",
                        "epoch": epoch,
                        "step": global_step,
                        "lr": round(lr_now, 7),
                        "grad_norm": round(grad_norm, 3),
                        "samples_per_s": round(sps, 2),
                        "peak_vram_gb": round(vram_gb, 2),
                        **avg,
                    }
                    metrics_file.write(json.dumps(row) + "\n")
                    metrics_file.flush()
                    print(
                        f"[ep={epoch:02d} step={global_step:05d}] tot={avg['stage1_total']:.4f} "
                        f"rec={avg['loss_rec']:.4f} drift={avg['loss_drift']:.4f} "
                        f"bev={avg['loss_bev_aux']:.4f}(iou={avg['bev_aux_iou']:.3f}) "
                        f"f2s={avg['loss_future_2s']:.4f} phys={avg['loss_phys_score']:.4f} "
                        f"oADE={avg['oracle_ade']:.3f} sADE={avg['selected_ade']:.3f} "
                        f"NC={avg['selected_nc']:.3f} DAC={avg['selected_dac']:.3f} "
                        f"| {sps:.1f} samp/s | vram={vram_gb:.2f}G",
                        flush=True,
                    )
                    t_win0 = time.perf_counter()
                    win_samples = 0
                    win_sums.clear()
                    win_steps = 0

                if args.max_steps > 0 and global_step >= args.max_steps:
                    break

        # End of epoch (or smoke cap): run validation
        t_v0 = time.perf_counter()
        val_mets = run_validation(
            model,
            val_loader,
            device,
            mcfg.image_size,
            amp_dtype,
            use_amp,
            max_batches=(args.val_max_batches if args.val_max_batches > 0 else None),
        )
        v_sec = time.perf_counter() - t_v0
        ep_sec = time.perf_counter() - t_ep0
        val_row = {"split": "val", "epoch": epoch, "step": global_step, "ep_sec": round(ep_sec, 1), "val_sec": round(v_sec, 1), **val_mets}
        metrics_file.write(json.dumps(val_row) + "\n")
        metrics_file.flush()
        print(
            f"[VAL ep={epoch:02d} step={global_step:05d}] ep_time={ep_sec:.1f}s val_time={v_sec:.1f}s "
            f"oADE={val_mets['oracle_ade']:.4f} oFDE={val_mets['oracle_fde']:.4f} "
            f"sADE={val_mets['selected_ade']:.4f} NC={val_mets['selected_nc']:.3f} DAC={val_mets['selected_dac']:.3f} "
            f"bev_iou={val_mets['bev_aux_iou']:.3f} rec={val_mets['loss_rec']:.4f} "
            f"bev={val_mets['loss_bev_aux']:.4f} f2s={val_mets['loss_future_2s']:.4f} phys={val_mets['loss_phys_score']:.4f}",
            flush=True,
        )

        _save_ckpt("last.ckpt", epoch, val_mets)
        if val_mets["oracle_ade"] < best_val_ade:
            best_val_ade = val_mets["oracle_ade"]
            _save_ckpt("best.ckpt", epoch, val_mets)
        if epoch in save_epochs:
            _save_ckpt(f"epoch_{epoch:02d}.ckpt", epoch, val_mets)
        if args.max_steps > 0 and global_step >= args.max_steps:
            break

    metrics_file.close()
    print(f"[stage1-zero-w4s] FINISHED global_step={global_step} best_val_oADE={best_val_ade:.4f}", flush=True)


if __name__ == "__main__":
    main()
