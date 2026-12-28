"""Hydra training entry point for DinoDrift-HR Stage-1 (zero-W4S) and Stage-2 (MR-CMBD + CLIV-Scorer).

Supports both online 4-Cam image training (``Bench2DriveHRDataset``) and high-throughput frozen
Stage-1 feature cache training (``B2DFrozenStage1CacheDataset``) on 16GB (RTX 5070 Ti) and 48GB GPUs.
"""
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
from torch.utils.data import DataLoader

PACK_ROOT = Path(__file__).resolve().parents[1]
if str(PACK_ROOT) not in sys.path:
    sys.path.insert(0, str(PACK_ROOT))

from dino_drift_hr.config import DinoDriftHRConfig
from dino_drift_hr.dataset import B2DFrozenStage1CacheDataset, Bench2DriveHRDataset
from dino_drift_hr.model import DinoDriftHRModel


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class TrainableEMA:
    """Lightweight EMA tracking only trainable parameters (with standard early-step warmup)."""

    def __init__(self, model: DinoDriftHRModel, decay: float = 0.999):
        self.decay = float(decay)
        self.num_updates = 0
        self.shadow: Dict[str, torch.Tensor] = {
            k: v.detach().float().clone()
            for k, v in model.named_parameters()
            if v.requires_grad
        }

    @torch.no_grad()
    def update(self, model: DinoDriftHRModel) -> None:
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        for k, v in model.named_parameters():
            if k in self.shadow:
                self.shadow[k].mul_(d).add_(v.detach().float(), alpha=1.0 - d)

    @torch.no_grad()
    def swap_in(self, model: DinoDriftHRModel) -> Dict[str, torch.Tensor]:
        backup: Dict[str, torch.Tensor] = {}
        for k, v in model.named_parameters():
            if k in self.shadow:
                backup[k] = v.detach().clone()
                v.data.copy_(self.shadow[k].to(device=v.device, dtype=v.dtype))
        return backup

    @torch.no_grad()
    def restore(self, model: DinoDriftHRModel, backup: Dict[str, torch.Tensor]) -> None:
        for k, v in model.named_parameters():
            if k in backup:
                v.data.copy_(backup[k])

    def state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v.detach().cpu() for k, v in self.shadow.items()}


def _build_model_config(cfg: DictConfig) -> DinoDriftHRConfig:
    return DinoDriftHRConfig(
        image_size=(int(cfg.model.image_w), int(cfg.model.image_h)),
        use_lora=bool(cfg.model.use_lora),
        lora_rank=int(cfg.model.lora_rank),
        condition_on_belief=bool(cfg.model.get("condition_on_belief", True)),
        grad_checkpointing=bool(cfg.train.grad_checkpointing),
        visual_warmstart_path=cfg.model.visual_warmstart_path,
        anchor_path=cfg.model.anchor_path,
        hr_ckpt_path=cfg.hr.ckpt_path,
        hr_config_path=cfg.hr.config_path,
        cliv_horizon=int(cfg.cliv.horizon),
        cliv_beta_epist=float(cfg.cliv.beta_epist),
        cliv_imag_latent_weight=float(cfg.cliv.get("imag_latent_weight", 1.0)),
        cliv_imag_q_weight=float(cfg.cliv.get("imag_q_weight", 0.25)),
        cliv_imag_b2d_weight=float(cfg.cliv.get("imag_b2d_weight", 0.15)),
        cliv_safety_anchor_weight=float(cfg.cliv.get("safety_anchor_weight", 1.5)),
        cliv_anchor_ped_static_weight=float(cfg.cliv.get("anchor_ped_static_weight", 2.0)),
        cliv_use_dual_safety_gate=bool(cfg.cliv.get("use_dual_safety_gate", True)),
        cliv_dual_gate_mode=str(cfg.cliv.get("dual_gate_mode", "min")),
        cliv_use_bev_route_compliance=bool(cfg.cliv.get("use_bev_route_compliance", True)),
        cliv_bev_route_gt_thresh=float(cfg.cliv.get("bev_route_gt_thresh", 0.85)),
        cliv_bev_route_cand_thresh=float(cfg.cliv.get("bev_route_cand_thresh", 0.85)),
        use_aux_bev_head=bool(cfg.mrcmbd.use_aux_bev_head),
        belief_dropout=float(cfg.mrcmbd.get("belief_dropout", 0.05)),
        seq_inter_weight=float(cfg.mrcmbd.get("seq_inter_weight", 0.35)),
        scene_noise_std=float(cfg.mrcmbd.get("scene_noise_std", 0.0)),
    )


def _configure_trainable_params(
    model: DinoDriftHRModel,
    stage: int,
    *,
    use_frozen_cache: bool = False,
) -> None:
    model.freeze_hr_teacher()
    if stage == 1:
        # Stage-1: train LoRA + scene_embeds + neck + DinoDriftHead + CameraToBeliefAdapter + future_dino_head.
        model.vision.backbone.requires_grad_(False)
        for name, p in model.vision.named_parameters():
            if any(tag in name for tag in ("linear_a_", "linear_b_", "scene_embeds", "neck")):
                p.requires_grad_(True)
        model.planner.requires_grad_(True)
        model.belief_adapter.requires_grad_(True)
        if model.future_dino_head is not None:
            model.future_dino_head.requires_grad_(True)
        model.cliv_scorer.requires_grad_(False)
    elif stage == 2:
        # Stage-2: freeze planner, Stage-1 PhysSafetyScorerHead (safety firewall), and ViT backbone/registers.
        # In frozen Stage-1 cache mode, scene tokens are pre-extracted post-neck so vision is 100% frozen too.
        model.vision.requires_grad_(False)
        if not use_frozen_cache:
            model.vision.neck.requires_grad_(True)
        model.planner.requires_grad_(False)
        model.phys_scorer.requires_grad_(False)
        model.belief_adapter.requires_grad_(True)
        model.cliv_scorer.requires_grad_(True)
        if model.future_dino_head is not None:
            model.future_dino_head.requires_grad_(False)
    else:
        raise ValueError(f"Unsupported stage={stage}; expected 1 or 2")
    model.freeze_hr_teacher()


def _set_stage2_train_modes(model: DinoDriftHRModel, use_frozen_cache: bool) -> None:
    model.train()
    model.freeze_hr_teacher()
    model.planner.eval()
    model.phys_scorer.eval()
    if model.future_dino_head is not None:
        model.future_dino_head.eval()
    if use_frozen_cache:
        model.vision.eval()
    else:
        model.vision.backbone.eval()


def _load_stage1_weights(
    model: DinoDriftHRModel,
    ckpt_path: str,
    *,
    use_ema: bool = True,
    stage1_cache_dir: Optional[str] = None,
) -> Dict[str, object]:
    p = Path(ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"stage1_checkpoint not found: {p}")
    actual_sha = _sha256_file(p)
    if stage1_cache_dir:
        meta_path = Path(stage1_cache_dir) / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            expected_sha = meta.get("ckpt_sha256")
            if expected_sha and expected_sha != actual_sha:
                raise RuntimeError(
                    f"Stage-1 ckpt SHA-256 mismatch vs cache meta.json! "
                    f"ckpt={actual_sha}, cache_meta={expected_sha}"
                )
    payload = torch.load(p, map_location="cpu", weights_only=False)
    sd = dict(payload.get("state_dict", payload))
    used_ema = False
    if use_ema and isinstance(payload, dict) and payload.get("ema_state_dict"):
        sd.update(payload["ema_state_dict"])
        used_ema = True
    # Preserve freshly loaded HR-v2 teacher and zero-initialized CLIV safety anchor head.
    sd = {k: v for k, v in sd.items() if not k.startswith(("hr_teacher.", "cliv_scorer."))}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    core_missing = [
        k for k in missing
        if k.startswith(("vision.", "planner.", "phys_scorer.", "belief_adapter."))
    ]
    if core_missing:
        raise RuntimeError(f"Missing core Stage-1 keys from {p}: {core_missing[:10]}")
    return {
        "ckpt_path": str(p),
        "ckpt_sha256": actual_sha,
        "used_ema": used_ema,
        "loaded_keys": len(sd),
        "unexpected_keys": len(unexpected),
    }


def _cosine_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int, min_lr_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    denom = max(1, total_steps - warmup_steps)
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    coeff = 0.5 * (1.0 + math.cos(math.pi * prog))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * coeff)


@torch.no_grad()
def run_stage2_validation(
    model: DinoDriftHRModel,
    val_loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    *,
    max_batches: Optional[int] = None,
) -> Dict[str, float]:
    model.eval()
    model.freeze_hr_teacher()
    sums: Dict[str, float] = {}
    counts: Dict[str, int] = {}
    t0 = time.time()
    n_samples = 0
    for b_idx, batch in enumerate(val_loader):
        if max_batches is not None and b_idx >= int(max_batches):
            break
        batch_dev = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        bs = int(batch_dev["ego_status"].shape[0])
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
            loss, metrics = model.forward_stage2(batch_dev, compute_val_metrics=True)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite validation loss detected at val batch {b_idx}: {loss}")
        for k, v in metrics.items():
            fv = float(v)
            if not math.isfinite(fv):
                raise RuntimeError(f"Non-finite val metric {k}={fv} at batch {b_idx}")
            sums[k] = sums.get(k, 0.0) + fv * bs
            counts[k] = counts.get(k, 0) + bs
        n_samples += bs
    dt = max(time.time() - t0, 1e-6)
    out = {k: round(sums[k] / max(counts[k], 1), 6) for k in sorted(sums)}
    out["val_samples"] = n_samples
    out["val_sec"] = round(dt, 2)
    out["val_samp_per_s"] = round(n_samples / dt, 2)
    return out


def _student_state_dict(model: DinoDriftHRModel) -> Dict[str, torch.Tensor]:
    """Export all student weights (vision + planner + phys_scorer + belief_adapter + cliv_scorer), omitting frozen HR teacher."""
    return {
        k: v.detach().cpu()
        for k, v in model.state_dict().items()
        if not k.startswith("hr_teacher.")
    }


@hydra.main(config_path="configs", config_name="train_drift_hr", version_base="1.1")
def main(cfg: DictConfig) -> None:
    torch.manual_seed(int(cfg.seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(cfg.seed))
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    stage = int(cfg.stage)
    stage1_cache_dir = cfg.data.get("stage1_cache_dir", None)
    use_frozen_cache = bool(stage == 2 and stage1_cache_dir)

    mcfg = _build_model_config(cfg)
    model = DinoDriftHRModel(mcfg, load_visual_warmstart=bool(cfg.model.visual_warmstart_path)).to(device)

    stage1_load_info: Optional[Dict[str, object]] = None
    stage1_ckpt = cfg.get("stage1_checkpoint", None)
    if cfg.resume_ckpt:
        sd = torch.load(cfg.resume_ckpt, map_location="cpu", weights_only=False)
        sd_clean = {k: v for k, v in sd.get("state_dict", sd).items() if not k.startswith("hr_teacher.")}
        model.load_state_dict(sd_clean, strict=False)
    elif stage == 2 and stage1_ckpt:
        stage1_load_info = _load_stage1_weights(
            model,
            stage1_ckpt,
            use_ema=bool(cfg.get("use_stage1_ema", True)),
            stage1_cache_dir=stage1_cache_dir,
        )

    _configure_trainable_params(model, stage, use_frozen_cache=use_frozen_cache)

    val_loader: Optional[DataLoader] = None
    seq_len = int(cfg.data.get("seq_len", 2))
    if use_frozen_cache:
        ds = B2DFrozenStage1CacheDataset(
            processed_root=cfg.data.processed_root,
            stage1_cache_dir=stage1_cache_dir,
            bev_cache_dir=cfg.data.get("bev_cache_dir", None),
            val=False,
            lru_clips=int(cfg.data.get("lru_clips", 64)),
            max_samples=cfg.data.max_samples,
            seq_len=seq_len,
        )
        val_ds = B2DFrozenStage1CacheDataset(
            processed_root=cfg.data.processed_root,
            stage1_cache_dir=stage1_cache_dir,
            bev_cache_dir=cfg.data.get("bev_cache_dir", None),
            val=True,
            lru_clips=min(16, int(cfg.data.get("lru_clips", 64))),
            max_samples=cfg.data.max_samples,
            seq_len=seq_len,
        )
        val_bs = int(cfg.train.get("val_batch_size", cfg.train.batch_size))
        val_nw = min(4, int(cfg.train.num_workers))
        val_loader = DataLoader(
            val_ds,
            batch_size=val_bs,
            shuffle=False,
            num_workers=val_nw,
            pin_memory=(device.type == "cuda"),
            persistent_workers=False,
            drop_last=False,
        )
    else:
        ds = Bench2DriveHRDataset(
            raw_root=cfg.data.raw_root,
            processed_root=cfg.data.processed_root,
            map_dirs=list(cfg.data.map_dirs),
            image_size=mcfg.image_size,
            max_samples=cfg.data.max_samples,
            load_prev_keyframe=(stage == 2),
            load_sidecars=True,
            load_f2s_bank=(stage == 1),
        )

    nw = int(cfg.train.num_workers)
    loader = DataLoader(
        ds,
        batch_size=int(cfg.train.batch_size),
        shuffle=True,
        num_workers=nw,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(nw > 0),
        drop_last=True,
    )

    params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    n_teacher = sum(p.numel() for p in model.hr_teacher.parameters()) if model.hr_teacher is not None else 0
    n_teacher_req = (
        sum(p.numel() for p in model.hr_teacher.parameters() if p.requires_grad)
        if model.hr_teacher is not None else 0
    )
    assert n_teacher_req == 0, f"HR-v2 teacher must be strictly frozen, got {n_teacher_req} trainable params!"

    base_lr = float(cfg.train.lr)
    min_lr_ratio = float(cfg.train.get("min_lr_ratio", 0.05))
    warmup_steps = int(cfg.train.get("warmup_steps", 200))
    optimizer = torch.optim.AdamW(params, lr=base_lr, weight_decay=float(cfg.train.weight_decay))
    ema_decay = float(cfg.train.get("ema_decay", 0.999))
    ema = TrainableEMA(model, decay=ema_decay) if ema_decay > 0.0 else None

    use_amp = bool(cfg.train.amp) and device.type == "cuda"
    native_bf16 = use_amp and torch.cuda.get_device_capability(device)[0] >= 8
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))
    grad_accum = max(1, int(cfg.train.grad_accum))

    epochs = int(cfg.train.epochs)
    steps_per_epoch = max(1, len(loader) // grad_accum)
    max_steps = int(cfg.train.max_steps) if cfg.train.max_steps else None
    total_steps = max_steps if max_steps is not None else (epochs * steps_per_epoch)
    save_epochs = set(int(x) for x in cfg.train.get("save_epochs", [5, 10, 15, 20]))
    val_max_batches = cfg.train.get("val_max_batches", None)

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_meta = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "stage": stage,
        "use_frozen_cache": use_frozen_cache,
        "seq_len": seq_len,
        "seq_inter_weight": mcfg.seq_inter_weight,
        "belief_dropout": mcfg.belief_dropout,
        "scene_noise_std": mcfg.scene_noise_std,
        "amp_dtype": str(amp_dtype) if use_amp else "float32",
        "train_samples": len(ds),
        "val_samples": len(val_loader.dataset) if val_loader is not None else 0,
        "batch_size": int(cfg.train.batch_size),
        "grad_accum": grad_accum,
        "effective_bs": int(cfg.train.batch_size) * grad_accum,
        "steps_per_epoch": steps_per_epoch,
        "epochs": epochs,
        "max_steps": max_steps,
        "num_workers": nw,
        "lr": base_lr,
        "warmup_steps": warmup_steps,
        "ema_decay": ema_decay,
        "trainable_params": n_trainable,
        "hr_teacher_params": n_teacher,
        "hr_teacher_trainable_params": n_teacher_req,
        "hr_ckpt_path": str(mcfg.hr_ckpt_path),
        "stage1_load_info": stage1_load_info,
        "cliv_cfg": {
            "horizon": mcfg.cliv_horizon,
            "beta_epist": mcfg.cliv_beta_epist,
            "imag_latent_weight": mcfg.cliv_imag_latent_weight,
            "imag_q_weight": mcfg.cliv_imag_q_weight,
            "imag_b2d_weight": mcfg.cliv_imag_b2d_weight,
            "safety_anchor_weight": mcfg.cliv_safety_anchor_weight,
            "anchor_ped_static_weight": mcfg.cliv_anchor_ped_static_weight,
            "use_dual_safety_gate": mcfg.cliv_use_dual_safety_gate,
            "dual_gate_mode": mcfg.cliv_dual_gate_mode,
            "use_bev_route_compliance": mcfg.cliv_use_bev_route_compliance,
            "bev_route_gt_thresh": mcfg.cliv_bev_route_gt_thresh,
            "bev_route_cand_thresh": mcfg.cliv_bev_route_cand_thresh,
        },
    }
    (out_dir / "run_config.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    print(f"[stage{stage}] init: {json.dumps(run_meta)}", flush=True)

    metrics_file = (out_dir / "metrics.jsonl").open("a", encoding="utf-8")

    def _save_ckpt(name: str, epoch_idx: int, g_step: int, val_mets: Optional[Dict[str, float]] = None) -> None:
        payload = {
            "stage": stage,
            "epoch": epoch_idx,
            "global_step": g_step,
            "state_dict": _student_state_dict(model),
            "ema_state_dict": ema.state_dict() if ema is not None else {},
            "val_metrics": val_mets or {},
            "config": run_meta,
        }
        tmp = out_dir / f".{name}.tmp"
        torch.save(payload, tmp)
        os.replace(tmp, out_dir / name)

    global_step = 0
    best_phys = -1.0
    best_val_loss = float("inf")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    for epoch in range(1, epochs + 1):
        if stage == 2:
            _set_stage2_train_modes(model, use_frozen_cache)
        else:
            model.train()
            model.freeze_hr_teacher()
        optimizer.zero_grad(set_to_none=True)
        ep_t0 = time.time()
        win_t0 = time.time()
        win_samples = 0
        reached_max_steps = False

        for step, batch in enumerate(loader):
            batch_dev: Dict[str, torch.Tensor] = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            bs = int(batch_dev["ego_status"].shape[0])
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                if stage == 1:
                    loss, metrics = model.forward_stage1(batch_dev)
                else:
                    loss, metrics = model.forward_stage2(batch_dev, compute_val_metrics=False)
                scaled = loss / grad_accum
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at ep={epoch} step={global_step}: {loss}")
            scaler.scale(scaled).backward()
            win_samples += bs

            if (step + 1) % grad_accum == 0:
                if global_step == 0 and model.hr_teacher is not None:
                    t_grads = sum(
                        1 for p in model.hr_teacher.parameters() if p.grad is not None and p.grad.abs().sum() > 0
                    )
                    assert t_grads == 0, f"Detected non-zero gradient on {t_grads} HR-v2 teacher tensors!"
                    ba_grad = sum(
                        p.grad.abs().sum().item() for p in model.belief_adapter.parameters() if p.grad is not None
                    )
                    sa_grad = sum(
                        p.grad.abs().sum().item()
                        for p in model.cliv_scorer.safety_anchor_head.parameters()
                        if p.grad is not None
                    )
                    print(
                        f"[stage{stage}] grad-audit step=1: hr_teacher_grad_tensors={t_grads} "
                        f"belief_adapter_grad_l1={ba_grad:.4f} safety_anchor_grad_l1={sa_grad:.4f}",
                        flush=True,
                    )
                    assert ba_grad > 0.0, "belief_adapter received zero gradient!"

                lr_now = _cosine_lr(global_step, total_steps, base_lr, warmup_steps, min_lr_ratio)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr_now

                scaler.unscale_(optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, float(cfg.train.grad_clip)))
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                if ema is not None:
                    ema.update(model)
                global_step += 1

                if global_step == 1 or global_step % int(cfg.train.log_every) == 0 or (
                    max_steps is not None and global_step >= max_steps
                ):
                    dt_win = max(time.time() - win_t0, 1e-6)
                    sps = win_samples / dt_win
                    peak_gb = (
                        torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                        if device.type == "cuda" else 0.0
                    )
                    row = {
                        "split": "train",
                        "epoch": epoch,
                        "step": global_step,
                        "lr": round(lr_now, 7),
                        "grad_norm": round(grad_norm, 4),
                        "samples_per_s": round(sps, 2),
                        "peak_vram_gb": round(peak_gb, 3),
                    }
                    for k, v in sorted(metrics.items()):
                        row[k] = round(float(v), 6)
                    metrics_file.write(json.dumps(row) + "\n")
                    metrics_file.flush()
                    print(
                        f"[stage{stage} ep={epoch}/{epochs} step={global_step}/{total_steps}] "
                        f"tot={row.get('stage2_total', 0):.4f} kl={row.get('mrcmbd_kl', 0):.4f} "
                        f"det={row.get('mrcmbd_deter', 0):.4f} emb={row.get('mrcmbd_embed', 0):.4f} "
                        f"bev={row.get('mrcmbd_aux_bev', 0):.4f} iou={row.get('bev_aux_iou', 0):.4f} "
                        f"lat={row.get('imag_latent', 0):.4f} q={row.get('imag_q_l1', 0):.4f} "
                        f"b2d={row.get('imag_b2d_l1', 0):.4f} saf={row.get('safety_anchor_total', 0):.4f} "
                        f"dcos={row.get('belief_deter_cos', 0):.4f} gn={grad_norm:.2f} "
                        f"lr={lr_now:.2e} {sps:.1f}samp/s vram={peak_gb:.2f}G",
                        flush=True,
                    )
                    win_t0 = time.time()
                    win_samples = 0

                if max_steps is not None and global_step >= max_steps:
                    reached_max_steps = True
                    break

        ep_sec = time.time() - ep_t0
        val_mets: Optional[Dict[str, float]] = None
        if stage == 2 and val_loader is not None:
            backup = ema.swap_in(model) if ema is not None else None
            try:
                val_mets = run_stage2_validation(
                    model,
                    val_loader,
                    device,
                    use_amp,
                    amp_dtype,
                    max_batches=val_max_batches,
                )
            finally:
                if ema is not None and backup is not None:
                    ema.restore(model, backup)
            val_row = {
                "split": "val",
                "epoch": epoch,
                "step": global_step,
                "ep_sec": round(ep_sec, 1),
                **val_mets,
            }
            metrics_file.write(json.dumps(val_row) + "\n")
            metrics_file.flush()
            print(
                f"[stage{stage} VAL ep={epoch}/{epochs} step={global_step}] "
                f"tot={val_mets.get('stage2_total', 0):.4f} dcos={val_mets.get('belief_deter_cos', 0):.4f} "
                f"iou={val_mets.get('bev_aux_iou', 0):.4f} "
                f"cliv_phys={val_mets.get('cliv_selected_phys', 0):.4f} "
                f"(nc={val_mets.get('cliv_selected_nc', 0):.4f} dac={val_mets.get('cliv_selected_dac', 0):.4f} "
                f"ungated={val_mets.get('cliv_ungated_phys', 0):.4f} s1={val_mets.get('s1_selected_phys', 0):.4f}) "
                f"cliv_q={val_mets.get('cliv_selected_q', 0):.2f} "
                f"cliv_ade={val_mets.get('cliv_selected_ade', 0):.3f} "
                f"oracle_ade={val_mets.get('oracle_ade', 0):.3f} "
                f"ep_sec={ep_sec:.1f}s val_sec={val_mets.get('val_sec', 0):.1f}s",
                flush=True,
            )

        _save_ckpt("last.ckpt", epoch, global_step, val_mets)
        if val_mets is not None:
            v_phys = float(val_mets.get("cliv_selected_phys", -1.0))
            v_loss = float(val_mets.get("stage2_total", float("inf")))
            if v_phys > best_phys:
                best_phys = v_phys
                _save_ckpt("best.ckpt", epoch, global_step, val_mets)
            if v_loss < best_val_loss:
                best_val_loss = v_loss
                _save_ckpt("best_loss.ckpt", epoch, global_step, val_mets)
        if epoch in save_epochs:
            _save_ckpt(f"epoch_{epoch:02d}.ckpt", epoch, global_step, val_mets)

        if reached_max_steps:
            break

    metrics_file.close()


if __name__ == "__main__":
    main()
