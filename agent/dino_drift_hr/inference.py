"""Shared checkpoint loading for offline checks, closed-loop fine-tuning and evaluation."""
from pathlib import Path

import torch


def load_inference_weights(model, checkpoint, *, use_ema=True):
    """Keep the separately loaded teacher and overlay the partial Stage-2 EMA on Stage-1."""
    checkpoint = Path(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    weights = dict(payload.get("state_dict", payload))
    ema = (payload.get("ema_state_dict") or {}) if use_ema else {}
    weights.update(ema)
    training_only = ("belief_adapter.aux_bev_head.", "future_dino_head.", "hr_teacher.")
    if model.phys_scorer is None:
        training_only += ("phys_scorer.",)
    weights = {k: v for k, v in weights.items() if not k.startswith(training_only)}
    core = ("vision.", "planner.", "phys_scorer.")
    if model.use_hr_teacher:
        core += ("belief_adapter.", "cliv_scorer.")
    missing, unexpected = model.load_state_dict(weights, strict=False)
    missing = [k for k in missing if k.startswith(core)]
    unexpected = [k for k in unexpected if k.startswith(core)]
    if missing or unexpected:
        raise RuntimeError(f"Incompatible core in {checkpoint}: missing={missing[:8]}, unexpected={unexpected[:8]}")
    model.strip_training_heads()
    model.requires_grad_(False).eval()
    return dict(core_missing=len(missing), core_unexpected=len(unexpected), ema_keys=len(ema),
                ema_numel=sum(t.numel() for t in ema.values()), loaded_keys=len(weights))
