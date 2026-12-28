#!/usr/bin/env python3
"""Benchmark DinoDrift-HR parameters, 4-Cam 1148x672 single-frame inference latency, and Stage-1/2 VRAM."""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

PACK_ROOT = Path(__file__).resolve().parents[1]
if str(PACK_ROOT) not in sys.path:
    sys.path.insert(0, str(PACK_ROOT))

from dino_drift_hr.config import DinoDriftHRConfig  # noqa: E402
from dino_drift_hr.model import DinoDriftHRModel  # noqa: E402
from dino_drift_hr.train_drift_hr import _configure_trainable_params  # noqa: E402

REF_DIR = Path("/home/syk/.config/orca/chat-scratch/ed814c11696f208ea3492fa192ca5c08/hr_v2_ref")
VISUAL_WARMSTART = Path("/home/syk/workspace/planner-navsim/bench2drive/exp/crzr_b2d_v2_scene_align/epoch_20.ckpt")


def count_params(module) -> int:
    return sum(p.numel() for p in module.parameters())


def count_trainable(module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def bench_vram(stage: int, batch_size: int, grad_ckpt: bool, amp_dtype: torch.dtype) -> float:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    cfg = DinoDriftHRConfig(
        image_size=(1148, 672),
        grad_checkpointing=grad_ckpt,
        hr_ckpt_path=str(REF_DIR / "ckpt/15004.pt"),
        hr_config_path=str(REF_DIR / "ckpt/config.json"),
        cliv_horizon=30,
    )
    model = DinoDriftHRModel(cfg, load_visual_warmstart=False).cuda()
    _configure_trainable_params(model, stage)
    model.train()

    batch = {
        "image": torch.randn(batch_size, 4, 3, 672, 1148, device="cuda"),
        "ego_status": torch.randn(batch_size, 13, device="cuda"),
        "gt_trajectory": torch.randn(batch_size, 8, 3, device="cuda"),
        "bev_image": torch.randint(0, 2, (batch_size, 128, 128, 18), device="cuda", dtype=torch.uint8) * 255,
        "hr_state": torch.randn(batch_size, 10, device="cuda"),
        "prev_bev_image": torch.randint(0, 2, (batch_size, 128, 128, 18), device="cuda", dtype=torch.uint8) * 255,
        "prev_hr_state": torch.randn(batch_size, 10, device="cuda"),
        "actions_10hz": torch.tanh(torch.randn(batch_size, 5, 2, device="cuda")),
        "is_first": torch.zeros(batch_size, device="cuda"),
        "boxes": torch.zeros(batch_size, 9, 24, 5, device="cuda"),
        "bmask": torch.zeros(batch_size, 9, 24, device="cuda", dtype=torch.bool),
        "drivable": torch.ones(batch_size, 120, 100, device="cuda", dtype=torch.uint8) * 255,
        "future_dino_2s": torch.randn(batch_size, 384, device="cuda"),
    }
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
        loss, _ = model.forward_stage1(batch) if stage == 1 else model.forward_stage2(batch)
    loss.backward()
    torch.cuda.synchronize()
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
    del model, batch, loss
    torch.cuda.empty_cache()
    return peak_gb


def main():
    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(dev)
    native_bf16 = torch.cuda.get_device_capability(dev)[0] >= 8
    amp_dtype = torch.bfloat16 if native_bf16 else torch.float16

    cfg = DinoDriftHRConfig(
        image_size=(1148, 672),
        hr_ckpt_path=str(REF_DIR / "ckpt/15004.pt"),
        hr_config_path=str(REF_DIR / "ckpt/config.json"),
        visual_warmstart_path=str(VISUAL_WARMSTART),
        cliv_horizon=30,
    )
    model = DinoDriftHRModel(cfg, load_visual_warmstart=True).to(dev)

    # Parameter breakdown (training vs deployment after strip_training_heads)
    param_breakdown = {
        "vision_total": count_params(model.vision),
        "vision_lora_scene_neck": sum(
            p.numel() for n, p in model.vision.named_parameters()
            if any(t in n for t in ("linear_a_", "linear_b_", "scene_embeds", "neck"))
        ),
        "planner_dino_drift_head": count_params(model.planner),
        "belief_adapter_total_with_aux": count_params(model.belief_adapter),
        "belief_adapter_aux_bev_only": count_params(model.belief_adapter.aux_bev_head),
        "cliv_scorer_safety_anchor": count_params(model.cliv_scorer),
        "stage1_future_dino_head": count_params(model.future_dino_head),
        "hr_teacher_frozen_total": count_params(model.hr_teacher),
        "hr_teacher_deploy_dynamics_and_heads": (
            count_params(model.hr_teacher.dynamics)
            + count_params(model.hr_teacher.heads)
            + count_params(model.hr_teacher.value)
        ),
        "total_training_params": count_params(model),
    }

    model.strip_training_heads()
    model.eval()
    param_breakdown["belief_adapter_deploy_no_aux"] = count_params(model.belief_adapter)
    param_breakdown["total_deploy_params_excl_hr_bev_encoder"] = (
        count_params(model.vision)
        + count_params(model.planner)
        + count_params(model.belief_adapter)
        + count_params(model.cliv_scorer)
        + param_breakdown["hr_teacher_deploy_dynamics_and_heads"]
    )

    # Latency benchmark (full 4-Cam 1148x672, H=30 CLIV rollout, 20 modes)
    img = torch.randn(1, 4, 3, 672, 1148, device=dev)
    ego = torch.randn(1, 13, device=dev)
    acts5 = torch.tanh(torch.randn(1, 5, 2, device=dev))
    belief = None

    def run_once(use_amp: bool):
        nonlocal belief
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model.infer_step(img, ego, real_actions_10hz=acts5 if belief is not None else None, belief_state=belief)
        torch.cuda.synchronize()
        belief = out["belief_state"]
        return (time.perf_counter() - t0) * 1000.0

    # Warmup
    for _ in range(5):
        run_once(True)
    lat_amp = [run_once(True) for _ in range(25)]

    belief = None
    for _ in range(3):
        run_once(False)
    lat_fp32 = [run_once(False) for _ in range(15)]

    # Breakdown by stage (AMP)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        scene = model.vision(img)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        cam_emb, _ = model.belief_adapter(scene, ego, return_aux=False)
        post, _ = model.belief_filter.step(model.hr_teacher.dynamics, belief, acts5, cam_emb, torch.zeros(1, device=dev))
        bf = model.hr_teacher.dynamics.get_feat(post)
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        cands, _, _, _ = model.planner(scene, ego, belief_feat=bf)
        torch.cuda.synchronize()
        t3 = time.perf_counter()
        _ = model.cliv_scorer(model.hr_teacher, post, cands, ego_speed=ego[:, 3])
        torch.cuda.synchronize()
        t4 = time.perf_counter()

    del model, img, ego, acts5, belief
    torch.cuda.empty_cache()

    # VRAM profiles (5070 Ti 16GB target vs 4090 48GB target)
    vram = {
        "stage1_bs1_gradckpt_amp_gb": round(bench_vram(1, 1, True, amp_dtype), 2),
        "stage1_bs2_gradckpt_amp_gb": round(bench_vram(1, 2, True, amp_dtype), 2),
        "stage2_bs4_amp_gb": round(bench_vram(2, 4, False, amp_dtype), 2),
        "stage2_bs8_amp_gb": round(bench_vram(2, 8, False, amp_dtype), 2),
    }

    report = {
        "gpu": gpu_name,
        "amp_dtype": str(amp_dtype),
        "params": param_breakdown,
        "latency_ms_amp": {
            "mean": round(float(np.mean(lat_amp)), 2),
            "p50": round(float(np.median(lat_amp)), 2),
            "p95": round(float(np.percentile(lat_amp, 95)), 2),
            "breakdown_ms": {
                "four_view_encoder": round((t1 - t0) * 1000.0, 2),
                "mrcmbd_adapter_and_5step_filter": round((t2 - t1) * 1000.0, 2),
                "dino_drift_head_20modes": round((t3 - t2) * 1000.0, 2),
                "cliv_scorer_20x30_rollout": round((t4 - t3) * 1000.0, 2),
            },
        },
        "latency_ms_fp32": {
            "mean": round(float(np.mean(lat_fp32)), 2),
            "p50": round(float(np.median(lat_fp32)), 2),
            "p95": round(float(np.percentile(lat_fp32, 95)), 2),
        },
        "vram_gb": vram,
    }
    print(json.dumps(report, indent=2))
    out_p = PACK_ROOT / "benchmark_results.json"
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
