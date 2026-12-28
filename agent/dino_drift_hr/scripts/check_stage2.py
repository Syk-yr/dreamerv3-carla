"""Real-weight 2 Hz inference smoke test, without CARLA. Run as a module from HR."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from ..config import DinoDriftHRConfig
from ..inference import load_inference_weights
from ..model import DinoDriftHRModel


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, default=Path("/root/autodl-fs/b2d_eval_220/assets"))
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    torch.manual_seed(1002)
    teacher = args.assets / "HR-v2-multitown"
    cfg = DinoDriftHRConfig(
        condition_on_belief=False, use_aux_bev_head=False,
        anchor_path=str(Path(__file__).resolve().parents[1] / "assets/anchor_traj_20_b2d.pt"),
        hr_ckpt_path=str(teacher / "1200000.pt"), hr_config_path=str(teacher / "config.json"),
    )
    model = DinoDriftHRModel(cfg)
    report = load_inference_weights(model, args.assets / "stage2_hrv2_1.2m_v3_seq4_best_loss.ckpt")
    if not report["ema_keys"]:
        raise RuntimeError("Stage-2 EMA missing")
    model.cuda()
    x = torch.randn(1, 4, 3, 672, 1148, device="cuda")
    status = torch.randn(1, 13, device="cuda")
    controls = torch.zeros(1, 5, 2, device="cuda")
    torch.cuda.reset_peak_memory_stats()
    timings, belief = [], None
    shapes = {"candidates": (1, 20, 8, 3), "phys_scores": (1, 20), "q_h": (1, 20), "s_safe_cliv": (1, 20)}
    for i in range(args.repeats + 3):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model.infer_step(x, status, belief_state=belief, real_actions_10hz=controls if i else None)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - t) * 1000
        if i >= 3:
            timings.append(elapsed)
        for k, shape in shapes.items():
            if tuple(out[k].shape) != shape or not torch.isfinite(out[k]).all():
                raise ValueError(f"Invalid {k}: {out[k].shape}")
        belief = out["belief_state"]
    report.update(shapes=shapes, finite=True, batch=1, repeats=len(timings), dtype="bfloat16",
                  median_ms=statistics.median(timings), mean_ms=statistics.mean(timings),
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 2**20,
                  peak_reserved_mib=torch.cuda.max_memory_reserved() / 2**20)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
