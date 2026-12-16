#!/usr/bin/env python3
"""Factorial generator/selector comparison on cached training frames only.

These are 2-second logged-future geometry diagnostics. A different plan
could have changed other actors' reactions. No test-time feature or closed
loop score is computed, and this file never changes model selection.
"""
import argparse
import csv
import json
from pathlib import Path
from statistics import fmean

import numpy as np
import torch

from audit_disco_checkpoint import _DINO, model_config, TARGET_DIM, World4ScorerDiscoModel
import disco_dense as dense
from disco_runner import write_json, _sha256_file


INPUTS = ("scene_features", "ego_status", "route_pts", "route_mask", "prev_plan_ego", "has_prev")
META = ("route", "skill", "kind", "policy_version")
PAIRS = (("overall", "g0s0", "gs"), ("generator_only", "g0s0", "gs0"),
         ("selector_only", "g0s0", "g0s"), ("selector_on_current", "gs0", "gs"),
         ("residual_on_current", "gs_without_residual", "gs"))


def load_batch(paths, device):
    samples, records = [], []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            records.append({k: data[k].item() for k in META})
            samples.append({k: data[k] for k in data.files if k not in META})
    data = {k: torch.as_tensor(np.stack([r[k] for r in samples]), device=device) for k in samples[0]}
    return {k: data[k] for k in INPUTS}, data, records


def describe(out, frame, label, rows, *, residual=True):
    p = out["proposals"]
    scores = out["total_utility"]
    if not residual:
        scores = scores - out["delta_rl"]
    flags = dense.classify(p, scores, frame)
    if not flags["valid"].all():
        raise ValueError("Incomplete two-second future or missing drivable mask")
    chosen = scores.argmax(1)
    idx = torch.arange(len(p), device=p.device)
    real_x = frame["realized_ego_traj"][:, dense.HORIZON - 1, 0].clamp(0., 6.)
    x = p[:, :, dense.HORIZON - 1, 0]
    enough = (x >= real_x[:, None] * .5) & flags["clear"]
    for i, row in enumerate(rows):
        row.update({
            label + "_slot": int(chosen[i]),
            label + "_risk": bool(flags["risky"][idx, chosen][i]),
            label + "_clear": bool(flags["clear"][idx, chosen][i]),
            label + "_forward": float(x[idx, chosen][i]),
            label + "_clear_slots": int(flags["clear"][i].sum()),
            label + "_progress_slots": int(enough[i].sum()),
            "assess_progress": bool(flags["moving"][i] and not frame["stop_in_window"][i]),
        })


@torch.inference_mode()
def analyze(paths, original, tuned, policy, device, batch_size=16):
    kwargs = dict(temperature=1., route_align_weight=policy["route_align_weight"],
                  inertial_weight=policy["inertial_weight"])
    all_rows = []
    for offset in range(0, len(paths), batch_size):
        obs, labels, rows = load_batch(paths[offset:offset + batch_size], device)
        # Logged futures have no path to the planner.
        a = original.forward_flat(obs, **kwargs)
        b = tuned.forward_flat(obs, **kwargs)
        gs0 = original.forward_flat(obs, proposal_pool=b["proposals"], **kwargs)
        g0s = tuned.forward_flat(obs, proposal_pool=a["proposals"], **kwargs)
        torch.testing.assert_close(gs0["proposals"], b["proposals"], rtol=0, atol=0)
        torch.testing.assert_close(g0s["proposals"], a["proposals"], rtol=0, atol=0)
        describe(a, labels, "g0s0", rows, residual=False)
        describe(gs0, labels, "gs0", rows, residual=False)
        describe(g0s, labels, "g0s", rows)
        describe(b, labels, "gs_without_residual", rows, residual=False)
        describe(b, labels, "gs", rows)
        shift = (b["proposals"][..., :2] - a["proposals"][..., :2]).norm(dim=-1)
        for i, row in enumerate(rows):
            row["mean_shift_m"] = float(shift[i].mean())
            row["mean_abs_residual"] = float(b["delta_rl"][i].abs().mean())
        all_rows.extend(rows)
    return all_rows


def summarize(rows):
    result = dict(frames=len(rows), mean_shift_m=fmean(r["mean_shift_m"] for r in rows),
                  mean_abs_residual=fmean(r["mean_abs_residual"] for r in rows))
    moving = [r for r in rows if r["assess_progress"]]
    result["moving_frames"] = len(moving)
    for k in ("g0s0", "gs"):
        result[k] = dict(mean_clear_slots=fmean(r[k + "_clear_slots"] for r in rows),
                         zero_clear=sum(not r[k + "_clear_slots"] for r in rows),
                         zero_progress_slots=sum(not r[k + "_progress_slots"] for r in moving),
                         selected_risk=sum(r[k + "_risk"] for r in rows))
    for label, a, b in PAIRS:
        result[label] = dict(
            changed_slot=sum(r[a + "_slot"] != r[b + "_slot"] for r in rows),
            risk_to_clear=sum(r[a + "_risk"] and r[b + "_clear"] for r in rows),
            clear_to_risk=sum(r[a + "_clear"] and r[b + "_risk"] for r in rows),
            risk_removed=sum(r[a + "_risk"] and not r[b + "_risk"] for r in rows),
            risk_added=sum(not r[a + "_risk"] and r[b + "_risk"] for r in rows),
            delta_forward_m=fmean(r[b + "_forward"] - r[a + "_forward"] for r in moving) if moving else None)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("examples", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--base", type=Path, default=Path("bench2drive/b2d_agent/weights/w4s_b2d_route_tp_ep14.ckpt"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    paths = sorted(args.examples.glob("RouteScenario_*.npz"))
    if not paths:
        parser.error("No training examples")
    cfg = model_config.build_b2d_config(_DINO, ego_status_dim=11 + TARGET_DIM)

    def load(path):
        model = World4ScorerDiscoModel(cfg, base_ckpt_path=str(path))
        model._loaded_learner_state = None
        return model.to(args.device).eval().requires_grad_(False)

    ck_hash = _sha256_file(args.checkpoint)
    policy = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["policy_config"]
    rows = analyze(paths, load(args.base), load(args.checkpoint), policy, args.device)
    if _sha256_file(args.checkpoint) != ck_hash:
        raise ValueError("Checkpoint changed during analysis")
    summary = dict(source="training_logged_futures_only", base_sha256=_sha256_file(args.base),
                   checkpoint_sha256=ck_hash, examples=str(args.examples), all=summarize(rows))
    for key in ("kind", "skill"):
        summary["by_" + key] = {name: summarize([r for r in rows if r[key] == name])
                                for name in sorted({r[key] for r in rows})}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.out.with_suffix(".json"), summary)
    print(json.dumps(summary["all"], indent=2))


if __name__ == "__main__":
    main()
