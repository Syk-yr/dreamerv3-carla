"""Compare independent V6-HD, V5-HD and optional V4-HD controls on cached validation routes.

Run as python -m agent.dino_drift_hr.distilled_scorer.eval_independent --help.
The inference pass finishes and saves its decisions before any original scores or
evaluation labels are opened. Only the comparison pass reads those files.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ..physical_metrics import composite_physical_score
from .model import load_distilled_scorer, probs_to_safe_logits
from .train import build_history_indices, _classify_val_collisions
from .train_hd import _eval_prob_metrics
from .v6 import moving_center_counts, rasterize_obb, summarize_future_metrics


def export_independent(source, dest, mode):
    if source.resolve() == dest.resolve():
        raise ValueError("Keep the original checkpoint for the comparison")
    payload = torch.load(source, map_location="cpu", weights_only=False)
    cfg = payload["scorer_config"]
    if cfg.get("arch") != "geo_stbev_hd" or cfg.get("version", 4) != 4 or cfg["fusion_mode"] != "bl_sdac":
        raise ValueError("Expected the original bl_sdac V4-HD checkpoint")
    payload.pop("val_metrics", None)
    payload["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    payload["scorer_config"] = dict(cfg, fusion_mode=mode)
    torch.save(payload, dest)


def load_array(root, key):
    return np.load(root / (key + ".npy"), mmap_mode="r")


@torch.inference_mode()
def predict(args, rows, sample_idx, history, candidates, mode, source, *, future_ablation="none"):
    checkpoint = source
    if mode in ("independent", "independent_safety"):
        checkpoint = args.out_dir / f"{mode}.ckpt"
        if checkpoint.resolve() == args.checkpoint.resolve():
            raise ValueError("Control export would overwrite the primary checkpoint")
        export_independent(source, checkpoint, mode)
    world = mode.startswith("v6") and getattr(args, "world_metrics", False)
    model, metadata = load_distilled_scorer(checkpoint, device=args.device, include_training_heads=world)
    occupancy = []
    expected_version = 6 if mode.startswith("v6") else 5 if mode == "v5" else 4
    if not model.independent_scoring or model.config.version != expected_version:
        raise ValueError(f"Incompatible checkpoint for {mode}")
    metadata["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    cache = args.patch_cache_dir
    geo = load_array(cache, "geo_bev_28x18")
    patches = load_array(cache, "patches_6x10") if model.use_coarse_patches else None
    rel = load_array(cache, "rel_poses_3f")
    with np.load(args.processed_root / "sidecar_route_tp.npz") as sidecar:
        ego = sidecar["ego"][sample_idx].astype(np.float16)
    logits, probs, short, distances = [], [], [], []
    for start in range(0, len(rows), args.batch_size):
        batch = slice(start, start + args.batch_size)
        hist = history[batch]
        def tensor(x):
            return torch.as_tensor(x, device=args.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=args.device.type == "cuda"):
            out = model(tensor(geo[hist]), tensor(ego[hist]).float(), tensor(rel[rows[batch]]).float(),
                        candidates[batch].to(args.device), patches_hist=tensor(patches[hist]) if patches is not None else None,
                        future_ablation=future_ablation, return_aux=world)
        if world:
            # Pack only the GT occupancy head decisions. No privileged inputs in this pass.
            occ = (out["pred_occ"] > 0).cpu().numpy()
            occupancy.append(np.packbits(occ.reshape(len(occ), 9, -1), axis=-1))
        logits.append(out["safety_logits"].cpu())
        probs.append(out["phys_probs"].cpu())
        if mode == "v5":
            short.append(out["ep_short_logit"].sigmoid().cpu())
            distances.append(out["ep_distance_m"].cpu())
    logits, probs = torch.cat(logits), torch.cat(probs)
    if not torch.isfinite(probs).all() or not torch.isfinite(logits).all():
        raise ValueError("Non-finite independent scores")
    # train_hd.run_validation applies sigmoid on CPU before FP16 rounding. CUDA
    # sigmoid can land on the opposite side of a rounding boundary by one ULP.
    safety = logits.sigmoid()
    torch.testing.assert_close(probs[..., :3], safety, atol=1e-6, rtol=1e-6)
    rounded = torch.cat([safety, probs[..., 3:]], dim=-1).half().float()
    selected = composite_physical_score(rounded).argmax(1)
    metadata["rounding_changes"] = int((selected != composite_physical_score(probs).argmax(1)).sum())
    scene = {}
    if mode == "v5":
        scene = dict(short_probability=torch.cat(short).numpy(), distance_m=torch.cat(distances).numpy())
        if not all(np.isfinite(x).all() for x in scene.values()):
            raise ValueError("Non-finite scene progress predictions")
    np.savez(args.out_dir / f"{mode}_predictions.npz", rows=rows, sample_idx=sample_idx[rows],
             safety_logits=logits.numpy(), probabilities=probs.numpy(), selected=selected.numpy(), **scene)
    if world:
        metadata["packed_occupancy"] = np.concatenate(occupancy, axis=0)
    print(f"{mode} saved {len(selected)} decisions before opening controls or labels.")
    return logits, rounded, metadata


def route_ids(processed, sample_idx, val):
    with (processed / "samples.jsonl").open() as stream:
        routes = np.asarray([json.loads(line)["clip"].split("_Weather")[0] for line in stream])[sample_idx]
    if set(routes[val]) & set(routes[~val]):
        raise ValueError("Train/validation routes overlap")
    return np.unique(routes[val], return_inverse=True)


def collision_masks(args, candidates, indices, occupancy):
    with np.load(args.processed_root / "boxes_sidecar.npz") as data:
        boxes, mask = data["boxes"][indices], data["bmask"][indices]
    parts = []
    totals = {name: torch.zeros(4, 8, dtype=torch.long) for name in occupancy}
    for start in range(0, len(indices), args.batch_size):
        b = slice(start, start + args.batch_size)
        bx, bm = (torch.as_tensor(x[b], device=args.device) for x in (boxes, mask))
        h = _classify_val_collisions(candidates[b].to(args.device), bx, bm)
        parts.append([x.cpu() for x in h])
        if occupancy:
            gt = rasterize_obb(bx[:, 1:], bm[:, 1:], (56, 36)).bool()
            for name, packed in occupancy.items():
                occ = np.unpackbits(packed[b], axis=-1).reshape(-1, 9, 56, 36)
                occ = torch.as_tensor(occ, device=args.device)
                future = occ[:, 1:].bool()
                totals[name][0] += (future & gt).sum((0, 2, 3)).cpu()
                totals[name][1] += (future | gt).sum((0, 2, 3)).cpu()
                totals[name][2:] += moving_center_counts(occ, bx, bm).cpu()
    world = {name: summarize_future_metrics(x[0], x[1], x[2:]) for name, x in totals.items()}
    return [torch.cat(t).numpy() for t in zip(*parts)], world


def paired_results(selected, gt, groups, *, seed=2027, n_boot=10_000):
    """Resample whole routes. Weight frames equally within each bootstrap replicate."""
    counts = np.bincount(groups)
    n = len(counts)
    samples = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=n_boot)
    denominator = (samples @ counts)[:, None]
    names = ("nc", "dac", "ttc", "ep", "comfort", "phys", "regret")
    values = composite_physical_score(gt)
    regret = values.amax(1, keepdim=True) - values
    targets = torch.cat([gt, values[..., None], regret[..., None]], -1).numpy()
    y = {k: targets[np.arange(len(groups)), idx] for k, idx in selected.items()}
    summary = {}
    for name, scores in y.items():
        refs = ("stage1", "bl_sdac", "solo")
        if name.startswith("v6"):
            refs += tuple(k for k in ("v5", "v6", "v6_A", "v6_B", "v6_C", "v6_D", "independent",
                                      "three_only", "v6_neutral_ep") if k != name)
        if name == "v5":
            refs += ("three_only", "independent", "v5_neutral_ep")
        for ref in refs:
            if ref not in selected or name == ref or name == "stage1" or (name == "bl_sdac" and ref == "solo"):
                continue
            diff = scores.astype(np.float64) - y[ref]
            sums = np.zeros((n, len(names)))
            np.add.at(sums, groups, diff)
            ci = np.quantile((samples @ sums) / denominator, [0.025, 0.975], axis=0)
            summary[f"{name}_minus_{ref}"] = dict(
                changed=int(np.count_nonzero(selected[name] != selected[ref])),
                rescued=int((diff[:, 0] > 0).sum()), new=int((diff[:, 0] < 0).sum()),
                metrics={key: dict(delta=float(diff[:, j].mean()), ci95=ci[:, j].tolist())
                         for j, key in enumerate(names)})
    return summary


def route_choices(probs, bonus):
    """Reproduce the SensorAgent's robust route_align=4 selection on fixed recorded frames."""
    from ..b2d_sensor_agent import compute_robust_score_scale

    values = composite_physical_score(probs).numpy()
    log = np.log(np.clip(values, 1e-4, 1.0))
    scale = np.asarray([compute_robust_score_scale(x, phys_probs=p, is_log_score=True)
                        for x, p in zip(log, values)], dtype=np.float32)
    scale[scale <= 1e-6] = 0
    return (log + 4.0 * scale[:, None] * bonus).argmax(1)


def compare(args, rows, indices, groups, candidates, predictions, v4_source=None, v4_logits=None, occupancy=None):
    stage1 = torch.from_numpy(load_array(args.s1_cache_dir, "phys_probs")[rows]).float()
    predictions = {"stage1": stage1, **predictions}
    if v4_source is not None:
        original, _ = load_distilled_scorer(v4_source)
        base = probs_to_safe_logits(stage1)
        for mode in ("bl_sdac", "solo"):
            fused = original.fuse_with_stage1(v4_logits, base, fusion_mode=mode)
            predictions[mode] = fused.sigmoid().half().float()
        independent = predictions["independent"]
        torch.testing.assert_close(independent[..., :3], predictions["solo"][..., :3])
        predictions["solo_nav_ep"] = torch.cat([independent[..., :4], predictions["solo"][..., 4:]], -1)
    primary_key = "v6" if "v6" in predictions else "v5" if "v5" in predictions else "independent"
    if primary_key != "independent":
        neutral = predictions[primary_key].clone()
        neutral[..., 3] = 1.0
        predictions[primary_key + "_neutral_ep"] = neutral
    selected = {k: composite_physical_score(p).argmax(1).numpy() for k, p in predictions.items()}
    np.savez(args.out_dir / "selections.npz", rows=rows, groups=groups, **selected)
    np.savez(args.out_dir / "probabilities.npz", **{k: p.numpy() for k, p in predictions.items()})
    replay = None
    if args.route_replay is not None:
        with np.load(args.route_replay) as data:
            np.testing.assert_array_equal(data["sample_idx"], indices)
            bonus = data["bonus"]
        if bonus.shape != candidates.shape[:2] or not np.isfinite(bonus).all():
            raise ValueError("Expected finite route bonuses for the same validation proposals")
        replay = {k: route_choices(p, bonus) for k, p in predictions.items()}
        np.savez(args.out_dir / "route_align_4.npz", rows=rows, groups=groups, **replay)

    gt = torch.from_numpy(load_array(args.patch_cache_dir, "orig_phys")[rows]).float()
    masks, world = collision_masks(args, candidates, indices, occupancy or {})
    np.testing.assert_array_equal(masks[0], (gt[..., 0] < 0.5).numpy())
    unavoidable = int(masks[0].all(1).sum())

    def summarize(choices, align):
        summary = {}
        for name, probs in predictions.items():
            m = _eval_prob_metrics(probs, stage1, gt, *masks, sel=torch.from_numpy(choices[name]),
                                   s1_sel=torch.from_numpy(choices["stage1"]))
            m["collisions"] = int(masks[0][np.arange(len(rows)), choices[name]].sum())
            m["avoidable"] = m["collisions"] - unavoidable
            summary[name] = m
            print(f"route_align={align}", name, m["collisions"], m["selected_phys"], m["gates_count"], flush=True)
        return dict(summary=summary, paired=paired_results(choices, gt, groups))

    report = summarize(selected, 0)
    if world:
        report["world_metrics"] = world
    if replay is not None:
        report["route_align_4"] = summarize(replay, 4)
    primary = predictions[primary_key]
    report.update(all_modes_collide=unavoidable,
                  comfort_match=float((primary[..., 4] == gt[..., 4]).float().mean()))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "s1-cache-dir", "patch-cache-dir", "processed-root", "out-dir"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--v4-checkpoint", type=Path,
                        help="Original bl_sdac control for V5/V6")
    parser.add_argument("--world-metrics", action="store_true",
                        help="Measure eight-step IoU and moving-center recall using full V6 checkpoints")
    parser.add_argument("--future-ablations", action="store_true",
                        help="Replay the primary V6 checkpoint with frozen and permuted future BEV")
    parser.add_argument("--v6-control", type=Path, action="append", default=[],
                        help="Additional V6 group checkpoint for paired comparisons (repeatable)")
    parser.add_argument("--v5-checkpoint", type=Path, help="Optional V5 control for V6")
    parser.add_argument("--route-replay", type=Path,
                        help="Optional NPZ with ordered sample_idx and route bonus [N, M]")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=torch.device, default="cuda")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    s1 = args.s1_cache_dir
    cache = json.loads((args.patch_cache_dir / "meta.json").read_text())
    if hashlib.sha256((s1 / "sample_idx.npy").read_bytes()).hexdigest() != cache["s1_sample_idx_sha256"]:
        raise ValueError("Mismatched candidate and visual cache order")
    if json.loads((s1 / "meta.json").read_text())["ckpt_sha256"] != cache["stage1_sha256"]:
        raise ValueError("Mismatched frozen planner weights")
    val = load_array(s1, "is_val").astype(bool)
    rows = np.flatnonzero(val)
    sample_idx = load_array(s1, "sample_idx")
    names, groups = route_ids(args.processed_root, sample_idx, val)
    history = build_history_indices(load_array(s1, "prev_cache_idx"), val, num_frames=3)[rows]
    candidates = torch.from_numpy(load_array(s1, "candidates")[rows]).float()
    print(f"{len(rows)} validation frames, {len(names)} routes, {candidates.shape[1]} modes per frame")
    config = torch.load(args.checkpoint, map_location="cpu", weights_only=False)["scorer_config"]
    predictions, rounding = {}, {}
    v4_logits, v4_source, v4_info = None, args.v4_checkpoint, None
    version = config.get("version", 4)
    if version != 6 and (args.world_metrics or args.future_ablations or args.v6_control or args.v5_checkpoint):
        parser.error("V6 controls and future ablations require a V6 primary checkpoint")
    checkpoints, occupancy = {}, {}

    def evaluate(mode, path, intervention="none"):
        _, predictions[mode], info = predict(args, rows, sample_idx, history, candidates,
                                             mode, path, future_ablation=intervention)
        if "packed_occupancy" in info:
            occupancy[mode] = info.pop("packed_occupancy")
        rounding[mode] = info["rounding_changes"]
        checkpoints[mode] = dict(sha256=info["source_sha256"], epoch=info.get("epoch"),
                                 v6_group=info.get("v6_group"), future_ablation=intervention)
        return info

    if version in (5, 6):
        metadata = evaluate(f"v{version}", args.checkpoint)
        if args.future_ablations:
            for action in ("freeze", "shuffle"):
                evaluate("v6_" + action, args.checkpoint, action)
        if args.v5_checkpoint:
            evaluate("v5", args.v5_checkpoint)
        for path in args.v6_control:
            payload = torch.load(path, map_location="cpu", weights_only=False)
            group = payload.get("v6_group")
            if group not in ("A", "B", "C", "D") or group == metadata.get("v6_group") or "v6_" + group in predictions:
                parser.error("Expected distinct V6 groups in --v6-control")
            if payload.get("scorer_config") != config:
                parser.error("V6 controls must share the primary architecture")
            evaluate("v6_" + group, path)
    else:
        if args.v4_checkpoint:
            parser.error("--v4-checkpoint requires a V5/V6 primary checkpoint")
        v4_source = args.checkpoint
    if v4_source is not None:
        safety, predictions["three_only"], info = predict(
            args, rows, sample_idx, history, candidates, "independent_safety", v4_source)
        v4_logits, predictions["independent"], v4_info = predict(
            args, rows, sample_idx, history, candidates, "independent", v4_source)
        torch.testing.assert_close(v4_logits, safety, atol=0, rtol=0)
        assert (predictions["three_only"][..., 3:] == 1).all()
        rounding.update(independent=v4_info["rounding_changes"], three_only=info["rounding_changes"])
        if version == 4:
            metadata = v4_info
    report = compare(args, rows, sample_idx[rows], groups, candidates, predictions, v4_source, v4_logits, occupancy)
    if version in (5, 6) and v4_info is not None:
        report["v4_checkpoint_sha256"] = v4_info["source_sha256"]
    report.update(v6_group=metadata.get("v6_group"), checkpoints=checkpoints, epoch=metadata.get("epoch"),
                  checkpoint_sha256=metadata["source_sha256"],
                  scorer_config=config, distill_mode=metadata.get("distill_mode"),
                  ep_teacher_mix=metadata.get("ep_teacher_mix"),
                  stage1_sha256=cache["stage1_sha256"], routes=names.tolist(), frames=len(rows),
                  bootstrap=dict(seed=2027, draws=10000), batch_size=args.batch_size,
                  device=str(args.device), amp="float16" if args.device.type == "cuda" else "off",
                  rounding_changes=rounding)
    (args.out_dir / "paired_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
