"""Build a per-view NAVSIM FDA reference or target-domain image BN statistics."""
import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from .camera_alignment import (CAMERAS, VIEW_WIDTHS, aligned_camera, camera_panorama,
                               camera_tensor, checkpoint_digest, image_bn, load_profile, low_band)


def reference_views(blobs, logs, count, seed):
    """One sample per view per log. Spectra are averaged independently by camera."""
    rng = random.Random(seed)
    logs = sorted(set(logs))
    rng.shuffle(logs)
    accepted = 0
    for log in logs:
        views = [sorted((blobs / log / cam.upper()).glob("*.jpg")) for cam in CAMERAS]
        if not all(views):
            continue
        paths = [rng.choice(files) for files in views]
        rgb = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in paths]
        yield camera_tensor(camera_panorama(rgb)), [str(p.relative_to(blobs)) for p in paths]
        accepted += 1
        if accepted == count:
            return
    raise ValueError(f"Requested {count} logs, only {accepted} had all three views")


def fit_reference(args):
    if args.logs < 1 or not 1 <= args.radius < 128 or not 0 < args.strength <= 1:
        raise ValueError("Expected positive log count, radius in [1,127] and strength in (0,1]")
    logs = yaml.safe_load(args.split.read_text())["log_names"]
    amplitudes, sources = [], []
    for camera, paths in reference_views(args.blobs, logs, args.logs, args.seed):
        bands = []
        for view in camera.split(VIEW_WIDTHS, dim=-1):
            spectrum = torch.fft.fftshift(torch.fft.fft2(view), dim=(-2, -1))
            bands.append(low_band(spectrum, args.radius).abs())
        amplitudes.append(torch.stack(bands))
        sources.append(paths)
    style = dict(radius=args.radius, strength=args.strength, amplitudes=torch.stack(amplitudes).mean(0))
    return dict(version=1, style=style, reference_files=sources)


def make_planner(name, device):
    from hydra import compose, initialize_config_dir
    if name == "diffusion":
        from .diffusiondrive.adapter import DiffusionDrivePlanner as Planner
    else:
        from .drift_planner.adapter import DriftPlanner as Planner
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[2] / "configs"), version_base="1.1"):
        cfg = compose(config_name=name)
    run = cfg.navsim_run
    return Planner(run.checkpoint, run.anchor, device=device,
                   lidar_rotation=cfg.agent.navsim.obs_configs.lidar_pc.rotation), run.checkpoint


@torch.inference_mode()
def fit_bn(args):
    files = sorted(args.samples.rglob("*.npz"))
    if not files or args.batch_size < 1:
        raise ValueError("Supply calibration frames and a positive batch size")
    random.Random(args.seed).shuffle(files)
    planner, checkpoint = make_planner(args.planner, args.device)
    profile = {"version": 1, "style": None}
    if args.reference:
        profile = torch.load(args.reference, map_location="cpu", weights_only=True)
        if "bn" in profile:
            raise ValueError("Use an FDA-only reference to fit new BN statistics")
        load_profile(planner, args.reference, checkpoint)
    backbone = planner.model._backbone
    layers = image_bn(backbone)
    if not layers:
        raise ValueError("Camera encoder has no tracked BatchNorm layers")

    # Collect pooled per-channel moments of pre-BN activations. Only camera BN
    # uses batch statistics during this offline pass; fusion uses real paired LiDAR.
    moments = {}
    def measure(layer, inputs):
        x = inputs[0]
        count = x.numel() // x.shape[1]
        var, mean = torch.var_mean(x, dim=(0, 2, 3), unbiased=False)
        mean = mean.double()
        total, sums, squares = moments.get(layer, (0, 0, 0))
        moments[layer] = (total + count, sums + count * mean,
                          squares + count * (var.double() + mean.square()))

    hooks = []
    try:
        for layer in layers.values():
            hooks.append(layer.register_forward_pre_hook(measure))
            layer.train()
            layer.track_running_stats = False
        for offset in range(0, len(files), args.batch_size):
            cameras, lidars = [], []
            for path in files[offset:offset + args.batch_size]:
                with np.load(path, allow_pickle=False) as frame:
                    cameras.append(camera_tensor(frame["camera"]))
                    lidars.append(torch.from_numpy(frame["lidar"]))
            camera = torch.stack(cameras).to(planner.device)
            if planner.camera_style is not None:
                camera = aligned_camera(camera, planner.camera_style)
            backbone(camera, torch.stack(lidars).to(planner.device))
    finally:
        for hook in hooks:
            hook.remove()
        for layer in layers.values():
            layer.track_running_stats = True
            layer.eval()
    bn = {}
    for name, layer in layers.items():
        count, sums, squares = moments[layer]
        mean = sums / count
        var = ((squares - sums * mean) / (count - 1)).clamp_min(0)
        if not (torch.isfinite(mean).all() and torch.isfinite(var).all()):
            raise ValueError(f"Non-finite statistics for {name}")
        bn[name] = (mean.float().cpu(), var.float().cpu())
    return dict(profile, bn=bn, checkpoint_sha256=checkpoint_digest(checkpoint),
                calibration_frames=[str(p.relative_to(args.samples)) for p in files])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ref = commands.add_parser("reference")
    ref.add_argument("--blobs", required=True, type=Path)
    ref.add_argument("--split", required=True, type=Path, help="NAVSIM YAML with training log_names")
    ref.add_argument("--logs", type=int, default=48)
    ref.add_argument("--radius", type=int, default=3)
    ref.add_argument("--strength", type=float, default=0.35)
    bn = commands.add_parser("adabn")
    bn.add_argument("--planner", choices=("diffusion", "drift"), required=True)
    bn.add_argument("--samples", type=Path, required=True, help="CARLA calibration directory only")
    bn.add_argument("--reference", type=Path, help="FDA profile, omit for AdaBN only")
    bn.add_argument("--device", default="cuda")
    bn.add_argument("--batch-size", type=int, default=4)
    for command in (ref, bn):
        command.add_argument("--seed", type=int, default=42)
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    result = fit_reference(args) if args.command == "reference" else fit_bn(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(result, args.output)
    print(f"Saved {args.output} ({len(result.get('reference_files', []))} NAVSIM logs, "
          f"{len(result.get('calibration_frames', []))} CARLA frames, {len(result.get('bn', {}))} BN layers)")


if __name__ == "__main__":
    main()
