"""Optional camera-only domain adaptation shared by the two NAVSIM planners."""
import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

CAMERAS = ("cam_l0", "cam_f0", "cam_r0")
VIEW_WIDTHS = (272, 480, 272)  # boundaries after the NAVSIM crop and quarter resize


def camera_panorama(cameras):
    cameras = [np.asarray(view) for view in cameras]
    left, front, right = cameras
    if any(cam.shape != (1080, 1920, 3) or cam.dtype != np.uint8 for cam in cameras):
        raise ValueError("Expected three 1080x1920 RGB uint8 NAVSIM camera views")
    stitched = np.concatenate([left[28:-28, 416:-416], front[28:-28], right[28:-28, 416:-416]], axis=1)
    return cv2.resize(stitched, (1024, 256))


def camera_tensor(panorama):
    return torch.from_numpy(np.ascontiguousarray(panorama.transpose(2, 0, 1))).float().div_(255)


def low_band(spectrum, radius):
    h, w = spectrum.shape[-2:]
    cy, cx = h // 2, w // 2
    return spectrum[..., cy-radius:cy+radius+1, cx-radius:cx+radius+1]


def aligned_camera(batch, style):
    """Blend low-frequency amplitudes per view, retaining each CARLA frame's phase."""
    aligned = []
    for view, reference in zip(batch.split(VIEW_WIDTHS, dim=-1), style["amplitudes"]):
        spectrum = torch.fft.fftshift(torch.fft.fft2(view), dim=(-2, -1))
        band = low_band(spectrum, style["radius"])
        amplitude = torch.lerp(band.abs(), reference, style["strength"])
        band.copy_(torch.polar(amplitude, band.angle()))
        spatial = torch.fft.ifft2(torch.fft.ifftshift(spectrum, dim=(-2, -1))).real
        aligned.append(spatial.clamp_(0, 1))
    return torch.cat(aligned, dim=-1)


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_bn(backbone):
    return {k: m for k, m in backbone.image_encoder.named_modules()
            if isinstance(m, nn.BatchNorm2d) and m.track_running_stats}


def load_profile(planner, path, checkpoint):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["version"] != 1:
        raise ValueError("Unsupported camera alignment profile")
    style = data.get("style")
    if style is not None:
        radius = style["radius"]
        size = 2 * radius + 1
        expected = (len(CAMERAS), 3, size, size)
        amplitude = style["amplitudes"]
        if not (isinstance(radius, int) and 1 <= radius < 128 and 0 < style["strength"] <= 1
                and amplitude.dtype == torch.float32 and amplitude.shape == expected
                and torch.isfinite(amplitude).all() and (amplitude >= 0).all()):
            raise ValueError("Invalid FDA reference")
        style = dict(style, amplitudes=amplitude.to(planner.device))
    if "bn" in data:
        if data["checkpoint_sha256"] != checkpoint_digest(checkpoint):
            raise ValueError("Camera BN statistics belong to a different checkpoint")
        layers = image_bn(planner.model._backbone)
        if layers.keys() != data["bn"].keys():
            raise ValueError("Camera BN layer names differ from this model")
        for name, layer in layers.items():
            mean, var = data["bn"][name]
            if (mean.shape != layer.running_mean.shape or var.shape != mean.shape or
                    not torch.isfinite(mean).all() or not torch.isfinite(var).all() or (var < 0).any()):
                raise ValueError(f"Invalid AdaBN statistics for {name}")
        for name, layer in layers.items():
            mean, var = data["bn"][name]
            layer.running_mean.copy_(mean)
            layer.running_var.copy_(var)
    elif style is None:
        raise ValueError("Empty camera alignment profile")
    planner.camera_style = style
