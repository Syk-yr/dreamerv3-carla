#!/usr/bin/env python3
"""Re-render a birdview h5 at another pixels-per-meter without touching CARLA.

The repo only has `MapImage.draw_map_image()`; the h5 writer is missing, so the
existing `Town15.h5` is 8 ppm while Town03 (and the dreamer `birdview` obs) is
5 ppm / 128 px.  A 5 ppm map can be derived from the 8 ppm one because both
cover exactly the same world rectangle (`width_in_meters` and
`world_offset_in_meters` are identical); only the pixel grid differs.

Masks are averaged (INTER_AREA) and re-binarised, which keeps the 1-2 px lane
markings that a plain nearest-neighbour downscale would drop.

Usage
    python tools/h5_resample.py --src .../Town15_8.h5 --dst .../Town15.h5 --ppm 5
"""

import argparse
import shutil

import cv2
import h5py
import numpy as np

MASK_KEYS = [
    "road", "shoulder", "parking", "sidewalk",
    "lane_marking_yellow_broken", "lane_marking_yellow_solid",
    "lane_marking_white_broken", "lane_marking_white_solid",
    "lane_marking_all", "stopline",
]
THRESHOLD = {"road": 64, "shoulder": 64, "parking": 64, "sidewalk": 64, "stopline": 24}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--ppm", type=float, required=True)
    ap.add_argument("--backup", default="")
    args = ap.parse_args()

    with h5py.File(args.src, "r") as h:
        src_ppm = float(h.attrs["pixels_per_meter"])
        width_m = float(h.attrs["width_in_meters"])
        offset = np.array(h.attrs["world_offset_in_meters"], dtype=np.float32)
        src_px = int(h.attrs["width_in_pixels"])
        masks = {k: np.array(h[k]) for k in MASK_KEYS if k in h}

    scale = src_ppm / args.ppm
    dst_px = int(round(width_m * args.ppm))
    print(f"src {args.src}: {src_px}px @ {src_ppm} ppm  ->  {dst_px}px @ {args.ppm} ppm (scale {scale:.3f})")
    if abs(masks["road"].shape[0] - src_px) > 1:
        raise SystemExit(f"src mask size {masks['road'].shape} != width_in_pixels {src_px}")

    out = {}
    for key, mask in masks.items():
        resized = cv2.resize(mask, (dst_px, dst_px), interpolation=cv2.INTER_AREA)
        thr = THRESHOLD.get(key, 8)
        out[key] = np.where(resized > thr, 255, 0).astype(np.uint8)
        print(f"  {key:<26} {mask.shape} -> {out[key].shape}  on={out[key].mean()/255*100:5.2f}%")

    if args.backup:
        shutil.copy2(args.dst, args.backup)
        print("backup ->", args.backup)

    with h5py.File(args.dst, "w") as h:
        for key, arr in out.items():
            h.create_dataset(key, data=arr, compression="gzip", compression_opts=4)
        h.attrs["pixels_per_meter"] = float(args.ppm)
        h.attrs["width_in_meters"] = width_m
        h.attrs["width_in_pixels"] = dst_px
        h.attrs["world_offset_in_meters"] = offset
    print("written", args.dst)


if __name__ == "__main__":
    main()
