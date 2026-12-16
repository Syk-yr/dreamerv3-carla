#!/usr/bin/env python3
"""Build 0.5 m CARLA road rasters from installed OpenDRIVE maps or a running simulator.

Example: python bench2drive/dump_drivable.py --opendrive --routes leaderboard/data/bench2drive220.xml
The original positional PORT and OUT arguments for clip-based extraction still work.
"""
import argparse
import os
from pathlib import Path
import time

import carla
import numpy as np

from drivable import load_raster, route_towns

DATA = Path(os.environ.get("B2D_DATA", Path(__file__).resolve().parent / "data"))
RES = 0.5


def rasterize(cmap, dst):
    # Use CARLA world y (positive right). The online patch sampler performs the sign flip.
    wps = cmap.generate_waypoints(1.0)
    if not wps:
        raise ValueError(f"{cmap.name} has no driving waypoints")
    xyw = np.array([(w.transform.location.x, w.transform.location.y,
                     max(w.lane_width, 2.0)) for w in wps], dtype=np.float32)
    xs, ys, ws = xyw.T
    pad = max(7.0, float(ws.max() / 2) + RES)
    x0, y0 = xs.min() - pad, ys.min() - pad
    width = int((xs.max() + pad - x0) / RES) + 1
    height = int((ys.max() + pad - y0) / RES) + 1
    grid = np.zeros((height, width), np.uint8)
    ci = ((xs - x0) / RES).astype(np.int32)
    ri = ((ys - y0) / RES).astype(np.int32)
    # Paint discs of the lane's own half-width in bounded batches.
    radii = np.ceil(ws / (2 * RES)).astype(np.int32)
    for r in np.unique(radii):
        dy, dx = np.mgrid[-r:r+1, -r:r+1].reshape(2, -1)
        d2 = (dx * RES) ** 2 + (dy * RES) ** 2
        ids = np.flatnonzero(radii == r)
        batch = max(1, 1_000_000 // len(d2))
        for i in range(0, len(ids), batch):
            block = ids[i:i+batch]
            rows, offsets = np.nonzero(d2[None, :] <= (ws[block, None] / 2) ** 2)
            idx = block[rows]
            grid[ri[idx] + dy[offsets], ci[idx] + dx[offsets]] = 1
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, grid=grid, x0=np.float32(x0), y0=np.float32(y0), res=np.float32(RES))
    tmp.replace(dst)
    return len(wps), grid.shape


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("port", type=int, nargs="?", default=2900)
    ap.add_argument("out", type=Path, nargs="?", default=DATA / "drivable")
    ap.add_argument("--routes", nargs="+")
    ap.add_argument("--opendrive", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    towns = (route_towns(args.routes) if args.routes else
             sorted({p.name.split("_")[1] for p in DATA.glob("*_Town*")}))
    if not towns:
        ap.error("No clips found. Supply --routes <xml> ...")
    if args.opendrive:
        root = Path(os.environ.get("CARLA_ROOT", "/root/autodl-tmp/CARLA_0.9.15"))
        maps = {p.stem: p for p in (root / "CarlaUE4/Content/Carla/Maps").rglob("*.xodr")}
    else:
        client = carla.Client("127.0.0.1", args.port)
        client.set_timeout(600.0)
        maps = {Path(p).name: p for p in client.get_available_maps()}
    for town in towns:
        dst = args.out / f"{town}.npz"
        if dst.exists() and not args.force:
            load_raster(args.out, town)
            continue
        if town not in maps:
            raise FileNotFoundError(f"No CARLA map for {town}")
        t0 = time.monotonic()
        cmap = (carla.Map(town, maps[town].read_text()) if args.opendrive
                else client.load_world(maps[town]).get_map())
        count, shape = rasterize(cmap, dst)
        load_raster(args.out, town)
        print(f"[dump] {town}: {count} waypoints -> {shape} in {time.monotonic()-t0:.1f}s", flush=True)
        del cmap
    print("DUMP_DONE")


if __name__ == "__main__":
    main()
