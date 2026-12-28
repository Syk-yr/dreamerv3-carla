#!/usr/bin/env python3
"""Export per-town static assets (<Town>_static_assets.json) and manifest_maps_assets.json for all 12 B2D towns.

Uses exact HR-v2 TrafficLightHandler and obstacles.py filtering logic on local CARLA 0.9.15:
  * ``traffic_lights``: invariant 3D ``tv_loc`` + exact CARLA intersection stopline segments
  * ``env_statics``: baked CARLA level environment obstacle boxes (Car/Bus/Truck/TrafficSigns/Poles/GuardRail/Fences)
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import carla
import h5py
import numpy as np

REF_OVERLAY = Path("/home/syk/.config/orca/chat-scratch/ed814c11696f208ea3492fa192ca5c08/hr_v2_ref/overlay")
REF_MAPS = Path("/home/syk/.config/orca/chat-scratch/ed814c11696f208ea3492fa192ca5c08/hr_v2_ref/maps")
LOCAL_HR_MAPS = Path("/home/syk/workspace/HR/envs/carla_gym/core/obs_manager/birdview/maps")
PACK_ROOT = Path(__file__).resolve().parents[1]

for p in (str(PACK_ROOT), str(REF_OVERLAY)):
    if p not in sys.path:
        sys.path.insert(0, p)

from envs.carla_gym.utils.traffic_light import TrafficLightHandler  # noqa: E402

B2D_TOWNS = [
    "Town01", "Town02", "Town03", "Town04", "Town05", "Town06",
    "Town07", "Town10HD", "Town11", "Town12", "Town13", "Town15",
]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_h5(town: str, map_dirs: List[Path]) -> Path:
    for d in map_dirs:
        p = d / f"{town}.h5"
        if p.is_file():
            return p
    raise FileNotFoundError(f"{town}.h5 not found in {map_dirs}")


def _wait_carla(port: int, timeout: float = 120.0) -> carla.Client:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            c = carla.Client("localhost", port)
            c.set_timeout(15.0)
            c.get_server_version()
            c.set_timeout(300.0)
            return c
        except RuntimeError:
            time.sleep(2.0)
    raise RuntimeError(f"CARLA port {port} not ready after {timeout}s")


def _find_carla_map_name(avail: List[str], town: str) -> str:
    # Prefer exact non-_Opt match first, fallback to _Opt or suffix match.
    for m in avail:
        if m.split("/")[-1] == town:
            return m
    for m in avail:
        if m.split("/")[-1] == f"{town}_Opt":
            return m
    raise RuntimeError(f"Map {town} not in CARLA available maps: {avail}")


def extract_town(world: carla.World) -> Dict:
    TrafficLightHandler.reset(world)
    tl_entries = []
    total_stoplines = 0
    for i in range(TrafficLightHandler.num_tl):
        tv_loc = TrafficLightHandler.list_tv_loc[i]
        vtx = [
            [[round(float(p[0].x), 3), round(float(p[0].y), 3)], [round(float(p[1].x), 3), round(float(p[1].y), 3)]]
            for p in TrafficLightHandler.list_stopline_vtx[i]
        ]
        total_stoplines += len(vtx)
        tl_entries.append(
            {
                "tv_loc": [round(float(tv_loc.x), 3), round(float(tv_loc.y), 3), round(float(tv_loc.z), 3)],
                "stoplines": vtx,
            }
        )

    env_statics = []
    labels = carla.CityObjectLabel
    for label in (
        labels.Car,
        labels.Bus,
        labels.Truck,
        labels.TrafficSigns,
        labels.Poles,
        labels.GuardRail,
        labels.Fences,
    ):
        for obj in world.get_environment_objects(label):
            b = obj.bounding_box
            e, p = b.extent, b.location
            if 0 < min(e.x, e.y) and max(e.x, e.y) <= 12 and e.z > 0.1:
                env_statics.append(
                    [
                        round(float(p.x), 3),
                        round(float(p.y), 3),
                        round(float(p.z), 3),
                        round(float(b.rotation.yaw), 3),
                        round(float(e.x), 3),
                        round(float(e.y), 3),
                        round(float(e.z), 3),
                    ]
                )
    return {
        "traffic_lights": tl_entries,
        "env_statics": env_statics,
        "num_traffic_lights": len(tl_entries),
        "num_stopline_segments": total_stoplines,
        "num_env_statics": len(env_statics),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=35500)
    parser.add_argument("--towns", nargs="+", default=B2D_TOWNS)
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(PACK_ROOT / "dino_drift_hr/assets/town_static_assets"),
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    map_dirs = [REF_MAPS, LOCAL_HR_MAPS]

    client = _wait_carla(args.port)
    avail = sorted(client.get_available_maps())
    print(f"[export] CARLA available maps ({len(avail)}): {avail}", flush=True)

    manifest_path = out_dir / "manifest_maps_assets.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {"towns": {}}

    for town in args.towns:
        t0 = time.time()
        h5_path = _resolve_h5(town, map_dirs)
        with h5py.File(h5_path, "r") as hf:
            h5_shape = list(hf["road"].shape)
            h5_ppm = float(hf.attrs["pixels_per_meter"])
            h5_offset = [round(float(x), 5) for x in hf.attrs["world_offset_in_meters"]]
        h5_sha = _sha256(h5_path)

        carla_map = _find_carla_map_name(avail, town)
        print(f"[export] Loading {town} ({carla_map}) ...", flush=True)
        world = client.load_world(carla_map)
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 0.1
        settings.no_rendering_mode = False
        world.apply_settings(settings)
        world.tick()

        payload = extract_town(world)
        payload["town"] = town
        payload["carla_map"] = carla_map
        out_file = out_dir / f"{town}_static_assets.json"
        out_file.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        asset_sha = _sha256(out_file)
        dt = time.time() - t0

        manifest["towns"][town] = {
            "h5_path": str(h5_path),
            "h5_shape": h5_shape,
            "h5_ppm": h5_ppm,
            "h5_world_offset": h5_offset,
            "h5_sha256": h5_sha,
            "static_assets_file": out_file.name,
            "static_assets_bytes": out_file.stat().st_size,
            "static_assets_sha256": asset_sha,
            "num_traffic_lights": payload["num_traffic_lights"],
            "num_stopline_segments": payload["num_stopline_segments"],
            "num_env_statics": payload["num_env_statics"],
            "export_sec": round(dt, 2),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(
            f"[export] {town}: TLs={payload['num_traffic_lights']} (segs={payload['num_stopline_segments']}), "
            f"env_statics={payload['num_env_statics']}, size={out_file.stat().st_size/1024:.1f}KB, {dt:.1f}s",
            flush=True,
        )

    print(f"[export] Done! Manifest written to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
