"""Measure real BEV H5 reads along route waypoints without CARLA or training.

python tools/benchmark_bev_map_io.py --map-dir /path/to/birdview/maps
Optional psutil reports process RSS; timings include three layer warps per frame.
"""
import argparse
import importlib.util
import json
from pathlib import Path
from time import perf_counter
import xml.etree.ElementTree as ET

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def load(name):
    path = ROOT / 'envs/carla_gym/core/obs_manager/birdview' / (name + '.py')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--map-dir', type=Path, default=ROOT / 'envs/carla_gym/core/obs_manager/birdview/maps')
    parser.add_argument('--routes', type=Path, default=ROOT / 'envs/carla_gym/envs/bench2drive/data/bench2drive_0.0.4_val.xml')
    parser.add_argument('--frames', type=int, default=100)
    args = parser.parse_args()
    if args.frames < 1:
        parser.error('--frames must be positive')
    cache, warp = load('map_cache'), load('warp_utils')
    try:
        import psutil
        rss = lambda: psutil.Process().memory_info().rss / 1024**2
    except ImportError:
        rss = lambda: None
    routes = ET.parse(args.routes).getroot()
    for town in ('Town12', 'Town13', 'Town15'):
        before = rss()
        start = perf_counter()
        data = cache.load_map_data(args.map_dir / (town + '.h5'), 5.0)
        opened_ms = 1000 * (perf_counter() - start)
        points = next(r for r in routes.findall('route') if r.get('town') == town).findall('waypoints/position')
        times = []
        road_pixels = 0
        for index in range(args.frames):
            point = points[index % len(points)]
            center = (np.array([float(point.get('x')), float(point.get('y'))]) - data['world_offset']) * data['pixels_per_meter']
            angle = np.deg2rad(index % 360)
            rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
            matrix = np.column_stack((rotation, [64, 64] - rotation @ center))
            start = perf_counter()
            masks = [warp.warp_map_mask(data[name], matrix, 128) for name in cache.LAYERS]
            times.append(1000 * (perf_counter() - start))
            road_pixels += int(masks[0].sum())
        after = rss()
        print(json.dumps(dict(town=town, frames=args.frames, open_ms=round(opened_ms, 3),
                              first_frame_ms=round(times[0], 3),
                              mean_ms=round(float(np.mean(times)), 3),
                              p95_ms=round(float(np.percentile(times, 95)), 3),
                              rss_delta_MiB=round(after-before, 3) if before is not None else None,
                              full_uint8_layers_GiB=round(sum(data[n].size for n in cache.LAYERS)/1024**3, 3),
                              nonempty_road_pixels=road_pixels)), flush=True)


if __name__ == '__main__':
    main()
