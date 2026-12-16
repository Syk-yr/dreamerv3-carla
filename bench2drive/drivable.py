"""Drivable area assets shared by the training launchers and CARLA workers."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def route_towns(paths, subset=""):
    if subset and subset != "-":
        from leaderboard.leaderboard.utils.route_parser import RouteParser
        towns = {config.town for p in paths for config in RouteParser.parse_routes_file(str(p), subset)}
    else:
        towns = {r.attrib["town"] for path in paths for r in ET.parse(path).iterfind("route")}
    if not towns:
        raise ValueError(f"No towns in route files {paths}")
    return sorted(towns)


def load_raster(directory, town):
    path = Path(directory) / f"{town}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing drivable raster {path}. Run bench2drive/dump_drivable.py "
                                "--opendrive --routes <routes.xml> first.")
    with np.load(path, allow_pickle=False) as data:
        grid = data["grid"]
        x0, y0, res = (float(data[k].item()) for k in ("x0", "y0", "res"))
    if (grid.ndim != 2 or not grid.size or grid.dtype != np.uint8
            or grid.max() != 1 or grid.min() != 0
            or not np.isfinite([x0, y0, res]).all() or res <= 0):
        raise ValueError(f"Invalid drivable raster {path}")
    return grid, x0, y0, res


def validate_rasters(directory, paths, subset=""):
    towns = route_towns(paths, subset)
    errors = []
    for town in towns:
        try:
            load_raster(directory, town)
        except (OSError, KeyError, ValueError) as exc:
            errors.append(f"{town}: {exc}")
    if errors:
        raise RuntimeError("Drivable asset validation failed:\n" + "\n".join(errors))
    print(f"[drivable] validated {len(towns)} towns in {directory}")
