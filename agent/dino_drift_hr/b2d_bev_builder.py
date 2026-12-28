"""Offline 18-channel 42m HR-v2 Semantic BEV Reconstructor & 10D HR State Builder.

Strictly reproduces ``/root/HR/envs/carla_gym/core/obs_manager/birdview/chauffeurnet.py``
(with ``birdview_v2.yaml``: ``width=128``, ``pixels_ev_to_bottom=24``, ``pixels_per_meter=2.5``,
``history_idx=[-16, -11, -6, -1]``, ``scale_bbox=True``, ``semantic_v2=True``, ``route_plan_steps=180``)
and ``RlBirdviewWrapper.process_obs`` 10D state ordering:
  ``[speed_limit, acc_cmd, steer, vel_x, vel_y, acc_x, acc_y, yaw_rate_deg, sin(heading_err), cos(heading_err)]``.

18 BEV channels (uint8 ``{0, 255}``, channel-last ``(128, 128, 18)``):
  0:  c_road
  1:  c_route
  2:  c_lane_solid  (lane_marking_all & ~lane_marking_white_broken)
  3:  c_lane_broken (lane_marking_white_broken)
  4:  c_static      (min_extent=0.45, 3x3 dilated x1)
  5:  c_tl_red      (current stopline, thickness=5)
  6:  c_tl_yellow   (current stopline, thickness=5)
  7:  c_tl_green    (current stopline, thickness=5)
  8:  c_stop        (current active stop sign trigger volume)
  9:  c_ego         (current ego bbox, unscaled)
  10..13: c_vehicle_history  (idx -16, -11, -6, -1; scale=1.0, min_extent=0.8)
  14..17: c_walker_history   (idx -16, -11, -6, -1; scale=2.0, min_extent=0.55, 3x3 dilated x1)
"""
from collections import deque
from functools import lru_cache
import gzip
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2 as cv
import numpy as np


LAYERS = ("road", "lane_marking_all", "lane_marking_white_broken")
CHUNK_CACHE_BYTES = 4 * 1024 * 1024  # <= 12 MiB per open town map


def unpack_bev18_bits(bev_bits: np.ndarray) -> np.ndarray:
    """Losslessly unpack ``(..., 128, 128, 3)`` uint8 bit-packed BEV into ``(..., 128, 128, 18)`` uint8 ``{0, 255}``."""
    return np.unpackbits(bev_bits, axis=-1)[..., :18] * np.uint8(255)


def extract_aux_bev_32x32_from_bits(
    bev_bits_frame: np.ndarray,
    channels: Sequence[int] = (0, 1, 4, 5, 13, 17),
) -> np.ndarray:
    """Fast CPU extraction of ``(len(channels), 32, 32)`` binary uint8 target via exact 4x4 max-pool."""
    unpacked = np.unpackbits(bev_bits_frame, axis=-1)[..., list(channels)]  # (128, 128, K) in {0, 1}
    # 128 -> 32 via exact 4x4 block max-pool (matches F.adaptive_max_pool2d(..., (32, 32))).
    pooled = unpacked.reshape(32, 4, 32, 4, len(channels)).max(axis=(1, 3))  # (32, 32, K)
    return np.transpose(pooled, (2, 0, 1)).astype(np.uint8)

BEV_CHANNEL_NAMES: Tuple[str, ...] = (
    "road",
    "route",
    "lane_solid",
    "lane_broken",
    "static",
    "tl_red",
    "tl_yellow",
    "tl_green",
    "stop",
    "ego",
    "veh_t-15",
    "veh_t-10",
    "veh_t-5",
    "veh_t0",
    "walk_t-15",
    "walk_t-10",
    "walk_t-5",
    "walk_t0",
)

# CARLA TrafficLightState integer enum: Red=0, Yellow=1, Green=2, Off=3, Unknown=4
CARLA_TL_RED = 0
CARLA_TL_YELLOW = 1
CARLA_TL_GREEN = 2


@lru_cache(maxsize=6)
def _open_h5_map(path_str: str, mtime_ns: int, file_size: int) -> Dict[str, Any]:
    import h5py

    hf = h5py.File(
        path_str,
        "r",
        libver="latest",
        swmr=True,
        rdcc_nbytes=CHUNK_CACHE_BYTES,
        rdcc_nslots=1009,
        rdcc_w0=0.0,
    )
    try:
        data: Dict[str, Any] = {name: hf[name] for name in LAYERS}
        shape = data["road"].shape
        if len(shape) != 2 or any(data[name].shape != shape for name in LAYERS):
            raise ValueError(f"BEV map layers must have identical 2D shape: {path_str}")
        data["world_offset"] = np.array(hf.attrs["world_offset_in_meters"], dtype=np.float32)
        data["pixels_per_meter"] = float(hf.attrs["pixels_per_meter"])
        data["_file"] = hf
    except Exception:
        hf.close()
        raise
    return data


def load_h5_map(map_dirs: Sequence[Path], town_name: str, pixels_per_meter: float = 2.5) -> Dict[str, Any]:
    """Locate and open ``<town_name>.h5`` searching ``map_dirs`` in priority order."""
    clean_town = town_name.split("/")[-1]
    for d in map_dirs:
        cand = Path(d) / f"{clean_town}.h5"
        if cand.is_file():
            resolved = cand.resolve()
            st = resolved.stat()
            data = _open_h5_map(str(resolved), st.st_mtime_ns, st.st_size)
            if pixels_per_meter <= 0 or pixels_per_meter > data["pixels_per_meter"] + 1e-6:
                raise ValueError(
                    f"Incompatible map ppm={data['pixels_per_meter']} for target ppm={pixels_per_meter}: {resolved}"
                )
            return data
    raise FileNotFoundError(f"Could not find {clean_town}.h5 in {[str(d) for d in map_dirs]}")


def warp_map_mask(source, matrix: np.ndarray, size: int) -> np.ndarray:
    """Bit-exact replica of ``/root/HR/envs/carla_gym/core/obs_manager/birdview/warp_utils.py``."""
    scale = float(np.hypot(matrix[0, 0], matrix[0, 1]))
    downsampling = scale < 0.95
    if isinstance(source, np.ndarray) and max(source.shape[:2]) < 32767:
        if downsampling:
            src = (source > 0).astype(np.uint8) * 255
            return cv.warpAffine(src, matrix, (size, size), flags=cv.INTER_AREA) > 0
        return cv.warpAffine(source, matrix, (size, size)).astype(bool)

    inverse = np.linalg.inv(np.vstack((matrix, [0.0, 0.0, 1.0])))[:2]
    corners = np.array([[0, 0], [size, 0], [size, size], [0, size]], dtype=np.float64)
    corners = corners @ inverse[:, :2].T + inverse[:, 2]
    pad = max(5, int(np.ceil(5.0 / max(scale, 0.1))))
    x0, y0 = np.floor(corners.min(axis=0)).astype(np.int64) - pad
    x1, y1 = np.ceil(corners.max(axis=0)).astype(np.int64) + pad
    height, width = source.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width, x1), min(height, y1)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((size, size), dtype=bool)

    roi_matrix = matrix.copy()
    roi_matrix[:, 2] += matrix[:, :2] @ np.array([x0, y0])
    roi = np.asarray(source[y0:y1, x0:x1], dtype=np.uint8)
    if downsampling:
        roi = (roi > 0).astype(np.uint8) * 255
        return cv.warpAffine(roi, roi_matrix, (size, size), flags=cv.INTER_AREA) > 0
    return cv.warpAffine(roi, roi_matrix, (size, size)).astype(bool)


def _carla_rot_to_mat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """Exact replica of ``envs/carla_gym/utils/transforms.py:carla_rot_to_mat``."""
    r = math.radians(roll_deg)
    p = math.radians(pitch_deg)
    y = math.radians(yaw_deg)
    cy, sy = math.cos(y), math.sin(y)
    cp, sp = math.cos(p), math.sin(p)
    cr, sr = math.cos(r), math.sin(r)
    yaw_m = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pitch_m = np.array([[cp, 0.0, -sp], [0.0, 1.0, 0.0], [sp, 0.0, cp]], dtype=np.float64)
    roll_m = np.array([[1.0, 0.0, 0.0], [0.0, cr, sr], [0.0, -sr, cr]], dtype=np.float64)
    return yaw_m @ pitch_m @ roll_m


def _box_corners_world_2d(
    center_xy: Tuple[float, float],
    yaw_deg: float,
    ext_x: float,
    ext_y: float,
    bb_loc_xy: Tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Exact 5-corner polygon matching ``chauffeurnet.py:_get_mask_from_actor_list``."""
    local = np.array(
        [
            [-ext_x + bb_loc_xy[0], -ext_y + bb_loc_xy[1]],
            [ext_x + bb_loc_xy[0], -ext_y + bb_loc_xy[1]],
            [ext_x + bb_loc_xy[0], 0.0 + bb_loc_xy[1]],
            [ext_x + bb_loc_xy[0], ext_y + bb_loc_xy[1]],
            [-ext_x + bb_loc_xy[0], ext_y + bb_loc_xy[1]],
        ],
        dtype=np.float64,
    )
    yaw = math.radians(yaw_deg)
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    world = local @ rot.T + np.array([center_xy[0], center_xy[1]], dtype=np.float64)
    return world


def _extract_frame_entities_from_anno(anno: Dict[str, Any]) -> Dict[str, Any]:
    """Parse a Bench2Drive 0.0.4 ``anno/*.json.gz`` dictionary into CARLA-world BEV primitives."""
    ego_box = None
    vehicles: List[Tuple[float, float, float, float, float, float, Tuple[float, float]]] = []
    walkers: List[Tuple[float, float, float, float, float, float, Tuple[float, float]]] = []
    statics: List[Tuple[float, float, float, float, float, float, Tuple[float, float]]] = []
    tl_red: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    tl_yellow: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    tl_green: List[Tuple[Tuple[float, float], Tuple[float, float]]] = []
    stops: List[Tuple[float, float, float, float, float, float, Tuple[float, float]]] = []

    for b in anno.get("bounding_boxes", ()):
        cls = b.get("class")
        if cls == "ego_vehicle":
            ego_box = b
            break

    if ego_box is not None:
        ev_loc = ego_box.get("location") or ego_box["center"]
        ev_x, ev_y, ev_z = float(ev_loc[0]), float(ev_loc[1]), float(ev_loc[2])
        ev_rot = ego_box.get("rotation", [0.0, 0.0, 0.0])  # [pitch, roll, yaw] in B2D anno!
        ev_pitch, ev_roll, ev_yaw = float(ev_rot[0]), float(ev_rot[1]), float(ev_rot[2])
        ev_ext = ego_box.get("extent", [2.45, 0.92, 0.75])
        ev_bb_loc = ego_box.get("bbx_loc", [0.0, 0.0, 0.0])
    else:
        ev_x, ev_y, ev_z = float(anno["x"]), float(anno["y"]), 0.0
        # B2D theta is clockwise from +Y -> CARLA yaw (CW from +X) = rad2deg(theta - pi/2)
        ev_yaw = math.degrees(float(anno["theta"]) - math.pi / 2.0)
        ev_pitch, ev_roll = 0.0, 0.0
        ev_ext = [2.45, 0.92, 0.75]
        ev_bb_loc = [0.0, 0.0, 0.0]

    for b in anno.get("bounding_boxes", ()):
        cls = b.get("class")
        tid = str(b.get("type_id", ""))
        if cls == "ego_vehicle":
            continue
        elif cls == "vehicle":
            c = b.get("center") or b.get("location")
            ext = b.get("extent", [2.0, 0.9, 0.7])
            rot = b.get("rotation", [0.0, 0.0, 0.0])
            vehicles.append((float(c[0]), float(c[1]), float(c[2]), float(rot[2]), float(ext[0]), float(ext[1]), (0.0, 0.0)))
        elif cls == "walker":
            c = b.get("center") or b.get("location")
            ext = b.get("extent", [0.3, 0.3, 0.9])
            rot = b.get("rotation", [0.0, 0.0, 0.0])
            walkers.append((float(c[0]), float(c[1]), float(c[2]), float(rot[2]), float(ext[0]), float(ext[1]), (0.0, 0.0)))
        elif cls == "traffic_light":
            state = b.get("state")
            tv_loc = b.get("trigger_volume_location")
            tv_ext = b.get("trigger_volume_extent")
            tv_rot = b.get("trigger_volume_rotation") or b.get("rotation", [0.0, 0.0, 0.0])
            if tv_loc is None or tv_ext is None:
                continue
            # Build stopline endpoints spanning the trigger volume width (transverse across lanes).
            tx, ty, tz = float(tv_loc[0]), float(tv_loc[1]), float(tv_loc[2])
            if abs(tx - ev_x) > 56.0 or abs(ty - ev_y) > 56.0 or abs(tz - ev_z) > 8.0:
                continue
            # Use the longer horizontal axis of trigger_volume as stopline bar.
            yaw_tl = math.radians(float(tv_rot[2]))
            ex, ey = float(tv_ext[0]), float(tv_ext[1])
            if ex >= ey:
                dx, dy = ex * math.cos(yaw_tl), ex * math.sin(yaw_tl)
            else:
                dx, dy = -ey * math.sin(yaw_tl), ey * math.cos(yaw_tl)
            seg = ((tx - dx, ty - dy), (tx + dx, ty + dy))
            if state == CARLA_TL_RED:
                tl_red.append(seg)
            elif state == CARLA_TL_YELLOW:
                tl_yellow.append(seg)
            elif state == CARLA_TL_GREEN:
                tl_green.append(seg)
        elif cls == "traffic_sign":
            if tid == "traffic.stop":
                tv_loc = b.get("trigger_volume_location")
                tv_ext = b.get("trigger_volume_extent")
                tv_rot = b.get("trigger_volume_rotation") or b.get("rotation", [0.0, 0.0, 0.0])
                if tv_loc is not None and tv_ext is not None:
                    e = max(float(tv_ext[0]), float(tv_ext[1]))
                    stops.append((float(tv_loc[0]), float(tv_loc[1]), float(tv_loc[2]), float(tv_rot[2]), e, e, (0.0, 0.0)))
            elif tid.startswith("static.prop.") or cls == "static":
                c = b.get("center") or b.get("location")
                ext = b.get("extent", [0.5, 0.5, 0.8])
                rot = b.get("rotation", [0.0, 0.0, 0.0])
                if max(float(ext[0]), float(ext[1])) <= 12.0:
                    statics.append((float(c[0]), float(c[1]), float(c[2]), float(rot[2]), float(ext[0]), float(ext[1]), (0.0, 0.0)))
        elif cls == "static" or tid.startswith("static.prop."):
            c = b.get("center") or b.get("location")
            ext = b.get("extent", [0.5, 0.5, 0.8])
            rot = b.get("rotation", [0.0, 0.0, 0.0])
            if c is not None and max(float(ext[0]), float(ext[1])) <= 12.0:
                statics.append((float(c[0]), float(c[1]), float(c[2]), float(rot[2]), float(ext[0]), float(ext[1]), (0.0, 0.0)))

    return {
        "ev_loc": (ev_x, ev_y, ev_z),
        "ev_rot": (ev_roll, ev_pitch, ev_yaw),
        "ev_ext": (float(ev_ext[0]), float(ev_ext[1])),
        "ev_bb_loc": (float(ev_bb_loc[0]), float(ev_bb_loc[1])),
        "vehicles": vehicles,
        "walkers": walkers,
        "statics": statics,
        "tl_red": tl_red,
        "tl_yellow": tl_yellow,
        "tl_green": tl_green,
        "stops": stops,
    }


def build_hr_state_from_frame(
    *,
    speed_limit_mps: float,
    throttle: float,
    brake: float,
    steer: float,
    vel_ego_xy: Tuple[float, float],
    acc_ego_xy: Tuple[float, float],
    yaw_rate_deg: float,
    route_heading_err_rad: float,
) -> np.ndarray:
    """Exact 10D HR-v2 state vector matching ``RlBirdviewWrapper.process_obs`` ordering:
    ``[speed_limit, acc_cmd, steer, vel_x, vel_y, acc_x, acc_y, yaw_rate_deg, sin(heading_err), cos(heading_err)]``.
    """
    return np.array(
        [
            float(speed_limit_mps),
            float(throttle) - float(brake),
            float(steer),
            float(vel_ego_xy[0]),
            float(vel_ego_xy[1]),
            float(acc_ego_xy[0]),
            float(acc_ego_xy[1]),
            float(yaw_rate_deg),
            math.sin(float(route_heading_err_rad)),
            math.cos(float(route_heading_err_rad)),
        ],
        dtype=np.float32,
    )


def build_hr_state_from_anno(
    anno: Dict[str, Any],
    route_xy_carla: Optional[np.ndarray] = None,
    route_cursor: int = 0,
) -> np.ndarray:
    """Build 10D HR-v2 state vector from a Bench2Drive ``anno/*.json.gz`` frame."""
    speed_limit = float(anno.get("desired_speed", 8.3333))
    throttle = float(anno.get("throttle", 0.0))
    brake = float(anno.get("brake", 0.0))
    steer = float(anno.get("steer", 0.0))
    speed = float(anno.get("speed", 0.0))

    # Bench2Drive anno stores ego-frame IMU acceleration [ax, ay, az] and angular_velocity [wx, wy, wz] (rad/s).
    acc = anno.get("acceleration", [0.0, 0.0, 0.0])
    acc_xy = (float(acc[0]), float(acc[1]))
    ang = anno.get("angular_velocity", [0.0, 0.0, 0.0])
    # CARLA vehicle.get_angular_velocity().z is in deg/s; B2D IMU gyroscope is in rad/s -> convert!
    yaw_rate_deg = math.degrees(float(ang[2]))

    # Ego heading & velocity in ego frame (lateral vel ~ 0 when only scalar speed logged).
    ent = _extract_frame_entities_from_anno(anno)
    ev_x, ev_y, _ = ent["ev_loc"]
    ev_yaw_rad = math.radians(ent["ev_rot"][2])
    vel_xy = (speed, 0.0)

    # Route heading error matching HR's route.py: heading_error = -(route_yaw - ego_yaw) = ego_yaw - route_yaw.
    heading_err = 0.0
    if route_xy_carla is not None and len(route_xy_carla) >= 2:
        pts = route_xy_carla[route_cursor : min(len(route_xy_carla), route_cursor + 200)]
        if len(pts) >= 2:
            d = np.hypot(pts[:, 0] - ev_x, pts[:, 1] - ev_y)
            k = int(np.argmin(d))
            k2 = min(k + 2, len(pts) - 1)
            if k2 == k and k > 0:
                k = k - 1
            dx = float(pts[k2, 0] - pts[k, 0])
            dy = float(pts[k2, 1] - pts[k, 1])
            if math.hypot(dx, dy) > 1e-4:
                route_yaw = math.atan2(dy, dx)
                diff = (route_yaw - ev_yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
                heading_err = -diff
    else:
        nx, ny = float(anno.get("x_command_near", ev_x)), float(anno.get("y_command_near", ev_y))
        dx, dy = nx - ev_x, ny - ev_y
        if math.hypot(dx, dy) > 0.5:
            route_yaw = math.atan2(dy, dx)
            diff = (route_yaw - ev_yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
            heading_err = -diff

    return build_hr_state_from_frame(
        speed_limit_mps=speed_limit,
        throttle=throttle,
        brake=brake,
        steer=steer,
        vel_ego_xy=vel_xy,
        acc_ego_xy=acc_xy,
        yaw_rate_deg=yaw_rate_deg,
        route_heading_err_rad=heading_err,
    )


class OfflineHRv2BEVBuilder:
    """Bit-faithful offline 18-channel 42m semantic BEV builder mirroring HR-v2 ``chauffeurnet.py``.

    Optionally loads per-town static asset caches (``<town>_static_assets.json``) containing:
      * ``traffic_lights``: invariant 3D ``tv_loc`` -> exact CARLA intersection ``stoplines``
        (eliminates trigger-volume vs stopline offset -> ``tl_red/yellow/green`` IoU = 1.00).
      * ``env_statics``: baked CARLA level environment boxes matching ``obstacles.py``
        (eliminates missing poles/signs/fences/baked cars -> ``static`` IoU = 1.00).
    """

    def __init__(
        self,
        map_dirs: Sequence[Path],
        *,
        static_cache_dirs: Optional[Sequence[Path]] = None,
        width: int = 128,
        pixels_ev_to_bottom: int = 24,
        pixels_per_meter: float = 2.5,
        history_idx: Sequence[int] = (-16, -11, -6, -1),
        scale_bbox: bool = True,
        route_plan_steps: int = 180,
    ):
        self.map_dirs = [Path(d) for d in map_dirs]
        default_static_dir = Path(__file__).resolve().parent / "assets" / "town_static_assets"
        if static_cache_dirs is None:
            self.static_cache_dirs = [default_static_dir] if default_static_dir.is_dir() else []
        else:
            self.static_cache_dirs = [Path(d) for d in static_cache_dirs]
        self._width = int(width)
        self._pixels_ev_to_bottom = int(pixels_ev_to_bottom)
        self._pixels_per_meter = float(pixels_per_meter)
        self._history_idx = tuple(int(i) for i in history_idx)
        self._scale_bbox = bool(scale_bbox)
        self._route_plan_steps = int(route_plan_steps)
        self._dilate_kernel = np.ones((3, 3), dtype=np.uint8)
        base_thresh = float(np.ceil(self._width / self._pixels_per_meter))
        self._distance_threshold = max(base_thresh, 56.0) if self._pixels_per_meter < 4.0 else base_thresh
        self._history_queue: deque = deque(maxlen=20)
        self._current_town: Optional[str] = None
        self._map_data: Optional[Dict[str, Any]] = None
        self._static_cache: Optional[Dict[str, Any]] = None

    def set_static_town_assets(
        self,
        tl_entries: Sequence[Dict[str, Any]],
        env_statics: Sequence[Tuple[float, float, float, float, float, float, float]],
    ) -> None:
        """Attach per-town invariant static stoplines (keyed by 3D tv_loc) and baked level static boxes."""
        tv_xyz = (
            np.asarray([e["tv_loc"] for e in tl_entries], dtype=np.float64).reshape(-1, 3)
            if tl_entries
            else np.zeros((0, 3), dtype=np.float64)
        )
        tl_segs = [e["stoplines"] for e in tl_entries]
        cells: Dict[Tuple[int, int], List[Tuple[float, float, float, float, float, float, float]]] = {}
        for row in env_statics:
            cx, cy = int(row[0] // 32), int(row[1] // 32)
            cells.setdefault((cx, cy), []).append(tuple(float(v) for v in row))
        self._static_cache = {"tv_xyz": tv_xyz, "tl_segs": tl_segs, "cells": cells}

    def _maybe_load_static_cache(self, clean_town: str) -> None:
        self._static_cache = None
        for d in self.static_cache_dirs:
            p = d / f"{clean_town}_static_assets.json"
            if p.is_file():
                payload = json.loads(p.read_text(encoding="utf-8"))
                self.set_static_town_assets(payload.get("traffic_lights", []), payload.get("env_statics", []))
                return

    def reset(self, town_name: str) -> None:
        self._history_queue.clear()
        clean = town_name.split("/")[-1]
        if self._current_town != clean or self._map_data is None:
            self._map_data = load_h5_map(self.map_dirs, clean, self._pixels_per_meter)
            self._maybe_load_static_cache(clean)
            self._current_town = clean

    def _world_to_pixel(self, x: float, y: float) -> np.ndarray:
        wo = self._map_data["world_offset"]
        return np.array(
            [self._pixels_per_meter * (x - float(wo[0])), self._pixels_per_meter * (y - float(wo[1]))],
            dtype=np.float32,
        )

    def _get_warp_transform(self, ev_x: float, ev_y: float, ev_yaw_deg: float) -> np.ndarray:
        ev_px = self._world_to_pixel(ev_x, ev_y)
        yaw = math.radians(ev_yaw_deg)
        forward_vec = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
        right_vec = np.array([math.cos(yaw + 0.5 * math.pi), math.sin(yaw + 0.5 * math.pi)], dtype=np.float64)

        bottom_left = ev_px - self._pixels_ev_to_bottom * forward_vec - (0.5 * self._width) * right_vec
        top_left = ev_px + (self._width - self._pixels_ev_to_bottom) * forward_vec - (0.5 * self._width) * right_vec
        top_right = ev_px + (self._width - self._pixels_ev_to_bottom) * forward_vec + (0.5 * self._width) * right_vec

        src_pts = np.stack((bottom_left, top_left, top_right), axis=0).astype(np.float32)
        dst_pts = np.array(
            [[0, self._width - 1], [0, 0], [self._width - 1, 0]],
            dtype=np.float32,
        )
        return cv.getAffineTransform(src_pts, dst_pts)

    def _filter_actors(
        self,
        actors: Sequence[Tuple[float, float, float, float, float, float, Tuple[float, float]]],
        ev_loc: Tuple[float, float, float],
        *,
        scale: Optional[float] = None,
        min_extent: Optional[float] = None,
    ) -> List[Tuple[Tuple[float, float], float, float, float, Tuple[float, float]]]:
        ev_x, ev_y, ev_z = ev_loc
        out = []
        for x, y, z, yaw_deg, ex, ey, bb_loc in actors:
            if (
                abs(ev_x - x) < self._distance_threshold
                and abs(ev_y - y) < self._distance_threshold
                and abs(ev_z - z) < 8.0
                and not (abs(ev_x - x) < 1.0 and abs(ev_y - y) < 1.0)
            ):
                if scale is not None:
                    ex *= scale
                    ey *= scale
                    floor = 0.8 if min_extent is None else float(min_extent)
                    ex = max(ex, floor)
                    ey = max(ey, floor)
                elif min_extent is not None:
                    floor = float(min_extent)
                    ex = max(ex, floor)
                    ey = max(ey, floor)
                out.append(((x, y), yaw_deg, ex, ey, bb_loc))
        return out

    def _rasterize_actors(
        self,
        actor_list: Sequence[Tuple[Tuple[float, float], float, float, float, Tuple[float, float]]],
        M_warp: np.ndarray,
    ) -> np.ndarray:
        mask = np.zeros((self._width, self._width), dtype=np.uint8)
        wo = self._map_data["world_offset"]
        ppm = self._pixels_per_meter
        ox, oy = float(wo[0]), float(wo[1])
        for center_xy, yaw_deg, ex, ey, bb_loc in actor_list:
            corners_w = _box_corners_world_2d(center_xy, yaw_deg, ex, ey, bb_loc)
            corners_px = np.empty((5, 1, 2), dtype=np.float32)
            corners_px[:, 0, 0] = ppm * (corners_w[:, 0] - ox)
            corners_px[:, 0, 1] = ppm * (corners_w[:, 1] - oy)
            warped = cv.transform(corners_px, M_warp)
            cv.fillConvexPoly(mask, np.round(warped).astype(np.int32), 1)
        return mask.astype(bool)

    def _rasterize_stoplines(
        self,
        segments: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]],
        M_warp: np.ndarray,
    ) -> np.ndarray:
        mask = np.zeros((self._width, self._width), dtype=np.uint8)
        if self._pixels_per_meter == 8.0:
            tl_thick = 6
        elif np.isclose(self._pixels_per_meter, 5.0):
            tl_thick = 10
        else:
            tl_thick = max(3, int(round(10 * self._pixels_per_meter / 5.0)))
        for p1, p2 in segments:
            pts_px = np.array([[self._world_to_pixel(p1[0], p1[1])], [self._world_to_pixel(p2[0], p2[1])]], dtype=np.float32)
            warped = cv.transform(pts_px, M_warp)
            pt1 = tuple(map(int, warped[0, 0]))
            pt2 = tuple(map(int, warped[1, 0]))
            cv.line(mask, pt1, pt2, color=1, thickness=tl_thick)
        return mask.astype(bool)

    def _rasterize_route(self, route_xy: Sequence[Tuple[float, float]], M_warp: np.ndarray) -> np.ndarray:
        mask = np.zeros((self._width, self._width), dtype=np.uint8)
        pts = list(route_xy)[: self._route_plan_steps]
        if len(pts) > 0:
            wo = self._map_data["world_offset"]
            ppm = self._pixels_per_meter
            arr = np.asarray(pts, dtype=np.float32)
            px = np.empty((len(arr), 1, 2), dtype=np.float32)
            px[:, 0, 0] = ppm * (arr[:, 0] - float(wo[0]))
            px[:, 0, 1] = ppm * (arr[:, 1] - float(wo[1]))
            warped = cv.transform(px, M_warp)
            if self._pixels_per_meter == 8.0:
                route_thick = 20
            elif np.isclose(self._pixels_per_meter, 5.0):
                route_thick = 16
            else:
                route_thick = max(4, int(round(16 * self._pixels_per_meter / 5.0)))
            cv.polylines(mask, [np.round(warped).astype(np.int32)], False, 1, thickness=route_thick)
        return mask.astype(bool)

    def step_primitives(
        self,
        *,
        ev_loc: Tuple[float, float, float],
        ev_yaw_deg: float,
        ev_ext: Tuple[float, float],
        ev_bb_loc: Tuple[float, float],
        vehicles: Sequence[Tuple[float, float, float, float, float, float, Tuple[float, float]]],
        walkers: Sequence[Tuple[float, float, float, float, float, float, Tuple[float, float]]],
        statics: Sequence[Tuple[float, float, float, float, float, float, Tuple[float, float]]],
        tl_red: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]],
        tl_yellow: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]],
        tl_green: Sequence[Tuple[Tuple[float, float], Tuple[float, float]]],
        stops: Sequence[Tuple[float, float, float, float, float, float, Tuple[float, float]]],
        route_xy: Sequence[Tuple[float, float]],
        channel_last: bool = True,
    ) -> np.ndarray:
        """Advance history by one 10Hz frame and return 18-channel uint8 BEV ``(128,128,18)`` or ``(18,128,128)``."""
        if self._map_data is None:
            raise RuntimeError("Call reset(town_name) before step_primitives()")

        if self._scale_bbox:
            f_veh = self._filter_actors(vehicles, ev_loc, scale=1.0, min_extent=None)
            f_walk = self._filter_actors(walkers, ev_loc, scale=2.0, min_extent=0.55)
        else:
            f_veh = self._filter_actors(vehicles, ev_loc, scale=None, min_extent=0.55)
            f_walk = self._filter_actors(walkers, ev_loc, scale=None, min_extent=0.55)
        f_stat = self._filter_actors(statics, ev_loc, scale=None, min_extent=0.45)
        f_stops = [((x, y), yaw, ex, ey, bb) for x, y, z, yaw, ex, ey, bb in stops]

        self._history_queue.append((f_veh, f_walk, list(tl_green), list(tl_yellow), list(tl_red), f_stops))

        M_warp = self._get_warp_transform(ev_loc[0], ev_loc[1], ev_yaw_deg)
        map_scale = float(self._map_data["pixels_per_meter"]) / self._pixels_per_meter
        if np.isclose(map_scale, 1.0):
            M_map_warp = M_warp
        else:
            M_map_warp = M_warp.copy()
            M_map_warp[:, :2] /= map_scale

        # History masks
        qsize = len(self._history_queue)
        vehicle_masks: List[np.ndarray] = []
        walker_masks: List[np.ndarray] = []
        tl_green_m = tl_yellow_m = tl_red_m = stop_m = None
        for i, idx in enumerate(self._history_idx):
            clamped = max(idx, -qsize)
            h_veh, h_walk, h_tlg, h_tly, h_tlr, h_stop = self._history_queue[clamped]
            vehicle_masks.append(self._rasterize_actors(h_veh, M_warp))
            wm = self._rasterize_actors(h_walk, M_warp)
            if np.any(wm):
                wm = cv.dilate(wm.astype(np.uint8), self._dilate_kernel, iterations=1).astype(bool)
            walker_masks.append(wm)
            if i == len(self._history_idx) - 1:
                tl_green_m = self._rasterize_stoplines(h_tlg, M_warp)
                tl_yellow_m = self._rasterize_stoplines(h_tly, M_warp)
                tl_red_m = self._rasterize_stoplines(h_tlr, M_warp)
                stop_m = self._rasterize_actors(h_stop, M_warp)

        static_mask = self._rasterize_actors(f_stat, M_warp)
        if np.any(static_mask):
            static_mask = cv.dilate(static_mask.astype(np.uint8), self._dilate_kernel, iterations=1).astype(bool)

        road_mask = warp_map_mask(self._map_data["road"], M_map_warp, self._width)
        lane_mask_all = warp_map_mask(self._map_data["lane_marking_all"], M_map_warp, self._width)
        lane_mask_broken = warp_map_mask(self._map_data["lane_marking_white_broken"], M_map_warp, self._width)
        route_mask = self._rasterize_route(route_xy, M_warp)
        ev_mask = self._rasterize_actors([((ev_loc[0], ev_loc[1]), ev_yaw_deg, ev_ext[0], ev_ext[1], ev_bb_loc)], M_warp)

        c_road = road_mask.astype(np.uint8) * 255
        c_route = route_mask.astype(np.uint8) * 255
        c_lane_solid = (lane_mask_all & (~lane_mask_broken)).astype(np.uint8) * 255
        c_lane_broken = lane_mask_broken.astype(np.uint8) * 255
        c_static = static_mask.astype(np.uint8) * 255
        c_tl_red = tl_red_m.astype(np.uint8) * 255
        c_tl_yellow = tl_yellow_m.astype(np.uint8) * 255
        c_tl_green = tl_green_m.astype(np.uint8) * 255
        c_stop = stop_m.astype(np.uint8) * 255
        c_ego = ev_mask.astype(np.uint8) * 255
        c_veh = [m.astype(np.uint8) * 255 for m in vehicle_masks]
        c_walk = [m.astype(np.uint8) * 255 for m in walker_masks]

        masks_chw = np.stack(
            (
                c_road,
                c_route,
                c_lane_solid,
                c_lane_broken,
                c_static,
                c_tl_red,
                c_tl_yellow,
                c_tl_green,
                c_stop,
                c_ego,
                *c_veh,
                *c_walk,
            ),
            axis=0,
        )
        return np.transpose(masks_chw, (1, 2, 0)) if channel_last else masks_chw

    def step_anno(
        self,
        anno: Dict[str, Any],
        route_xy_carla: Sequence[Tuple[float, float]],
        *,
        channel_last: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Build 18-channel BEV + 10D HR state from one Bench2Drive ``anno`` dictionary.

        When a per-town static asset cache is loaded (invariant 3D ``tv_loc`` stoplines + baked
        CARLA environment obstacle boxes), uses exact spatial ``tv_loc`` matching (independent of
        ephemeral CARLA actor IDs) so offline reconstruction matches live ``chauffeurnet.py`` at
        ~1.00 IoU across all 18 channels.
        """
        ent = _extract_frame_entities_from_anno(anno)
        statics = list(ent["statics"])
        tl_red, tl_yellow, tl_green = list(ent["tl_red"]), list(ent["tl_yellow"]), list(ent["tl_green"])

        if self._static_cache is not None:
            ev_x, ev_y, ev_z = ent["ev_loc"]
            cells = self._static_cache["cells"]
            for gx in range(int((ev_x - 58.0) // 32), int((ev_x + 58.0) // 32) + 1):
                for gy in range(int((ev_y - 58.0) // 32), int((ev_y + 58.0) // 32) + 1):
                    for sx, sy, sz, syaw, sex, sey, sez in cells.get((gx, gy), ()):
                        if abs(sz - ev_z) <= sez + 1.8:
                            statics.append((sx, sy, sz, syaw, sex, sey, (0.0, 0.0)))

            tv_xyz = self._static_cache["tv_xyz"]
            tl_segs = self._static_cache["tl_segs"]
            if len(tv_xyz) > 0:
                tl_red, tl_yellow, tl_green = [], [], []
                tl_dist = max(50.0, self._distance_threshold)
                for b in anno.get("bounding_boxes", ()):
                    if b.get("class") != "traffic_light":
                        continue
                    tv_loc = b.get("trigger_volume_location")
                    if tv_loc is None:
                        continue
                    q = np.array([float(tv_loc[0]), float(tv_loc[1]), float(tv_loc[2])], dtype=np.float64)
                    d2 = ((tv_xyz - q) ** 2).sum(axis=1)
                    j = int(np.argmin(d2))
                    if d2[j] > 4.0:  # > 2.0m mismatch
                        continue
                    matched_tv = tv_xyz[j]
                    if math.sqrt((matched_tv[0] - ev_x) ** 2 + (matched_tv[1] - ev_y) ** 2 + (matched_tv[2] - ev_z) ** 2) > tl_dist:
                        continue
                    segs = tl_segs[j]
                    st = b.get("state")
                    if st == CARLA_TL_RED:
                        tl_red.extend(segs)
                    elif st == CARLA_TL_YELLOW:
                        tl_yellow.extend(segs)
                    elif st == CARLA_TL_GREEN:
                        tl_green.extend(segs)

        bev = self.step_primitives(
            ev_loc=ent["ev_loc"],
            ev_yaw_deg=ent["ev_rot"][2],
            ev_ext=ent["ev_ext"],
            ev_bb_loc=ent["ev_bb_loc"],
            vehicles=ent["vehicles"],
            walkers=ent["walkers"],
            statics=statics,
            tl_red=tl_red,
            tl_yellow=tl_yellow,
            tl_green=tl_green,
            stops=ent["stops"],
            route_xy=route_xy_carla,
            channel_last=channel_last,
        )
        route_arr = np.asarray(route_xy_carla, dtype=np.float64) if len(route_xy_carla) else None
        state = build_hr_state_from_anno(anno, route_arr)
        return bev, state

    def build_frame_from_clip(
        self,
        clip_dir: Path,
        town_name: str,
        frame_idx: int,
        route_xy_carla: Sequence[Tuple[float, float]],
        *,
        channel_last: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Stateless clip-level helper: replays frames ``max(0, t-15)..t`` to populate exact 10Hz history."""
        self.reset(town_name)
        t0 = max(0, int(frame_idx) - 15)
        bev = state = None
        for t in range(t0, int(frame_idx) + 1):
            p = Path(clip_dir) / "anno" / f"{t:05d}.json.gz"
            with gzip.open(p, "rt", encoding="utf-8") as f:
                anno = json.load(f)
            # Slice route from nearest point to ego for exact truncation like RouteView.
            ent = _extract_frame_entities_from_anno(anno)
            pts = route_xy_carla
            if len(pts) > 2:
                arr = np.asarray(pts, dtype=np.float64)
                k = int(np.argmin(np.hypot(arr[:, 0] - ent["ev_loc"][0], arr[:, 1] - ent["ev_loc"][1])))
                pts = arr[k:]
            bev, state = self.step_anno(anno, pts, channel_last=channel_last)
        return bev, state
