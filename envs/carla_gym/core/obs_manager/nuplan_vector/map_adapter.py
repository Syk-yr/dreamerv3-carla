"""CARLA OpenDRIVE geometry -> the checkpoint's vector-map contract."""
from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import math
import threading
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import cKDTree
from .geometry import Pose, carla_xyz, resample_polyline, road_level_mask


def lane_key(waypoint):
    return (int(waypoint.road_id), int(waypoint.section_id), int(waypoint.lane_id))


def roadblock_key(key):
    # Approximate nuPlan roadblock with road + section + direction of travel.
    return (key[0], key[1], 1 if key[2] > 0 else -1)


def speed_mps(value, unit="m/s"):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    factors = {"m/s": 1.0, "km/h": 1 / 3.6, "mph": 0.44704}
    if unit not in factors or not math.isfinite(value) or value <= 0:
        return None
    return value * factors[unit]


class OpenDriveSpeeds:
    def __init__(self, xml):
        self.roads, self.lanes, self.section_bounds = {}, {}, {}
        root = ET.fromstring(xml)
        for road in root.findall("road"):
            road_id = int(road.attrib["id"])
            types = []
            for item in road.findall("type"):
                speed = item.find("speed")
                types.append((float(item.get("s", 0)), None if speed is None else
                              speed_mps(speed.get("max"), speed.get("unit", "m/s"))))
            self.roads[road_id] = sorted(types)
            sections = road.findall("./lanes/laneSection")
            for section_id, section in enumerate(sections):
                origin = float(section.get("s", 0))
                end = float(sections[section_id+1].get("s", 0)) if section_id+1 < len(sections) else float(road.get("length", origin))
                for lane in section.findall("./left/lane") + section.findall("./right/lane"):
                    entries = [(origin + float(item.get("sOffset", 0)), speed_mps(item.get("max"), item.get("unit", "m/s")))
                               for item in lane.findall("speed")]
                    self.lanes[(road_id, section_id, int(lane.attrib["id"]))] = sorted(entries)
                    self.section_bounds[(road_id, section_id, int(lane.attrib["id"]))] = (origin, end)

    def at(self, key, s):
        for entries in (self.lanes.get(key, []), self.roads.get(key[0], [])):
            applicable = [value for start, value in entries if start <= s + 1e-6]
            if applicable:
                return applicable[-1]
        return None


@dataclass
class Lane:
    key: tuple
    center: np.ndarray  # right handed xyz, travel order
    left: np.ndarray
    right: np.ndarray
    s: np.ndarray
    junction: bool
    speed: float | None


@dataclass
class StopLine:
    xy: np.ndarray
    yaw: float
    width: float
    state: str
    actor_id: int


class Route:
    def __init__(self, carla_map, world_plan, allow_gaps=False):
        self.points, self.keys = [], []
        for item in world_plan:
            obj = item[0] if isinstance(item, (tuple, list)) else item
            wp = obj if hasattr(obj, "road_id") else carla_map.get_waypoint(obj.location if hasattr(obj, "location") else obj)
            if wp is None:
                raise ValueError("Route contains a point outside a driving lane")
            self.points.append(carla_xyz(wp.transform.location))
            self.keys.append(lane_key(wp))
        if len(self.points) < 2:
            raise ValueError("A route needs at least two dense driving waypoints")
        self.points = np.asarray(self.points)
        gap = np.linalg.norm(np.diff(self.points, axis=0), axis=-1)
        self.discontinuities = [dict(index=int(index), gap=float(gap[index - 1]))
                                for index in np.flatnonzero(gap > 6.0) + 1]
        if self.discontinuities and not allow_gaps:
            raise ValueError("Route is sparse (>6 m gaps). Densify with CARLA GlobalRoutePlanner before set_route.")
        self.distance = np.r_[0, np.cumsum(gap)]
        self.cursor = 0

    def update(self, pose, radius):
        # Search within a distance-bounded window to avoid jumping at self-crossings.
        start = max(0, self.cursor - 5)
        stop = int(np.searchsorted(self.distance, self.distance[self.cursor] + max(30, radius)))
        stop = min(len(self.points), max(stop, self.cursor + 2))
        # Do not let nearest-point matching jump to the far side of an
        # unresolved route gap, even when the route folds back near the ego.
        future_breaks = [item for item in self.discontinuities if item['index'] > self.cursor]
        boundary = future_breaks[0] if future_breaks else None
        if boundary is not None:
            stop = min(stop, boundary['index'])
        distance = np.linalg.norm(self.points[start:stop, :2] - pose.xy, axis=1)
        height = np.abs(self.points[start:stop, 2] - pose.z)
        distance[height > 3.0] += 1000
        nearest = start + int(np.argmin(distance))
        self.cursor = max(self.cursor, nearest)
        end = min(len(self.points), int(np.searchsorted(self.distance, self.distance[self.cursor] + radius)) + 1)
        begin = max(0, self.cursor - 3)
        if boundary is not None and end > boundary['index']:
            raise RuntimeError(
                f"Unresolved navigation discontinuity at index {boundary['index']} "
                f"(gap {boundary['gap']:.2f}m) within local route; refusing to score a fabricated connection")
        return self.points[begin:end], self.keys[begin:end]

    @property
    def remaining(self):
        if any(item['index'] > self.cursor for item in self.discontinuities):
            raise RuntimeError('Remaining route distance is undefined across a navigation discontinuity')
        return float(self.distance[-1] - self.distance[self.cursor])


# One immutable geometry/index per process. Bounded storage avoids retaining
# several large towns in every RL worker. The key includes OpenDRIVE contents
# and sampling options, so same-named maps on different servers cannot alias.
_MAP_GEOMETRY = OrderedDict()
_MAP_GEOMETRY_LOCK = threading.RLock()


class CarlaMapAdapter:
    def __init__(self, carla_map, model_config, config):
        self.map, self.model_config, self.config = carla_map, model_config, config
        xml = carla_map.to_opendrive()
        key = (getattr(carla_map, 'name', None), hashlib.sha256(xml.encode('utf8')).digest(),
               float(config.map_sample_distance), float(config.map_segment_length))
        with _MAP_GEOMETRY_LOCK:
            cached = _MAP_GEOMETRY.get(key)
            if cached is None:
                self.speeds = OpenDriveSpeeds(xml)
                self.lanes = tuple(self._build_lanes())
                if not self.lanes:
                    raise ValueError("CARLA map contains no driving lanes")
                points, owners = [], []
                for i, lane in enumerate(self.lanes):
                    points.extend(lane.center)
                    owners.extend([i] * len(lane.center))
                    for array in (lane.center, lane.left, lane.right, lane.s):
                        array.setflags(write=False)
                self.sample_points = np.asarray(points)
                self.sample_owners = np.asarray(owners, dtype=np.int64)
                self.sample_points.setflags(write=False)
                self.sample_owners.setflags(write=False)
                self.index = cKDTree(self.sample_points[:, :2])
                cached = (self.speeds, self.lanes, self.sample_points, self.sample_owners, self.index)
                _MAP_GEOMETRY.clear()
                _MAP_GEOMETRY[key] = cached
            else:
                self.speeds, self.lanes, self.sample_points, self.sample_owners, self.index = cached
        self.route = None
        self._light_cache = {}
        self.stop_lines = []
        self.route_local = np.empty((0, 2))
        self.local_lanes = []
        self.selected_keys = []

    def _build_lanes(self):
        grouped = {}
        # The API samples lane geometry, including junction connector roads.
        for wp in self.map.generate_waypoints(self.config.map_sample_distance):
            if str(wp.lane_type).split(".")[-1] != "Driving":
                continue
            grouped.setdefault(lane_key(wp), []).append(wp)
        # Retain endpoints of even very short junction connectors.
        for start, end in self.map.get_topology():
            for wp in (start, end):
                if str(wp.lane_type).split(".")[-1] == "Driving":
                    grouped.setdefault(lane_key(wp), []).append(wp)
        # generate_waypoints has no guarantee of sampling section endpoints;
        # get_topology can terminate on a successor road. Without explicit
        # endpoint sampling, adjoining polygons have 1-2 m false road gaps.
        if hasattr(self.map, "get_waypoint_xodr"):
            for key, (start, end) in self.speeds.section_bounds.items():
                if key not in grouped or end <= start:
                    continue
                epsilon = min(1e-4, (end-start)/10)
                for s in (start+epsilon, end-epsilon):
                    wp = self.map.get_waypoint_xodr(key[0], key[2], s)
                    if wp is not None and lane_key(wp) == key:
                        grouped[key].append(wp)
        lanes = []
        for key, samples in sorted(grouped.items()):
            ordered = sorted({round(w.s, 4): w for w in samples}.values(), key=lambda w: w.s)
            if len(ordered) < 2:
                continue
            xyz = np.array([carla_xyz(w.transform.location) for w in ordered])
            heading = np.array([-math.radians(w.transform.rotation.yaw) for w in ordered[:-1]])
            tangents = np.stack([np.cos(heading), np.sin(heading)], -1)
            alignment = (np.diff(xyz[:, :2], axis=0)*tangents).sum(-1)
            if np.median(alignment) < 0:
                ordered.reverse()
                xyz = xyz[::-1]
            # Split long OpenDRIVE sections into bounded lane tokens. Never bridge
            # a geometry discontinuity just because road/section/lane ids match.
            breaks = [0]
            distance = 0.0
            for i in range(1, len(ordered)):
                gap = float(np.linalg.norm(xyz[i]-xyz[i-1]))
                distance += gap
                if gap > self.config.map_sample_distance * 3.1:
                    if i - breaks[-1] >= 2:
                        self._append_lane(lanes, key, ordered[breaks[-1]:i])
                    breaks = [i]
                    distance = 0
                elif distance >= self.config.map_segment_length:
                    self._append_lane(lanes, key, ordered[breaks[-1]:i+1])
                    breaks = [i]
                    distance = 0
            if len(ordered) - breaks[-1] >= 2:
                self._append_lane(lanes, key, ordered[breaks[-1]:])
        return lanes

    def _append_lane(self, lanes, key, waypoints):
        xyz = np.array([carla_xyz(w.transform.location) for w in waypoints])
        yaws = np.array([-math.radians(w.transform.rotation.yaw) for w in waypoints])
        width = np.array([w.lane_width for w in waypoints])
        left = xyz.copy()
        right = xyz.copy()
        normal = np.stack([-np.sin(yaws), np.cos(yaws)], -1) * width[:, None] / 2
        left[:, :2] += normal
        right[:, :2] -= normal
        speeds = [self.speeds.at(key, w.s) for w in waypoints]
        known = [s for s in speeds if s is not None]
        speed = min(known) if len(known) == len(speeds) else None
        lanes.append(Lane(key, xyz, left, right, np.array([w.s for w in waypoints]),
                          any(w.is_junction for w in waypoints), speed))

    def set_route(self, world_plan, allow_gaps=False):
        self.route = Route(self.map, world_plan, allow_gaps=allow_gaps)

    def _light_geometry(self, light):
        if light.id in self._light_cache:
            return self._light_cache[light.id]
        affected = list(light.get_affected_lane_waypoints())
        stops = list(light.get_stop_waypoints())
        # CARLA's trigger-volume stop waypoints can precede the intersection
        # boundary by several meters (5.5 m in Town07). Continue monitoring the
        # controlled entry after passing that trigger: a green can turn red
        # before the vehicle actually enters the junction.
        for start in list(stops):
            wp, traveled, visited = start, 0.0, set()
            while not wp.is_junction and traveled < 35:
                marker = (lane_key(wp), round(wp.s, 2))
                if marker in visited:
                    break
                visited.add(marker)
                successors = wp.next(0.5)
                if not successors:
                    break
                if any(nxt.is_junction for nxt in successors):
                    if traveled > 0.1:
                        stops.append(wp)
                    break
                # Before a junction there should be one continuing lane. Avoid
                # inventing a stop boundary through an ambiguous branch.
                if len(successors) != 1:
                    break
                nxt = successors[0]
                traveled += np.linalg.norm(carla_xyz(nxt.transform.location)-carla_xyz(wp.transform.location))
                wp = nxt
        keys = {lane_key(w) for w in affected + stops}
        # nuPlan signals are attached to connectors. Extend incoming stop lanes
        # to their first junction; branch over all turns controlled by that light.
        frontier = [(w, 0.0, False) for w in affected + stops]
        visited = set()
        while frontier:
            wp, distance, entered = frontier.pop()
            mark = (lane_key(wp), round(wp.s, 1))
            if mark in visited or distance > 35:
                continue
            visited.add(mark)
            if wp.is_junction:
                keys.add(lane_key(wp))
                entered = True
            elif entered:
                continue
            for nxt in wp.next(2.0):
                frontier.append((nxt, distance+2.0, entered))
        self._light_cache[light.id] = keys, stops
        return keys, stops

    def features(self, pose, world, ego=None):
        cfg = self.model_config
        route_keys = []
        route_points = None
        if self.route is not None:
            route_points, route_keys = self.route.update(pose, self.config.map_radius)
            self.route_local = pose.points_to_local(route_points[:, :2])
        elif self.config.require_route:
            raise RuntimeError("A navigation route must be set before planning")
        hit = np.asarray(self.index.query_ball_point(pose.xy, self.config.map_radius), dtype=int)
        if len(hit):
            samples = self.sample_points[hit]
            keep = road_level_mask(samples, pose, self.config.max_height_difference, route_points)
            hit = hit[keep]
        candidates = list(set(self.sample_owners[hit].tolist()))
        candidates.sort(key=lambda i: (np.linalg.norm(self.lanes[i].center[:, :2]-pose.xy, axis=1).min(), i))
        if not candidates:
            raise RuntimeError("No nearby driving lanes at ego elevation")
        route_blocks = {roadblock_key(k) for k in route_keys}
        route_exact = set(route_keys)
        # A dense CARLA intersection can consume all 70 tokens with nearby
        # connector branches. Reserve room for upcoming requested lane tokens,
        # then keep the original distance ordering for the network.
        reserved = [i for i in candidates if self.lanes[i].key in route_exact][:cfg.route_num]
        chosen_ids = set(reserved)
        for i in candidates:
            if len(chosen_ids) >= cfg.lane_num:
                break
            chosen_ids.add(i)
        chosen = [self.lanes[i] for i in candidates if i in chosen_ids]
        lights, self.stop_lines = {}, []
        priorities = {"Unknown": 0, "Green": 1, "Yellow": 2, "Red": 3}
        for light in world.get_actors().filter("traffic.traffic_light*"):
            if np.linalg.norm(carla_xyz(light.get_location())[:2]-pose.xy) > self.config.map_radius + 40:
                continue
            keys, stops = self._light_geometry(light)
            state = str(light.get_state()).split(".")[-1]
            state = state if state in priorities else "Unknown"
            for key in keys:
                if priorities[state] >= priorities.get(lights.get(key, "Unknown"), 0):
                    lights[key] = state
            for wp in stops:
                stop_pose = Pose.from_carla(wp.transform)
                if road_level_mask([carla_xyz(wp.transform.location)], pose,
                                   self.config.max_height_difference, route_points)[0]:
                    self.stop_lines.append(StopLine(pose.points_to_local(stop_pose.xy), stop_pose.yaw-pose.yaw,
                                                    wp.lane_width, state, light.id))
        lane_array = np.zeros((cfg.lane_num, cfg.lane_len, 12), np.float32)
        speed_array = np.zeros((cfg.lane_num, 1), np.float32)
        has_speed = np.zeros((cfg.lane_num, 1), bool)
        on_route = []
        # The token budget is a model constraint, not a physical road boundary.
        # Safety checks use ALL local lane polygons and their original samples.
        self.local_lanes = [pose.points_to_local(np.concatenate([self.lanes[i].left[:, :2],
                                                               self.lanes[i].right[::-1, :2]]))
                            for i in candidates]
        self.selected_keys = []
        ego_key = lane_key(self.map.get_waypoint(ego.get_location())) if ego is not None else None
        for i, lane in enumerate(chosen):
            center = pose.points_to_local(resample_polyline(lane.center[:, :2], cfg.lane_len))
            left = pose.points_to_local(resample_polyline(lane.left[:, :2], cfg.lane_len))
            right = pose.points_to_local(resample_polyline(lane.right[:, :2], cfg.lane_len))
            delta = np.vstack([np.diff(center, axis=0), [0, 0]])
            onehot = np.zeros(4)
            onehot[{"Green": 0, "Yellow": 1, "Red": 2}.get(lights.get(lane.key), 3)] = 1
            lane_array[i] = np.concatenate([center, delta, left-center, right-center,
                                            np.tile(onehot, (cfg.lane_len, 1))], axis=1)
            speed = lane.speed
            # Current vehicle speed limit is authoritative only on its current
            # section/lane, never broadcast to the entire map.
            if ego is not None and lane.key == ego_key:
                current_limit = speed_mps(ego.get_speed_limit(), "km/h")
                if current_limit is not None:
                    speed = current_limit
            if speed is not None:
                speed_array[i, 0], has_speed[i, 0] = speed, True
            on_route.append(lane.key in route_exact if lane.junction else roadblock_key(lane.key) in route_blocks)
            self.selected_keys.append(lane.key)
        route_array = np.zeros((cfg.route_num, cfg.route_len, 12), np.float32)
        route_speed = np.zeros((cfg.route_num, 1), np.float32)
        route_has = np.zeros((cfg.route_num, 1), bool)
        exact_indices = [i for i, lane in enumerate(chosen) if lane.key in route_exact]
        adjacent_indices = [i for i, yes in enumerate(on_route) if yes and i not in exact_indices]
        indices = np.array(sorted((exact_indices+adjacent_indices)[:cfg.route_num]), dtype=int)
        if cfg.route_len != cfg.lane_len:
            raise ValueError("Checkpoint route_len and lane_len must match")
        route_array[:len(indices)] = lane_array[indices]
        route_speed[:len(indices)] = speed_array[indices]
        route_has[:len(indices)] = has_speed[indices]
        if self.config.require_route and not len(indices):
            raise RuntimeError("Navigation route has no overlap with local driving lanes")
        return {"lanes": lane_array, "lanes_speed_limit": speed_array, "lanes_has_speed_limit": has_speed,
                "route_lanes": route_array, "route_lanes_speed_limit": route_speed, "route_lanes_has_speed_limit": route_has}
