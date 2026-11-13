"""Adapted from https://github.com/zhejz/carla-roach/ CC-BY-NC 4.0 license."""

import numpy as np

from enum import Enum


class RoadOption(Enum):
    """
    RoadOption represents the possible topological configurations when moving from a segment of lane to other.
    """
    VOID = -1
    # VOID = 0
    LEFT = 1
    RIGHT = 2
    STRAIGHT = 3
    LANEFOLLOW = 4
    CHANGELANELEFT = 5
    CHANGELANERIGHT = 6


def remove_retraced_lane_prefix(previous, trace):
    """Discard a segment prefix that exactly retraces the preceding endpoint."""
    if not previous or len(trace) < 2:
        return trace
    end = previous[-1][0]
    start = trace[0][0]
    if not all(hasattr(wp, name) for wp in (start, end) for name in ('road_id', 'section_id', 'lane_id', 's')):
        return trace
    if start.transform.location.distance(end.transform.location) <= 4.0:
        return trace
    lane = (end.road_id, end.section_id, end.lane_id)
    direction = np.sign(end.s - start.s)
    if not direction or abs(end.s - start.s) > 50:
        return trace
    last_s = start.s
    for i, (waypoint, option) in enumerate(trace[:40]):
        if ((waypoint.road_id, waypoint.section_id, waypoint.lane_id) != lane or
                option != RoadOption.LANEFOLLOW or direction * (waypoint.s - last_s) < -1e-5):
            return trace
        if (abs(waypoint.s - end.s) < 0.05 and
                waypoint.transform.location.distance(end.transform.location) < 0.1):
            return trace[i + 1:]
        if direction * (waypoint.s - end.s) > 0.05:
            return trace
        last_s = waypoint.s
    return trace


def vector(location_1, location_2):
    """
    Returns the unit vector from location_1 to location_2

        :param location_1, location_2: carla.Location objects
    """
    x = location_2.x - location_1.x
    y = location_2.y - location_1.y
    z = location_2.z - location_1.z
    norm = np.linalg.norm([x, y, z]) + np.finfo(float).eps

    return [x / norm, y / norm, z / norm]


def get_sampled_topology(map_topology, resolution):
    """
    Accessor for topology.
    This function retrieves topology from the server as a list of
    road segments as pairs of waypoint objects, and processes the
    topology into a list of dictionary objects.

        :return topology: list of dictionary objects with the following attributes
            entry   -   waypoint of entry point of road segment
            entryxyz-   (x,y,z) of entry point of road segment
            exit    -   waypoint of exit point of road segment
            exitxyz -   (x,y,z) of exit point of road segment
            path    -   list of waypoints separated by 1m from entry
                        to exit
    """
    topology = []
    # Retrieving waypoints to construct a detailed topology
    for segment in map_topology:
        wp1, wp2 = segment[0], segment[1]
        l1, l2 = wp1.transform.location, wp2.transform.location
        # Rounding off to avoid floating point imprecision
        x1, y1, z1, x2, y2, z2 = np.round([l1.x, l1.y, l1.z, l2.x, l2.y, l2.z], 0)
        wp1.transform.location, wp2.transform.location = l1, l2
        seg_dict = dict()
        seg_dict['entry'], seg_dict['exit'] = wp1, wp2
        seg_dict['entryxyz'], seg_dict['exitxyz'] = (x1, y1, z1), (x2, y2, z2)
        seg_dict['path'] = []
        endloc = wp2.transform.location
        if wp1.transform.location.distance(endloc) > resolution:
            w = wp1
            visited = set()
            # A route may curve or pass through a section transition. Allow
            # many short real samples but bound corrupt/nonterminating graphs.
            arc_span = abs(float(getattr(wp2, 's', 0.0)) - float(getattr(wp1, 's', 0.0)))
            limit = max(16384, int(arc_span / resolution * 128) + 128)
            while w.transform.location.distance(endloc) > resolution:
                loc = w.transform.location
                marker = (w.road_id, w.section_id, w.lane_id,
                          round(float(getattr(w, 's', 0.0)), 3),
                          round(float(loc.x), 3), round(float(loc.y), 3), round(float(loc.z), 3))
                if marker in visited:
                    raise ValueError(f'Cycle in CARLA topology segment: road={wp1.road_id} '
                                     f'section={wp1.section_id} lane={wp1.lane_id}')
                visited.add(marker)
                if len(visited) > limit:
                    raise ValueError(f'CARLA topology segment exceeds {limit} samples: '
                                     f'road={wp1.road_id} section={wp1.section_id} lane={wp1.lane_id}')
                # CARLA may report no successor when a requested step crosses
                # a section boundary. Try progressively shorter actual CARLA
                # steps; never synthesize a connection across a missing segment.
                step = resolution
                successors = []
                for _ in range(7):
                    successors = w.next(step)
                    if successors:
                        break
                    step /= 2.0
                short_step = bool(successors) and step < resolution
                if not successors:
                    raise ValueError(
                        "Incomplete CARLA topology segment: "
                        f"road={wp1.road_id} section={wp1.section_id} lane={wp1.lane_id} "
                        f"entry={l1} exit={l2}; no successor at {w.transform.location}"
                    )
                next_w = successors[0]
                if next_w.transform.location.distance(w.transform.location) < 1e-6:
                    raise ValueError(
                        "Non-progressing CARLA topology segment: "
                        f"road={wp1.road_id} section={wp1.section_id} lane={wp1.lane_id} "
                        f"entry={l1} exit={l2}"
                    )
                w = next_w
                if short_step or w.transform.location.distance(endloc) > resolution:
                    seg_dict['path'].append(w)
        # Short segments already have real entry/exit waypoints; their sampled
        # path is empty and must not assume a successor beyond the exit.
        topology.append(seg_dict)
    return topology
