#!/usr/bin/env python3
"""bench2drive/tools/build_rl_train_routes.py

Builds a strictly deterministic, corridor-disjoint, trigger- and completion-verified RL
training route suite (`bench2drive_rl_train.xml` + `env0..K-1.xml`), an independent
geographically isolated development split (`bench2drive_rl_dev20.xml`), and a signed
manifest (`bench2drive_rl_manifest.json`).

Key guarantees:
  1. 100% deterministic across `PYTHONHASHSEED`: all 44 Bench2Drive skills are explicitly
     mapped in `SKILL_FAMILIES` and any fallback uses `zlib.crc32` instead of `hash()`.
  2. True Euclidean arc-length calculation (`_arc_length_m`) rather than waypoint count.
  3. Uses CARLA `GlobalRoutePlanner(cmap, 1.0)` on local OpenDRIVE `.xodr` maps when
     available, verifying BOTH trigger geometry (`RouteParser.is_scenario_at_route`) AND
     natural scenario completion geometry (e.g., `InterurbanAdvancedActorFlow` passing
     within 10 m and in front of `_sink_wp_2`) on the FINAL written XML reloaded from disk.
  4. Enforces 0 contiguous >=25 m 3D co-directional corridor overlaps (`d3d < 1.5 m`,
     `dyaw < 10 deg`) between Test-Train, Test-Dev, Train-Dev, AND pairwise within Train.
"""
import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
import os
import statistics
import tempfile
from contextlib import ExitStack
import random
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
import zlib

_TOOLS = os.path.dirname(os.path.abspath(__file__))
_B2D = os.path.dirname(_TOOLS)
_REPO = os.path.dirname(_B2D)
_DATA_DIR = os.path.join(_REPO, "leaderboard", "data")

# Complete explicit mapping of all 44 Bench2Drive skills into 4 balanced families.
SKILL_FAMILIES = {
    0: {  # Interactive Junctions & Unprotected Turns (13 skills)
        "SignalizedJunctionLeftTurn",
        "SignalizedJunctionRightTurn",
        "SignalizedJunctionLeftTurnEnterFlow",
        "NonSignalizedJunctionLeftTurn",
        "NonSignalizedJunctionRightTurn",
        "NonSignalizedJunctionLeftTurnEnterFlow",
        "VanillaSignalizedTurnEncounterGreenLight",
        "VanillaSignalizedTurnEncounterRedLight",
        "VanillaNonSignalizedTurn",
        "VanillaNonSignalizedTurnEncounterStopsign",
        "T_Junction",
        "BlockedIntersection",
        "VehicleTurningRoute",
    },
    1: {  # Dynamic Cut-Ins, VRUs & Red-Light Runners (12 skills)
        "ParkingCutIn",
        "StaticCutIn",
        "HighwayCutIn",
        "DynamicObjectCrossing",
        "ParkingCrossingPedestrian",
        "PedestrianCrossing",
        "CrossingBicycleFlow",
        "OppositeVehicleRunningRedLight",
        "OppositeVehicleTakingPriority",
        "EnterActorFlow",
        "EnterActorFlowV2",
        "VehicleTurningRoutePedestrian",
    },
    2: {  # Static/Moving Obstacle Lane-Borrowing & Hazard Avoidance (12 skills)
        "ConstructionObstacle",
        "ConstructionObstacleTwoWays",
        "Accident",
        "AccidentTwoWays",
        "ParkedObstacle",
        "ParkedObstacleTwoWays",
        "HazardAtSideLane",
        "HazardAtSideLaneTwoWays",
        "VehicleOpensDoor",
        "VehicleOpensDoorTwoWays",
        "HardBreakRoute",
        "ControlLoss",
    },
    3: {  # High-Speed Merging, Lane Changing & Dense Traffic Flow (9 skills)
        "HighwayExit",
        "InterurbanAdvancedActorFlow",
        "InterurbanActorFlow",
        "MergerIntoSlowTraffic",
        "MergerIntoSlowTrafficV2",
        "SequentialLaneChange",
        "ParkingExit",
        "YieldToEmergencyVehicle",
        "InvadingTurn",
    },
}


def _load_carla_planners(towns):
    """Fail closed. A partial map installation must never produce a GRP manifest."""
    root = Path(os.environ.get("CARLA_ROOT", "/root/autodl-tmp/CARLA_0.9.15"))
    sys.path[:0] = [str(root / "PythonAPI/carla"), str(root / "PythonAPI")]
    import carla
    from agents.navigation.global_route_planner import GlobalRoutePlanner

    files = {p.stem: p for p in (root / "CarlaUE4/Content/Carla/Maps").rglob("*.xodr")}
    missing = set(towns) - files.keys()
    if missing:
        raise FileNotFoundError(f"Missing OpenDRIVE maps under {root}: {sorted(missing)}")
    planners = {}
    for town in sorted(towns):
        cmap = carla.Map(town, files[town].read_text(encoding="utf-8"))
        planners[town] = (carla, cmap, GlobalRoutePlanner(cmap, 1.0))
    print(f"[build_routes] GlobalRoutePlanner (1.0 m): {sorted(planners)}")
    return planners, {town: _sha256_file(files[town]) for town in sorted(towns)}


def partition_routes(routes, num_envs, seed=0):
    """Round-robin within each family, continuing across boundaries for equal sizes."""
    if not 1 <= num_envs <= len(routes):
        raise ValueError(f"num_envs must be between 1 and {len(routes)}")
    by_family = defaultdict(list)
    for r in routes:
        by_family[assign_skill_family(r.find("scenarios/scenario").attrib["type"])].append(r)
    rng = random.Random(seed)
    buckets = [[] for _ in range(num_envs)]
    offset = 0
    for family in sorted(by_family):
        group = by_family[family]
        rng.shuffle(group)
        for r in group:
            buckets[offset % num_envs].append(r)
            offset += 1
    for bucket in buckets:
        rng.shuffle(bucket)
    return buckets


def _xyz(elem):
    return (
        float(elem.attrib["x"]),
        float(elem.attrib["y"]),
        float(elem.attrib.get("z", 0.0)),
    )


def _dist2d(p1, p2) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _dist3d(p1, p2) -> float:
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2 + (p1[2] - p2[2]) ** 2)


def _angle_diff_deg(a1: float, a2: float) -> float:
    return abs((a1 - a2 + 180.0) % 360.0 - 180.0)


def _arc_length_m(dense_pts) -> float:
    if len(dense_pts) < 2:
        return 0.0
    total = 0.0
    for i in range(len(dense_pts) - 1):
        total += _dist3d(dense_pts[i], dense_pts[i + 1])
    return total


def _seg_dist_2d(a, b, p):
    vx, vy = b[0] - a[0], b[1] - a[1]
    l2 = vx * vx + vy * vy
    if l2 < 1e-6:
        return math.hypot(p[0] - a[0], p[1] - a[1]), 0.0
    t = max(0.0, min(1.0, ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / l2))
    qx, qy = a[0] + t * vx, a[1] + t * vy
    return math.hypot(p[0] - qx, p[1] - qy), t


def _trace_or_densify_route(town: str, wps, planners: dict):
    """Trace route at 1m resolution via CARLA GlobalRoutePlanner if available, else 1m polyline."""
    if planners and town not in planners:
        raise ValueError(f"No planner for {town}")
    if town in planners and len(wps) >= 2:
        carla_mod, _, grp = planners[town]
        pts = []
        for i in range(len(wps) - 1):
            l0 = carla_mod.Location(x=wps[i][0], y=wps[i][1], z=wps[i][2])
            l1 = carla_mod.Location(x=wps[i + 1][0], y=wps[i + 1][1], z=wps[i + 1][2])
            trace = grp.trace_route(l0, l1)
            if not trace:
                raise RuntimeError(f"Empty GRP trace in {town}: {l0} to {l1}")
            for j, (wp, _) in enumerate(trace):
                if pts and j == 0 and _dist3d(pts[-1], (wp.transform.location.x, wp.transform.location.y, wp.transform.location.z)) < 0.25:
                    continue
                tf = wp.transform
                pts.append(
                    (
                        float(tf.location.x),
                        float(tf.location.y),
                        float(tf.location.z),
                        float(tf.rotation.yaw),
                    )
                )
        if pts:
            return pts

    pts = []
    for i in range(len(wps) - 1):
        p0, p1 = wps[i], wps[i + 1]
        d = _dist2d(p0, p1)
        if d < 1e-3:
            continue
        yaw = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
        n = max(1, int(round(d)))
        for k in range(n):
            u = k / float(n)
            pts.append(
                (
                    p0[0] + u * (p1[0] - p0[0]),
                    p0[1] + u * (p1[1] - p0[1]),
                    p0[2] + u * (p1[2] - p0[2]),
                    yaw,
                )
            )
    if len(wps) >= 2:
        p0, p1 = wps[-2], wps[-1]
        yaw = math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0]))
        pts.append((p1[0], p1[1], p1[2], yaw))
    return pts


def _is_trigger_valid_on_trace(txyz, tyaw: float, dense_pts, dist_thresh: float = 2.0, angle_thresh: float = 10.0) -> bool:
    """Use RouteParser distance and yaw thresholds, with symmetric height rejection."""
    for rx, ry, rz, ryaw in dense_pts:
        dpos = math.hypot(txyz[0] - rx, txyz[1] - ry)
        dz = abs(txyz[2] - rz)
        dyaw = (tyaw - ryaw) % 360.0
        if dz < dist_thresh and dpos < dist_thresh and (dyaw < angle_thresh or dyaw > (360.0 - angle_thresh)):
            return True
    return False


def _verify_scenario_completion_on_trace(town: str, scen_elem, dense_pts, planners: dict) -> bool:
    """Verify natural scenario completion condition is reachable along `dense_pts`.
    Specifically for `InterurbanAdvancedActorFlow`: ego must reach within 10 m and in front
    of `_sink_wp_2 = map.get_waypoint(start_actor_flow).get_left_lane()` (actor_flow.py:735).
    """
    stype = scen_elem.attrib.get("type", "")
    if stype != "InterurbanAdvancedActorFlow":
        return True
    sf = scen_elem.find("start_actor_flow")
    if sf is None:
        return False
    sxyz = _xyz(sf)

    if town in planners:
        carla_mod, cmap, _ = planners[town]
        src_wp = cmap.get_waypoint(carla_mod.Location(x=sxyz[0], y=sxyz[1], z=sxyz[2]))
        if src_wp is None:
            return False
        sink2 = src_wp.get_left_lane()
        if sink2 is None or sink2.lane_type != carla_mod.LaneType.Driving:
            return False
        end = scen_elem.find("end_actor_flow")
        if end is None:
            return False
        sink1 = cmap.get_waypoint(carla_mod.Location(*_xyz(end)))
        source2 = sink1.get_left_lane() if sink1 is not None else None
        if source2 is None or source2.lane_type != carla_mod.LaneType.Driving:
            return False
        loc = sink2.transform.location
        fwd = sink2.transform.get_forward_vector()
        trig = scen_elem.find("trigger_point")
        started = False
        for rx, ry, rz, ryaw in dense_pts:
            if not started:
                started = _is_trigger_valid_on_trace(_xyz(trig), float(trig.get("yaw", 0)), [(rx, ry, rz, ryaw)])
                continue
            dx, dy, dz = rx - loc.x, ry - loc.y, rz - loc.z
            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            dot = dx * fwd.x + dy * fwd.y + dz * fwd.z
            if dist < 10.0 and dot > 0.0:
                return True
        return False

    # Offline fallback: route polyline must pass within <= 12 m of start_actor_flow
    # and continue at least 5 m past the closest point (approximating in-front condition).
    best_i = -1
    best_d = 1e9
    for i, p in enumerate(dense_pts):
        d = _dist2d(p, sxyz)
        if d < best_d:
            best_d = d
            best_i = i
    if best_d > 12.0 or best_i < 0:
        return False
    rem_arc = _arc_length_m(dense_pts[best_i:])
    return rem_arc >= 5.0


def _max_contiguous_3d_overlap_m(
    dense_a,
    dense_b,
    d3d_thresh: float = 1.5,
    yaw_thresh_deg: float = 10.0,
) -> float:
    """Compute maximum contiguous co-directional 3D shared length (in meters) between A and B."""
    if not dense_a or not dense_b:
        return 0.0
    ax_min = min(p[0] for p in dense_a)
    ax_max = max(p[0] for p in dense_a)
    ay_min = min(p[1] for p in dense_a)
    ay_max = max(p[1] for p in dense_a)
    bx_min = min(p[0] for p in dense_b)
    bx_max = max(p[0] for p in dense_b)
    by_min = min(p[1] for p in dense_b)
    by_max = max(p[1] for p in dense_b)
    if (
        ax_max + d3d_thresh < bx_min
        or bx_max + d3d_thresh < ax_min
        or ay_max + d3d_thresh < by_min
        or by_max + d3d_thresh < ay_min
    ):
        return 0.0

    cur_len = 0.0
    max_len = 0.0
    prev_pa = None
    for pa in dense_a:
        hit = False
        for pb in dense_b:
            if abs(pa[0] - pb[0]) < d3d_thresh and abs(pa[1] - pb[1]) < d3d_thresh and abs(pa[2] - pb[2]) < d3d_thresh:
                if _dist3d(pa, pb) < d3d_thresh and _angle_diff_deg(pa[3], pb[3]) < yaw_thresh_deg:
                    hit = True
                    break
        if hit:
            if prev_pa is not None:
                cur_len += _dist3d(prev_pa, pa)
            if cur_len > max_len:
                max_len = cur_len
            prev_pa = pa
        else:
            cur_len = 0.0
            prev_pa = None
    return max_len


def _extract_route_signature(route_elem, planners: dict):
    town = route_elem.attrib.get("town", "")
    wps = [_xyz(p) for p in route_elem.findall("waypoints/position")]
    dense_pts = _trace_or_densify_route(town, wps, planners)
    scens = []
    for s in route_elem.findall("scenarios/scenario"):
        tp = s.attrib.get("type", "")
        trig = s.find("trigger_point")
        if trig is not None:
            txyz = _xyz(trig)
            tyaw = float(trig.attrib.get("yaw", 0.0))
        else:
            txyz = wps[0] if wps else (0.0, 0.0, 0.0)
            tyaw = 0.0
        scens.append((tp, txyz, tyaw))
    return town, wps, dense_pts, scens


def _is_overlapping_index(
    town: str,
    dense_pts,
    scens,
    ref_index: dict,
    min_trig_dist_m: float = 35.0,
    max_contiguous_m: float = 25.0,
) -> bool:
    if town not in ref_index:
        return False
    for _, txyz, _ in scens:
        for _, ref_xyz in ref_index[town]["triggers"]:
            if _dist2d(txyz, ref_xyz) < min_trig_dist_m:
                return True
    for ref_dense in ref_index[town]["polylines"]:
        # Sampling on differently curved lanes can give different contiguous
        # lengths in each direction. Reject either trace crossing the limit.
        if (_max_contiguous_3d_overlap_m(dense_pts, ref_dense) >= max_contiguous_m or
                _max_contiguous_3d_overlap_m(ref_dense, dense_pts) >= max_contiguous_m):
            return True
    return False


def _slice_official_onlane_route(
    long_route, scen_elem, new_id: int, planners: dict, max_arc_m: float = 450.0
):
    """Slice a short single-scenario route for `HighwayExit` or `InterurbanAdvancedActorFlow`
    using ONLY official on-lane geometry from `long_route`.

    - When CARLA `GlobalRoutePlanner` is available: traces the parent `long_route` directly,
      locates the trigger point with matching heading, slices from ~4 m before trigger to
      ~25 m past the scenario's natural completion point (e.g. `_sink_wp_2` for
      `InterurbanAdvancedActorFlow` or exit junction for `HighwayExit`), writes dense 2 m
      on-lane waypoints, and re-traces the written route to verify arc length and completion.
    - Offline fallback (without CARLA): matches the heading-aligned parent segment (`cos >= 0.3`),
      includes post-junction / post-`start_actor_flow` official waypoints so the completion
      criterion is satisfied, and rejects any candidate exceeding `max_arc_m`.
    """
    town = long_route.attrib["town"]
    stype = scen_elem.attrib.get("type", "")
    wps_xyz = [_xyz(p) for p in long_route.findall("waypoints/position")]
    trig = scen_elem.find("trigger_point")
    if trig is None or len(wps_xyz) < 2:
        return None
    tx, ty, tz = _xyz(trig)
    tyaw_deg = float(trig.attrib.get("yaw", 0.0))
    tyaw_rad = math.radians(tyaw_deg)
    ux, uy = math.cos(tyaw_rad), math.sin(tyaw_rad)

    sf = scen_elem.find("start_actor_flow")
    ef = scen_elem.find("end_actor_flow")
    sxyz = _xyz(sf) if sf is not None else None
    exyz = _xyz(ef) if ef is not None else None

    dense_slice = None
    chosen_wps = None

    if town in planners:
        carla_mod, cmap, _ = planners[town]
        full_trace = _trace_or_densify_route(town, wps_xyz, planners)
        # Locate trigger index along parent full_trace with exact RouteParser geometry + yaw
        t_idx = -1
        best_td = 1e9
        for i, (rx, ry, rz, ryaw) in enumerate(full_trace):
            d = math.hypot(rx - tx, ry - ty)
            if d < 2.0 and abs(rz - tz) < 2.0 and _angle_diff_deg(tyaw_deg, ryaw) < 10.0:
                if d < best_td:
                    best_td = d
                    t_idx = i
        if t_idx < 0:
            return None

        start_idx = max(0, t_idx - 4)
        end_idx = -1
        if stype == "InterurbanAdvancedActorFlow" and sxyz is not None:
            src_wp = cmap.get_waypoint(carla_mod.Location(x=sxyz[0], y=sxyz[1], z=sxyz[2]))
            sink2 = src_wp.get_left_lane() if src_wp is not None else None
            if sink2 is None:
                return None
            loc = sink2.transform.location
            fwd = sink2.transform.get_forward_vector()
            # Find first index after t_idx that passes within <10m and in front of sink2
            for j in range(t_idx + 1, min(len(full_trace), t_idx + 420)):
                rx, ry, rz, _ = full_trace[j]
                dx, dy, dz = rx - loc.x, ry - loc.y, rz - loc.z
                if math.sqrt(dx * dx + dy * dy + dz * dz) < 10.0 and (dx * fwd.x + dy * fwd.y + dz * fwd.z) > 0.0:
                    end_idx = min(len(full_trace), j + 25)
                    break
        elif stype == "HighwayExit" and exyz is not None:
            # Find closest point to end_actor_flow / junction exit within 420m after t_idx
            best_j = -1
            best_ed = 1e9
            for j in range(t_idx + 20, min(len(full_trace), t_idx + 420)):
                d = _dist2d(full_trace[j], exyz)
                if d < best_ed:
                    best_ed = d
                    best_j = j
            if best_j > t_idx:
                end_idx = min(len(full_trace), best_j + 30)

        if end_idx <= start_idx + 20:
            return None
        cand_slice = full_trace[start_idx:end_idx]
        if _arc_length_m(cand_slice) > max_arc_m:
            return None
        dense_slice = cand_slice
        # Downsample to 2m-spaced waypoints (identical format to bench2drive220.xml)
        chosen_wps = [(p[0], p[1], p[2]) for p in dense_slice[::2]]
        if _dist3d(chosen_wps[-1], dense_slice[-1]) > 0.5:
            chosen_wps.append((dense_slice[-1][0], dense_slice[-1][1], dense_slice[-1][2]))
    else:
        # Offline fallback: find the heading-aligned parent segment [pts[i], pts[i+1]]
        best_i = -1
        best_score = 1e9
        for i in range(len(wps_xyz) - 1):
            d_seg, _ = _seg_dist_2d(wps_xyz[i], wps_xyz[i + 1], (tx, ty))
            vx = wps_xyz[i + 1][0] - wps_xyz[i][0]
            vy = wps_xyz[i + 1][1] - wps_xyz[i][1]
            vn = math.hypot(vx, vy) + 1e-6
            cos_a = (vx * ux + vy * uy) / vn
            if d_seg < 90.0 and cos_a >= 0.30:
                if d_seg < best_score:
                    best_score = d_seg
                    best_i = i
        if best_i < 0:
            return None

        # Collect downstream official waypoints from pts[best_i + 1] onward until scenario completion
        cand = [(tx, ty, tz)]
        j = best_i + 1
        while j < len(wps_xyz):
            cand.append(wps_xyz[j])
            arc = sum(_dist3d(cand[k], cand[k + 1]) for k in range(len(cand) - 1))
            if arc > max_arc_m:
                cand.pop()
                break
            if stype == "InterurbanAdvancedActorFlow" and sxyz is not None:
                # Check if cand polyline now passes within <=12m of start_actor_flow and extends >=5m past it
                tmp_dense = _trace_or_densify_route(town, cand, {})
                if _verify_scenario_completion_on_trace(town, scen_elem, tmp_dense, {}):
                    break
            elif stype == "HighwayExit" and exyz is not None:
                if _dist2d(cand[-1], exyz) < 100.0 and arc >= 120.0:
                    break
            else:
                if arc >= 120.0:
                    break
            j += 1

        if len(cand) < 2:
            return None
        chosen_wps = cand

    # Build XML element and RE-TRACE it from its final written waypoints for exact verification!
    rt = ET.Element("route", {"id": str(new_id), "town": town})
    weathers = long_route.find("weathers")
    if weathers is not None:
        rt.append(copy.deepcopy(weathers))
    wps_node = ET.SubElement(rt, "waypoints")
    for px, py, pz in chosen_wps:
        ET.SubElement(wps_node, "position", {"x": f"{px:.1f}", "y": f"{py:.1f}", "z": f"{pz:.1f}"})
    scens_node = ET.SubElement(rt, "scenarios")
    scens_node.append(copy.deepcopy(scen_elem))

    # Re-expand from final XML attributes (after rounding to 0.1m) and verify all criteria
    final_wps = [_xyz(p) for p in rt.findall("waypoints/position")]
    final_trace = _trace_or_densify_route(town, final_wps, planners)
    final_arc = _arc_length_m(final_trace)
    if final_arc < 30.0 or final_arc > max_arc_m:
        return None
    if not _is_trigger_valid_on_trace((tx, ty, tz), tyaw_deg, final_trace):
        return None
    if not _verify_scenario_completion_on_trace(town, scen_elem, final_trace, planners):
        return None
    return rt


def assign_skill_family(scen_type: str) -> int:
    for fam_id, types_set in SKILL_FAMILIES.items():
        if scen_type in types_set:
            return fam_id
    return zlib.crc32(scen_type.encode("utf-8")) % 4


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--test-xml", default=os.path.join(_DATA_DIR, "bench2drive220.xml"))
    ap.add_argument("--val004-xml", default=os.path.join(_DATA_DIR, "bench2drive_0.0.4_val.xml"))
    ap.add_argument("--train-xml", default=os.path.join(_DATA_DIR, "routes_training.xml"))
    ap.add_argument("--val-xml", default=os.path.join(_DATA_DIR, "routes_validation.xml"))
    ap.add_argument("--out-prefix", default=os.path.join(_DATA_DIR, "bench2drive_rl_train"))
    ap.add_argument("--dev-out", default=os.path.join(_DATA_DIR, "bench2drive_rl_dev20.xml"))
    ap.add_argument("--manifest-out", default=os.path.join(_DATA_DIR, "bench2drive_rl_manifest.json"))
    ap.add_argument("--min-trig-dist-m", type=float, default=35.0)
    ap.add_argument("--max-contiguous-overlap-m", type=float, default=25.0)
    ap.add_argument("--max-arc-len-m", type=float, default=450.0)
    ap.add_argument("--num-envs", type=int, default=3)
    ap.add_argument("--offline", action="store_true", help="Explicit polyline preview only. Not accepted for training.")
    args = ap.parse_args()

    if args.offline:
        preview = Path(_DATA_DIR) / "offline_preview"
        for key, name in (("out_prefix", "bench2drive_rl_train"), ("dev_out", "bench2drive_rl_dev20.xml"),
                          ("manifest_out", "bench2drive_rl_manifest.json")):
            if getattr(args, key) == os.path.join(_DATA_DIR, name):
                setattr(args, key, str(preview / name))
    with ExitStack() as stack:
        _build(args, stack)


def _build(args, stack):
    towns = {r.attrib["town"] for p in (args.test_xml, args.val004_xml, args.train_xml, args.val_xml)
             if os.path.isfile(p) for r in ET.parse(p).iterfind("route")}
    planners, map_hashes = ({}, {}) if args.offline else _load_carla_planners(towns)
    backend_name = "carla_global_route_planner_1m" if planners else "offline_polyline_1m"

    # 1. Index all 220 official evaluation routes from bench2drive220.xml
    test_root = ET.parse(args.test_xml).getroot()
    test_routes = test_root.findall("route")
    test_ids = set()
    test_skills = set()
    test_index = defaultdict(lambda: {"triggers": [], "polylines": []})

    for r in test_routes:
        test_ids.add(r.attrib["id"])
        town, _, dense_pts, scens = _extract_route_signature(r, planners)
        for tp, txyz, _ in scens:
            test_skills.add(tp)
            test_index[town]["triggers"].append((tp, txyz))
        if dense_pts:
            test_index[town]["polylines"].append(dense_pts)

    print(
        f"[build_routes] Indexed official test set bench2drive220.xml: "
        f"{len(test_routes)} routes, {len(test_skills)} skills (backend={backend_name})."
    )

    candidate_pool = []  # list of (route_elem, town, dense_pts, scens)
    skill_counts = Counter()
    accepted_index = defaultdict(lambda: {"triggers": [], "polylines": []})
    next_synth_id = 80000

    # 2. Filter bench2drive_0.0.4_val.xml with strict ID, 35m trigger, 25m contiguous 3D corridor,
    #    and max arc length exclusion (both against bench2drive220.xml AND mutually among accepted routes)
    val004_routes = ET.parse(args.val004_xml).getroot().findall("route")
    n_leaked_test = 0
    n_internal_dup = 0
    for r in val004_routes:
        if r.attrib["id"] in test_ids:
            n_leaked_test += 1
            continue
        town, _, dense_pts, scens = _extract_route_signature(r, planners)
        if not scens or not dense_pts:
            continue
        if _arc_length_m(dense_pts) > args.max_arc_len_m:
            continue
        tp, txyz, tyaw = scens[0]
        if (not _is_trigger_valid_on_trace(txyz, tyaw, dense_pts)
                or not _verify_scenario_completion_on_trace(town, r.find("scenarios/scenario"), dense_pts, planners)):
            continue
        if _is_overlapping_index(
            town, dense_pts, scens, test_index, args.min_trig_dist_m, args.max_contiguous_overlap_m
        ):
            n_leaked_test += 1
            continue
        if _is_overlapping_index(
            town, dense_pts, scens, accepted_index, args.min_trig_dist_m, args.max_contiguous_overlap_m
        ):
            n_internal_dup += 1
            continue
        candidate_pool.append((copy.deepcopy(r), town, dense_pts, scens))
        skill_counts[tp] += 1
        accepted_index[town]["triggers"].append((tp, txyz))
        accepted_index[town]["polylines"].append(dense_pts)

    print(
        f"[build_routes] Kept {len(candidate_pool)}/{len(val004_routes)} mutually disjoint routes "
        f"from bench2drive_0.0.4_val.xml (rejected {n_leaked_test} test-overlapping, "
        f"{n_internal_dup} internally-overlapping)."
    )

    # 3. Slice from routes_training.xml / routes_validation.xml ONLY for skills missing in 0.0.4_val
    # (`HighwayExit` and `InterurbanAdvancedActorFlow`), verifying trigger + completion + arc length
    missing_skills = sorted(tp for tp in test_skills if skill_counts[tp] == 0)
    long_sources = []
    for p in (args.train_xml, args.val_xml):
        if os.path.exists(p):
            long_sources.extend(ET.parse(p).getroot().findall("route"))

    n_sliced = 0
    for r in long_sources:
        town = r.attrib.get("town", "")
        for s in r.findall("scenarios/scenario"):
            tp = s.attrib.get("type", "")
            if tp not in missing_skills or skill_counts[tp] >= 5:
                continue
            sliced = _slice_official_onlane_route(
                r, s, next_synth_id, planners, max_arc_m=args.max_arc_len_m
            )
            if sliced is None:
                continue
            _, _, s_dense, s_scens = _extract_route_signature(sliced, planners)
            if _arc_length_m(s_dense) > args.max_arc_len_m:
                continue
            if _is_overlapping_index(
                town, s_dense, s_scens, test_index, args.min_trig_dist_m, args.max_contiguous_overlap_m
            ):
                continue
            if _is_overlapping_index(
                town, s_dense, s_scens, accepted_index, args.min_trig_dist_m, args.max_contiguous_overlap_m
            ):
                continue
            next_synth_id += 1
            n_sliced += 1
            candidate_pool.append((sliced, town, s_dense, s_scens))
            skill_counts[tp] += 1
            accepted_index[town]["triggers"].append((tp, s_scens[0][1]))
            accepted_index[town]["polylines"].append(s_dense)

    # 4. Deterministic split of `candidate_pool` into geographically disjoint Dev-20 and RL-Train
    routes_by_skill = defaultdict(list)
    for item in candidate_pool:
        r_elem, town, dense_pts, scens = item
        routes_by_skill[scens[0][0]].append(item)

    dev_items = []
    train_items = []
    dev_per_fam = defaultdict(int)
    # Prioritize covering missing/high-value skills (including HighwayExit & InterurbanAdvancedActorFlow
    # when >=3 disjoint routes exist) and up to 5 skills per family -> up to 20 distinct skills in Dev!
    for tp in sorted(routes_by_skill.keys()):
        ilist = sorted(routes_by_skill[tp], key=lambda x: int(x[0].attrib["id"]))
        fam = assign_skill_family(tp)
        if len(ilist) >= 3 and dev_per_fam[fam] < 5 and len(dev_items) < 20:
            dev_items.append(ilist[0])
            train_items.extend(ilist[1:])
            dev_per_fam[fam] += 1
        else:
            train_items.extend(ilist)

    # Sort train and dev deterministically by (skill_type, int(route_id))
    train_items.sort(key=lambda x: (x[3][0][0], int(x[0].attrib["id"])))
    dev_items.sort(key=lambda x: (x[3][0][0], int(x[0].attrib["id"])))

    train_routes = [x[0] for x in train_items]
    dev_routes = [x[0] for x in dev_items]

    missing = test_skills - {x[3][0][0] for x in train_items}
    if missing or len(dev_items) != 20:
        raise ValueError(f"Refusing incomplete suite. Missing skills={sorted(missing)}, dev={len(dev_items)}")
    # The 0.0.4 source duplicated 35418's bicycle flow in 35623, 100 m
    # away from the actual ego junction. Use the matching official training
    # approach. Keep the original ego route, flow speed and spacing.
    repairs = []
    for r in train_routes:
        if r.get("town") != "Town12" or r.get("id") != "35623":
            continue
        sc = r.find("scenarios/scenario")
        src = sc.find("start_actor_flow")
        if sc.get("type") != "CrossingBicycleFlow" or _xyz(src) != (853.9, 3928.4, 370.5):
            continue
        matches = [s for route in long_sources if route.get("town") == "Town12" and route.get("id") == "14"
                   for s in route.findall("scenarios/scenario[@type='CrossingBicycleFlow']")
                   if _dist2d(_xyz(s.find("trigger_point")), _xyz(sc.find("trigger_point"))) < 10]
        if len(matches) != 1:
            raise ValueError("Town12 route 35623 needs the bicycle flow from routes_training.xml route 14")
        src.attrib.update(matches[0].find("start_actor_flow").attrib)
        sc.remove(sc.find("end_actor_flow"))
        repairs.append({"route_id": "35623", "source": "routes_training.xml/14/CrossingBicycleFlow_4",
                        "field": "start_actor_flow", "remove_stale_end": True})
    env_buckets = partition_routes(train_routes, args.num_envs)

    # 5. Stage the entire suite. Failed audits must not replace a working split.
    dirs, staged = {}, {}
    def destination(path):
        folder = Path(path).resolve().parent
        if folder not in dirs:
            folder.mkdir(exist_ok=True, parents=True)
            dirs[folder] = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=folder)))
        if path in staged:
            raise ValueError(f"Duplicate suite destination {path}")
        staged[path] = dirs[folder] / Path(path).name
        return staged[path]

    def write_xml(path, rows):
        root = ET.Element("routes")
        root.extend(copy.deepcopy(rows))
        ET.indent(root, space="   ")
        ET.ElementTree(root).write(destination(path), encoding="utf-8", xml_declaration=True)

    master_path = f"{args.out_prefix}.xml"
    write_xml(args.dev_out, dev_routes)
    write_xml(master_path, train_routes)
    env_paths = [f"{args.out_prefix}_env{i}.xml" for i in range(args.num_envs)]
    for path, rows in zip(env_paths, env_buckets):
        write_xml(path, rows)

    # 6. Post-write audit: reload written XMLs from disk and re-verify arc length, triggers,
    #    completion geometry, and 0 pairwise overlaps (Train-Test, Dev-Test, Train-Dev, Train-Train)
    reloaded_train = ET.parse(staged[master_path]).getroot().findall("route")
    reloaded_dev = ET.parse(staged[args.dev_out]).getroot().findall("route")

    reloaded_dev_sigs = [_extract_route_signature(r, planners) for r in reloaded_dev]
    reloaded_dev_index = defaultdict(lambda: {"triggers": [], "polylines": []})
    for r, (town, _, dense_pts, scens) in zip(reloaded_dev, reloaded_dev_sigs):
        tp, xyz, yaw = scens[0]
        if (_arc_length_m(dense_pts) > args.max_arc_len_m
                or not _is_trigger_valid_on_trace(xyz, yaw, dense_pts)
                or not _verify_scenario_completion_on_trace(town, r.find("scenarios/scenario"), dense_pts, planners)
                or any(_is_overlapping_index(town, dense_pts, scens, idx,
                                            args.min_trig_dist_m, args.max_contiguous_overlap_m)
                       for idx in (test_index, reloaded_dev_index))):
            raise ValueError(f"Invalid or overlapping dev route {r.attrib['id']} ({tp})")
        reloaded_dev_index[town]["triggers"].append((scens[0][0], scens[0][1]))
        reloaded_dev_index[town]["polylines"].append(dense_pts)

    seen_train_index = defaultdict(lambda: {"triggers": [], "polylines": []})
    train_arcs = []
    train_skills = set()
    for r in reloaded_train:
        rid = r.attrib["id"]
        town, _, dense_pts, scens = _extract_route_signature(r, planners)
        arc_m = _arc_length_m(dense_pts)
        tp, txyz, tyaw = scens[0]
        if (arc_m > args.max_arc_len_m
                or not _is_trigger_valid_on_trace(txyz, tyaw, dense_pts)
                or not _verify_scenario_completion_on_trace(town, r.find("scenarios/scenario"), dense_pts, planners)
                or any(_is_overlapping_index(town, dense_pts, scens, idx,
                                            args.min_trig_dist_m, args.max_contiguous_overlap_m)
                       for idx in (test_index, reloaded_dev_index, seen_train_index))):
            raise ValueError(f"Invalid or overlapping train route {rid} ({tp})")
        seen_train_index[town]["triggers"].append((tp, txyz))
        seen_train_index[town]["polylines"].append(dense_pts)
        train_arcs.append(arc_m)
        train_skills.add(tp)

    dev_skills = {x[3][0][0] for x in reloaded_dev_sigs}
    manifest = {
        "backend": backend_name,
        "opendrive_sha256": map_hashes,
        "test_sha256": _sha256_file(args.test_xml),
        "min_trigger_spacing_m": args.min_trig_dist_m,
        "max_contiguous_overlap_m": args.max_contiguous_overlap_m,
        "trigger_distance_m": 2.0,
        "trigger_yaw_deg": 10.0,
        "partition": "balanced_by_family",
        "scenario_repairs": repairs,
        "corridor_check": "bidirectional",
        "num_envs": args.num_envs,
        "max_arc_len_m": args.max_arc_len_m,
        "train_xml": os.path.relpath(master_path, _REPO),
        "train_sha256": _sha256_file(staged[master_path]),
        "train_route_ids": [r.attrib["id"] for r in reloaded_train],
        "train_num_skills": len(train_skills),
        "train_median_arc_m": round(float(statistics.median(train_arcs)), 1),
        "train_max_arc_m": round(float(max(train_arcs)), 1),
        "dev_xml": os.path.relpath(args.dev_out, _REPO),
        "dev_sha256": _sha256_file(staged[args.dev_out]),
        "dev_route_ids": [r.attrib["id"] for r in reloaded_dev],
        "dev_num_skills": len(dev_skills),
        "dev_skills": sorted(dev_skills),
        "env_xmls": [
            {
                "env_id": i,
                "path": os.path.relpath(p, _REPO),
                "sha256": _sha256_file(staged[p]),
                "num_routes": len(env_buckets[i]),
            }
            for i, p in enumerate(env_paths)
        ],
    }
    master_ids = manifest["train_route_ids"]
    actual_ids = [r.get("id") for p in env_paths for r in ET.parse(staged[p]).iterfind("route")]
    if Counter(actual_ids) != Counter(master_ids) or len(set(actual_ids)) != len(actual_ids):
        raise ValueError("Invalid worker coverage")
    with destination(args.manifest_out).open("w", encoding="utf-8") as mf:
        json.dump(manifest, mf, indent=2)
        mf.write("\n")
    # Install the manifest last. Readers verify hashes before accepting any split.
    for path, tmp in staged.items():
        tmp.replace(path)

    print(
        f"[build_routes] Post-write audit PASSED (backend={backend_name}, 0 Train-Test/Dev-Test/Train-Dev/Train-Train overlaps)! "
        f"Train routes: {len(reloaded_train)} (official-onlane-sliced={n_sliced}), "
        f"skills={len(train_skills)}/{len(test_skills)}, "
        f"median_arc={manifest['train_median_arc_m']}m, max_arc={manifest['train_max_arc_m']}m"
    )
    print(
        f"[build_routes] Geographically isolated Dev routes: {len(reloaded_dev)} "
        f"({len(dev_skills)} skills) -> {args.dev_out}"
    )
    for i, p in enumerate(env_paths):
        env_skills = {
            r.find("scenarios/scenario").attrib["type"]
            for r in env_buckets[i]
            if r.find("scenarios/scenario") is not None
        }
        print(f"[build_routes] Env {i}: {len(env_buckets[i])} routes across {len(env_skills)} skills -> {p}")
    print(f"[build_routes] Wrote route manifest -> {args.manifest_out}")


if __name__ == "__main__":
    main()
