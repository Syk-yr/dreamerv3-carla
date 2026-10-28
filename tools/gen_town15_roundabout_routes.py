#!/usr/bin/env python3
"""Detect every roundabout in Town15 and generate arm-to-arm routes.

Why this exists
---------------
The hand-labelled arm points in `roundabout/Town15/generate_routes.py` cover 11
rings only, and CARLA splits one roundabout into several junctions, so a
per-junction test finds nothing.  This script detects rings geometrically on the
waypoint graph:

  * from a junction waypoint, follow `next()` while the heading keeps turning the
    same way (an exit is a turn of the opposite sign), up to ~340 m;
  * a ring is a walk that comes back within 8 m of its start after at least 20
    steps and accumulates > 270 degrees of same-sign turn;
  * entries = non-ring waypoints whose `next()` enters the ring, exits = ring
    waypoints whose `next()` leaves it; arms are de-duplicated by road/lane.

Every ordered (entry, exit) arm pair becomes a candidate route, built by a
Dijkstra that follows lanes (lane changes allowed at a penalty) and kept only if
it accumulates >= 90 deg of turning and is 50-500 m long.

Output is the Town03 `routes_2.xml` schema, with 1 m spacing, z from the lane
centre and yaw from the tangent.

Usage
    python tools/gen_town15_roundabout_routes.py --port 30020 \
        --out envs/carla_gym/envs/roundabout/Town15/routes_2.xml
"""

import argparse
import heapq
import json
import math
import xml.etree.ElementTree as ET
from xml.dom import minidom

import carla
import numpy as np


def ang(a):
    return (a + 180.0) % 360.0 - 180.0


def ring_from(start, max_steps=170, close_dist=8.0, min_turn=270.0):
    """Follow the lane while it keeps curving the same way; return the cycle."""
    path = [start]
    wp = start
    prev_yaw = start.transform.rotation.yaw
    turn = 0.0
    sign = 0
    for i in range(max_steps):
        cands = wp.next(2.0)
        if not cands:
            return None
        best = None
        for c in cands:
            d = ang(c.transform.rotation.yaw - prev_yaw)
            if sign and d * sign < -5.0:      # opposite sign -> this is an exit
                continue
            score = abs(d)
            if best is None or score < best[0]:
                best = (score, c, d)
        if best is None or best[0] > 70.0:
            return None
        wp, d = best[1], best[2]
        if sign == 0 and abs(d) > 2.0:
            sign = 1 if d > 0 else -1
        turn += d
        prev_yaw = wp.transform.rotation.yaw
        path.append(wp)
        if i > 20 and wp.transform.location.distance(start.transform.location) < close_dist:
            return path if abs(turn) > min_turn else None
    return None


def dedupe_rings(rings, overlap=0.6):
    kept = []
    for ring in rings:
        ids = {w.id for w in ring}
        if any(len(ids & other["ids"]) / max(1, len(ids | other["ids"])) > overlap for other in kept):
            continue
        kept.append({"ids": ids, "path": ring})
    return kept


def merge_rings(rings, dist=22.0):
    """Merge arcs that belong to the same physical ring (centres within `dist`)."""
    clusters = []
    for ring in rings:
        xy = np.array([[w.transform.location.x, w.transform.location.y] for w in ring["path"]])
        c = xy.mean(axis=0)
        for cl in clusters:
            if np.linalg.norm(c - cl["centre"]) < dist:
                cl["paths"].append(ring["path"])
                cl["ids"] |= ring["ids"]
                allc = [np.mean([[w.transform.location.x, w.transform.location.y] for w in p_], axis=0)
                        for p_ in cl["paths"]]
                cl["centre"] = np.mean(allc, axis=0)
                break
        else:
            clusters.append({"centre": c, "paths": [ring["path"]], "ids": set(ring["ids"])})
    return clusters


def ring_arms(ring):
    ids = {w.id for w in ring}
    entries, exits = [], []
    seen_in, seen_out = set(), set()
    for wp in ring:
        for prev in wp.previous(2.0):
            if prev.id in ids:
                continue
            key = (prev.road_id, prev.lane_id)
            if key not in seen_in:
                seen_in.add(key)
                entries.append(prev)
        for nxt in wp.next(2.0):
            if nxt.id in ids:
                continue
            key = (nxt.road_id, nxt.lane_id)
            if key not in seen_out:
                seen_out.add(key)
                exits.append(nxt)
    return entries, exits


def walk(wp, metres, forward=True, step=2.0):
    cur = wp
    for _ in range(max(1, int(round(metres / step)))):
        nxt = cur.next(step) if forward else cur.previous(step)
        if not nxt:
            break
        cur = nxt[0]
    return cur


def neighbours(wp, lane_change_penalty=12.0):
    out = []
    for nxt in wp.next(2.0):
        out.append((nxt, math.hypot(nxt.transform.location.x - wp.transform.location.x,
                                    nxt.transform.location.y - wp.transform.location.y)))
    for lat in (wp.get_left_lane(), wp.get_right_lane()):
        if lat is None or lat.lane_type != carla.LaneType.Driving:
            continue
        if lat.lane_id * wp.lane_id <= 0:
            continue
        if wp.lane_change == carla.LaneChange.NONE:
            continue
        out.append((lat, lane_change_penalty))
    return out


def dijkstra(start, goal, max_expand=300000, max_cost=900.0, tol=3.0, tol_yaw=70.0):
    nodes = {start.id: start}
    best = {start.id: 0.0}
    parent = {start.id: None}
    heap = [(0.0, start.id)]
    reached = None
    expanded = 0
    goal_xy = np.array([goal.transform.location.x, goal.transform.location.y])
    goal_yaw = goal.transform.rotation.yaw
    while heap and expanded < max_expand:
        cost, wid = heapq.heappop(heap)
        if cost > best.get(wid, 1e18) + 1e-9:
            continue
        wp = nodes[wid]
        expanded += 1
        if cost > max_cost:
            break
        xy = np.array([wp.transform.location.x, wp.transform.location.y])
        if np.linalg.norm(xy - goal_xy) < tol and abs(ang(wp.transform.rotation.yaw - goal_yaw)) < tol_yaw:
            reached = wid
            break
        for nxt, step in neighbours(wp):
            nc = cost + step
            if nc < best.get(nxt.id, 1e18):
                best[nxt.id] = nc
                parent[nxt.id] = wid
                nodes[nxt.id] = nxt
                heapq.heappush(heap, (nc, nxt.id))
    if reached is None:
        return None
    path, cur = [], reached
    while cur is not None:
        path.append(nodes[cur])
        cur = parent[cur]
    return path[::-1]


def resample(wps, step=5.0):
    pts = np.array([[w.transform.location.x, w.transform.location.y, w.transform.location.z] for w in wps])
    keep = np.concatenate([[True], np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1) > 1e-6])
    pts = pts[keep]
    if len(pts) < 3:
        return None
    seg = np.linalg.norm(np.diff(pts[:, :2], axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    grid = np.arange(0.0, s[-1], step)
    xy = np.stack([np.interp(grid, s, pts[:, 0]), np.interp(grid, s, pts[:, 1])], axis=1)
    z = np.interp(grid, s, pts[:, 2])
    return xy, z


def build_route(wps):
    out = resample(wps, 5.0)
    if out is None:
        return None, "too_few"
    xy, z = out
    yaw = np.degrees(np.arctan2(np.diff(xy[:, 1]), np.diff(xy[:, 0])))
    if len(yaw) == 0:
        return None, "too_few"
    dyaw = np.abs((np.diff(yaw) + 180.0) % 360.0 - 180.0)
    if len(dyaw) and dyaw.max() > 45.0:
        return None, "yaw_jump"
    if np.abs(np.diff(z)).max() > 1.0:
        return None, "z_jump"
    yaw = np.concatenate([yaw, yaw[-1:]])
    return [(float(x), float(y), float(zz), float(a)) for (x, y), zz, a in zip(xy, z, yaw)], "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=30020)
    ap.add_argument("--out", default="envs/carla_gym/envs/roundabout/Town15/routes_2.xml")
    ap.add_argument("--approach", type=float, default=60.0)
    ap.add_argument("--min-turn", type=float, default=90.0)
    ap.add_argument("--min-length", type=float, default=50.0)
    ap.add_argument("--max-length", type=float, default=500.0)
    ap.add_argument("--rings-json", default="")
    args = ap.parse_args()

    client = carla.Client(args.host, args.port)
    client.set_timeout(120.0)
    carla_map = client.load_world("Town15").get_map()
    waypoints = carla_map.generate_waypoints(2.0)
    print(f"waypoints={len(waypoints)}")

    found, visited = [], set()
    for wp in waypoints:
        if not wp.is_junction or wp.id in visited:
            continue
        ring = ring_from(wp)
        if ring is None:
            continue
        found.append(ring)
        visited.update(w.id for w in ring)
    rings = merge_rings(dedupe_rings(found))
    print(f"raw rings={len(found)}  merged clusters={len(rings)}")

    rings_info, routes, rejected = [], [], {}
    for idx, cluster in enumerate(rings):
        path = [w for p_ in cluster["paths"] for w in p_]
        centre = np.asarray(cluster["centre"], dtype=np.float64)
        radius = float(np.mean([np.linalg.norm(
            np.array([[w.transform.location.x, w.transform.location.y] for w in p_]) - centre,
            axis=1).mean() for p_ in cluster["paths"]]))
        entries, exits = ring_arms(path)
        if len(entries) < 2 or len(exits) < 2:
            rejected["<2 arms"] = rejected.get("<2 arms", 0) + 1
            continue
        rings_info.append({"id": idx, "centre": centre.tolist(), "radius": radius,
                           "entries": len(entries), "exits": len(exits)})
        built = 0
        for e_in in entries:
            for e_out in exits:
                if e_in.road_id == e_out.road_id and e_in.lane_id == e_out.lane_id:
                    continue
                s = walk(e_in, args.approach, forward=False)
                e = walk(e_out, args.approach, forward=True)
                route = dijkstra(s, e)
                if route is None or len(route) < 20:
                    rejected["no path"] = rejected.get("no path", 0) + 1
                    continue
                p = np.array([[w.transform.location.x, w.transform.location.y] for w in route])
                d = np.diff(p, axis=0)
                steps = np.linalg.norm(d, axis=1)
                keep = steps > 1e-6
                yaw = np.arctan2(d[keep, 1], d[keep, 0])
                turn = float(np.degrees(np.abs((np.diff(yaw) + np.pi) % (2 * np.pi) - np.pi).sum()))
                length = float(steps.sum())
                if turn < args.min_turn:
                    rejected["not_around_ring"] = rejected.get("not_around_ring", 0) + 1
                    continue
                if not (args.min_length <= length <= args.max_length):
                    rejected["bad length"] = rejected.get("bad length", 0) + 1
                    continue
                pts, why = build_route(route)
                if pts is None:
                    rejected[why] = rejected.get(why, 0) + 1
                    continue
                routes.append({"ring": idx, "pts": pts, "length": length,
                               "radius": radius, "centre": centre.tolist()})
                built += 1
        print(f"ring {idx}: centre=({centre[0]:.0f},{centre[1]:.0f}) r={radius:.0f} "
              f"entries={len(entries)} exits={len(exits)} routes={built}")

    print(f"\nrings: {len(rings_info)}  routes: {len(routes)}  rejected: {rejected}")
    if not routes:
        raise SystemExit("no routes")
    if args.rings_json:
        with open(args.rings_json, "w") as fh:
            json.dump({"rings": rings_info, "routes": len(routes)}, fh, indent=2)

    root = ET.Element("routes")
    for rid, route in enumerate(routes):
        r = ET.SubElement(root, "route", id=str(rid))
        ev = ET.SubElement(r, "ego_vehicle", id="hero")
        for x, y, z, yaw in route["pts"]:
            ET.SubElement(ev, "waypoint", x=f"{x:.4f}", y=f"{y:.4f}", z=f"{z:.2f}",
                          yaw=f"{yaw:.4f}", pitch="0.0", roll="0.0")
    xml = minidom.parseString(ET.tostring(root, "unicode")).toprettyxml(indent="  ")
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(xml)
    lens = np.array([r["length"] for r in routes])
    radii = np.array([r["radius"] for r in routes])
    print(f"written {args.out}: {len(routes)} routes, length {lens.min():.0f}/{lens.mean():.0f}/{lens.max():.0f} m")
    print("radius:", np.round(np.percentile(radii, [0, 50, 100]), 1).tolist())


if __name__ == "__main__":
    main()
