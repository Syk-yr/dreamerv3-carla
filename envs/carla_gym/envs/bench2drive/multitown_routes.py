"""Build independent HR training windows from original HR and LEAD data routes.

python -m envs.carla_gym.envs.bench2drive.multitown_routes --carla-root <CARLA> --lead-root <lead>
Use LEAD ec2e2533df2c53d5cf5fd72fae6563e886529577. No simulator is started.
"""
import argparse
import copy
import csv
import hashlib
import random
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import carla
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree

from envs.carla_gym.envs.bench2drive.catalog import SCENARIO_FAMILIES
from envs.carla_gym.envs.bench2drive.short_routes import (
    DATA, GlobalRoutePlanner, angle, coord, remove_retraced_lane_prefix,
)

ROUTES = DATA.parent.parent / 'v2_routes'
TOWNS = ('Town12', 'Town13', 'Town15', 'Town03')


def xyz(pt):
    return [float(pt.get(k, 0)) for k in 'xyz']


def points(r):
    return np.asarray([xyz(pt) for pt in r.findall('waypoints/position')])


def exclusion(town):
    # Reference data is used only for rejecting overlaps. Interpolate to <=1 m.
    roads, triggers = [], []
    for path in (DATA / 'bench2drive_0.0.4_val.xml', ROUTES / 'eval.xml', ROUTES / 'probe.xml'):
        for r in ET.parse(path).findall(f'route[@town="{town}"]'):
            pts = points(r)
            for a, b in zip(pts, pts[1:]):
                roads.extend(np.linspace(a, b, int(np.ceil(np.linalg.norm(b-a))) + 1))
            triggers.extend(xyz(t) for t in r.findall('scenarios/scenario/trigger_point'))
    return cKDTree(roads), cKDTree(triggers)


def trace(planner, pts):
    if np.max(np.linalg.norm(np.diff(pts, axis=0), axis=1)) <= 5:
        return pts
    path = []
    for a, b in zip(pts, pts[1:]):
        seg = planner.trace_route(carla.Location(*a), carla.Location(*b))
        path.extend(remove_retraced_lane_prefix(path, seg))
    return np.asarray([[p.x, p.y, p.z] for p in (wp.transform.location for wp, _ in path)])


def window(road_map, planner, blocked, route, event):
    pts = points(route)
    if len(pts) < 2:
        return
    try:
        pts = trace(planner, pts)
    except (nx.NetworkXException, KeyError, IndexError, TypeError):
        return
    if len(pts) < 2:
        return
    pts = pts[np.r_[True, np.linalg.norm(np.diff(pts, axis=0), axis=1) > .35]]
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if event is None:
        i = len(pts) // 2
    else:
        tp = event.find('trigger_point')
        if tp is None:
            return
        dist = np.linalg.norm(pts - xyz(tp), axis=1)
        i = int(dist.argmin())
        if dist[i] > 6:
            return
    # Keep the actual interaction anchor, including routes which start at the trigger.
    lo, hi = np.searchsorted(s, [s[i] - 84., s[i] + 155.])
    pts, s, i = pts[lo:hi], s[lo:hi]-s[lo], i-lo
    if len(pts) < 16 or s[-1] < 50. or s[-1]-s[i] < 30.:
        return
    ds = np.diff(s)
    delta = np.diff(pts[:, :2], axis=0)
    yaw = np.degrees(np.arctan2(delta[:, 1], delta[:, 0]))
    if ds.max() > 5. or np.max(abs(angle(np.diff(yaw)))) > 35:
        return
    roads, anchors = blocked
    if anchors.query(pts[i])[0] < 20.:
        return
    # Reject any shared 15 m corridor, including a shorter clip of a held-out route.
    near = roads.query(pts)[0] < 2.5
    if np.max(s - np.maximum.accumulate(np.where(near, 0., s))) >= 15.:
        return
    for j, pt in enumerate(pts):
        wp = road_map.get_waypoint(carla.Location(*pt))
        if not wp or (j == 0 and wp.is_junction):
            return
        if j == 0 and event is not None and event.get('type') == 'ParkingExit':
            side = event.find('direction')
            left = side is not None and side.get('value') == 'left'
            bay = wp.get_left_lane() if left else wp.get_right_lane()
            if not bay or bay.lane_type not in (carla.LaneType.Parking, carla.LaneType.Shoulder):
                return
            if not 2.3 <= bay.transform.location.distance(wp.transform.location) <= 4.9:
                return
        tf = wp.transform
        if tf.location.distance(carla.Location(*pt)) > 2.5 or abs(angle(tf.rotation.yaw-yaw[min(j,len(yaw)-1)])) > 38:
            return
    return pts, i, float(s[-1]), float(yaw[min(i, len(yaw)-1)])


def generate(town, paths, maps, out, manifest):
    xodr = Path('OpenDrive', town + '.xodr')
    file = maps / town / xodr
    road_map = carla.Map(town, (file if file.exists() else maps / xodr).read_text(encoding='utf8'))
    planner = GlobalRoutePlanner(road_map, resolution=2.)
    blocked = exclusion(town)
    xml = ET.Element('routes')
    counts, seen = Counter(), set()
    # Preserve HR's existing training examples wherever disjoint from evaluation.
    if town == 'Town12':
        paths = [('HR/train.xml', r) for r in ET.parse(ROUTES / 'train.xml').findall('route')] + paths
    for source, route in paths:
        event = route.find('scenarios/scenario')
        kind = event.get('type') if event is not None else 'LaneFollow'
        if kind not in SCENARIO_FAMILIES or counts[kind] >= 40:
            continue
        result = window(road_map, planner, blocked, route, event)
        if result is None:
            continue
        pts, idx, length, yaw = result
        key = hashlib.sha256(pts.round(3).astype('<f8').tobytes()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        # Some expert splits have no plain drives. Reserve a few trajectories
        # solely for warmup, without reusing them as interaction examples.
        if town != 'Town12' and counts['LaneFollow'] < 6:
            event, kind = None, 'LaneFollow'
        if kind == 'LaneFollow' and counts[kind] >= (40 if town == 'Town12' else 8):
            continue
        rid = len(manifest)
        item = ET.SubElement(xml, 'route', id=str(rid), town=town)
        if route.find('weathers') is not None:
            item.append(copy.deepcopy(route.find('weathers')))
        waypoints = ET.SubElement(item, 'waypoints')
        for pt in pts:
            ET.SubElement(waypoints, 'position', **coord(pt))
        events = ET.SubElement(item, 'scenarios')
        if event is None:
            item.set('hr_plain', 'true')
        else:
            scene = copy.deepcopy(event)
            scene.set('name', f'{kind}_{rid}')
            scene.find('trigger_point').attrib.update(**coord(pts[idx]), yaw=f'{yaw:.3f}')
            events.append(scene)
        counts[kind] += 1
        manifest.append(dict(route_id=rid, town=town, scenario=kind, source=source,
                             source_id=route.get('id'), length_m=round(length, 2), geometry_sha256=key))
    if not counts['LaneFollow'] or len(counts) < 2:
        raise ValueError(f'Insufficient usable training routes in {town}: {counts}')
    ET.indent(xml)
    ET.ElementTree(xml).write(out / (town + '.xml'), encoding='utf8', xml_declaration=True)
    print(town, len(xml), 'routes', len(counts), 'types', counts, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--carla-root', required=True, type=Path)
    parser.add_argument('--lead-root', required=True, type=Path)
    parser.add_argument('--out', type=Path, default=ROUTES / 'multitown')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = args.lead_root / 'src/lead/routes/data_routes'
    paths = defaultdict(list)
    for folder in ('lead', '50x38_Town12', '50x36_Town13', 'leaderboard1'):
        for path in sorted((data / folder).rglob('*.xml')):
            for route in ET.parse(path).findall('route'):
                if route.get('town') in TOWNS:
                    paths[route.get('town')].append((path.relative_to(data).as_posix(), route))
    manifest = []
    for town in TOWNS:
        random.Random(1002).shuffle(paths[town])
        generate(town, paths[town], args.carla_root / 'CarlaUE4/Content/Carla/Maps', args.out, manifest)
    with (args.out / 'sources.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest[0]))
        writer.writeheader()
        writer.writerows(manifest)
    (args.out / 'LEAD-LICENSE').write_bytes((args.lead_root / 'LICENSE').read_bytes())


if __name__ == '__main__':
    main()
