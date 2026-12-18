"""Build a reproducible HR split from the bundled v2 routes, not the unpublished CornerCaseRepo.

Run from the HR root with python -m envs.carla_gym.envs.bench2drive.short_routes
--carla-root <CARLA_0.9.15>. No server or web access is needed.
"""
import argparse
import copy
import csv
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET

import carla
import numpy as np

from envs.carla_gym.core.task_actor.common.navigation.global_route_planner import GlobalRoutePlanner
from envs.carla_gym.core.task_actor.common.navigation.map_utils import remove_retraced_lane_prefix

DATA = Path(__file__).resolve().parent / 'data'
# The names follow the existing CARLA XML (e.g. HardBreakRoute = HardBrake).
TYPES = """ControlLoss ParkingExit ParkingCutIn StaticCutIn ParkedObstacle
ParkedObstacleTwoWays ConstructionObstacle ConstructionObstacleTwoWays Accident
AccidentTwoWays HazardAtSideLane HazardAtSideLaneTwoWays VehicleOpensDoorTwoWays
DynamicObjectCrossing ParkingCrossingPedestrian HardBreakRoute YieldToEmergencyVehicle
InvadingTurn PedestrianCrossing VehicleTurningRoutePedestrian VehicleTurningRoute
BlockedIntersection SignalizedJunctionLeftTurn SignalizedJunctionLeftTurnEnterFlow
NonSignalizedJunctionLeftTurn NonSignalizedJunctionLeftTurnEnterFlow SignalizedJunctionRightTurn
NonSignalizedJunctionRightTurn EnterActorFlow HighwayExit MergerIntoSlowTraffic
MergerIntoSlowTrafficV2 InterurbanActorFlow InterurbanAdvancedActorFlow HighwayCutIn
CrossingBicycleFlow OppositeVehicleRunningRedLight OppositeVehicleTakingPriority VanillaTurn""".split()


def trace_map(root, town, routes):
    xodr = root / 'CarlaUE4/Content/Carla/Maps' / town / 'OpenDrive' / (town + '.xodr')
    road_map = carla.Map(town, xodr.read_text(encoding='utf-8'))
    planner = GlobalRoutePlanner(road_map, resolution=2.0)
    traces = {}
    for route in routes:
        key = tuple(tuple(float(pt.get(k)) for k in 'xyz') for pt in route.findall('waypoints/position'))
        if key in traces:
            traces[key][1].append(route)
            continue
        trace = []
        for origin, dest in zip(key, key[1:]):
            segment = planner.trace_route(carla.Location(*origin), carla.Location(*dest))
            trace.extend(remove_retraced_lane_prefix(trace, segment))
        points = []
        for wp, option in trace:
            tf = wp.transform
            pt = tf.location
            points.append((pt.x, pt.y, pt.z, tf.rotation.yaw, wp.is_junction, option.value))
        a = np.asarray(points)
        a = a[np.r_[True, np.linalg.norm(np.diff(a[:, :3], axis=0), axis=1) > 0.3]]
        traces[key] = (a, [route])
    return list(traces.values())


def angle(degrees):
    return (degrees + 180) % 360 - 180


def collect(traces):
    """Prefer distinct source anchors. Enrich only the missing turn/flow categories."""
    pools = defaultdict(list)
    for j, (a, routes) in enumerate(traces):
        for event in routes[0].findall('scenarios/scenario'):
            kind = event.get('type')
            if kind not in TYPES:
                continue
            trigger = event.find('trigger_point')
            xyz = [float(trigger.get(k)) for k in 'xyz']
            dist = np.linalg.norm(a[:, :3] - xyz, axis=1)
            delta = np.abs(angle(a[:, 3] - float(trigger.get('yaw', 0))))
            i = int(np.argmin(dist + 0.05 * delta))
            if dist[i] > 6 or delta[i] > 60:
                continue
            pools[kind].append((j, i, event))
            if kind in ('SignalizedJunctionLeftTurn', 'NonSignalizedJunctionLeftTurn'):
                pools[kind + 'EnterFlow'].append((j, i, event))
        # Extra lane following and vanilla turns come from actual road geometry.
        for i in range(28, len(a) - 38, 6):
            section = a[i-24:i+35]
            heading = angle(section[:, 3] - section[0, 3])
            if not section[:, 4].any() and max(abs(heading)) < 12:
                pools['LaneFollow'].append((j, i, None))
            if a[i, 4] and not a[i-7, 4] and 40 < abs(heading[-1]) < 108:
                if np.abs(np.diff(heading)).sum() < 125:
                    pools['VanillaTurn'].append((j, i, None))
    if not pools['CrossingBicycleFlow']:
        # The validation XML has no bicycle flows. Use junctions with an existing
        # crossing, and mark them as generated bicycle interactions in the manifest.
        pools['CrossingBicycleFlow'] = list(pools['PedestrianCrossing'])
    return pools


def short_window(a, i, kind, rng):
    if kind in ('LaneFollow', 'VanillaTurn'):
        approach = rng.uniform(31, 46)
        after = rng.uniform(46, 68)
    else:
        approach = rng.uniform(36, 80)
        after = rng.uniform(94, 145)
    ds = np.linalg.norm(np.diff(a[:, :3], axis=0), axis=1)
    s = np.r_[0., np.cumsum(ds)]
    lo = max(0, np.searchsorted(s, s[i] - approach))
    hi = np.searchsorted(s, s[i] + after, side='right')
    if kind == 'ParkingExit':
        lo = 0
    if a[lo, 4] or hi - lo < 28 or s[hi-1] - s[i] < 40:
        return None
    if kind not in ('ParkingExit', 'LaneFollow', 'VanillaTurn') and s[i] - s[lo] < 26:
        return None
    if kind == 'YieldToEmergencyVehicle' and s[i] - s[lo] < 45:
        return None
    pts = a[lo:hi]
    diff = np.diff(pts[:, :3], axis=0)
    yaw = np.degrees(np.arctan2(diff[:, 1], diff[:, 0]))
    # CARLA advances five 2m samples on a lane change. Keep the two real
    # lane-centre points in those cases, never bridge a disconnected road.
    changes = np.isin(pts[:, 5], [5, 6])
    max_gap = np.where(changes[1:] | changes[:-1], 14., 5.)
    if np.any(ds[lo:hi-1] > max_gap) or np.max(abs(angle(yaw - pts[:-1, 3]))) > 32:
        return None
    if np.max(np.abs(angle(np.diff(yaw)))) > 32 or min(ds[lo:hi-1]) < 0.25:
        return None
    if kind == 'VanillaTurn' and abs(angle(pts[-1, 3] - pts[0, 3])) < 35:
        return None
    return int(lo), int(hi), float(s[hi-1] - s[lo]), float(s[i] - s[lo])


def select(traces, pools, kind, count, rng, seen):
    pool = list(pools[kind])
    if not pool:
        raise ValueError(f'No anchor for {kind}')
    chosen = []
    for cycle in range(180):
        rng.shuffle(pool)
        for j, i, event in pool:
            a, sources = traces[j]
            bounds = short_window(a, i, kind, rng)
            if bounds is None:
                continue
            lo, hi, length, approach = bounds
            pts = a[lo:hi]
            key = hashlib.sha256(pts[:, :3].round(3).astype('<f8').tobytes()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            source = sources[int(rng.integers(len(sources)))]
            chosen.append((source, pts, event, i-lo, length, approach, key))
            if len(chosen) == count:
                return chosen
    raise ValueError(f'{kind}: could only generate {len(chosen)}/{count} distinct valid windows')


def coord(pt):
    return {k: f'{x:.4f}' for k, x in zip('xyz', pt)}


def make_split(root, out, train, seed):
    town = 'Town12' if train else 'Town13'
    source_file = 'routes_training.xml' if train else 'routes_validation.xml'
    routes = ET.parse(DATA / source_file).getroot().findall('route')
    assert {r.get('town') for r in routes} == {town}
    traces = trace_map(root, town, routes)
    pools = collect(traces)
    rng = np.random.default_rng(seed)
    seen = set()
    subsets = [('train', TYPES + ['LaneFollow'], 40)] if train else [
        ('eval', TYPES, 10), ('probe', ['LaneFollow', 'VanillaTurn'], 6)]
    for subset, kinds, n in subsets:
        xml = ET.Element('routes')
        manifest = []
        for kind in kinds:
            selected = select(traces, pools, kind, n, rng, seen)
            for source, pts, event, idx, length, approach, key in selected:
                rid = len(manifest)
                route = ET.SubElement(xml, 'route', id=str(rid), town=town)
                weather = source.find('weathers')
                if weather is not None:
                    route.append(copy.deepcopy(weather))
                waypoints = ET.SubElement(route, 'waypoints')
                for point in pts:
                    ET.SubElement(waypoints, 'position', **coord(point))
                events = ET.SubElement(route, 'scenarios')
                if kind == 'LaneFollow':
                    route.set('hr_plain', 'true')
                else:
                    elem = ET.SubElement(events, 'scenario', type=kind, name=f'{kind}_{rid}')
                    ET.SubElement(elem, 'trigger_point', **coord(pts[idx]), yaw=f'{pts[idx, 3]:.3f}')
                    if event is not None and event.get('type') == kind:
                        for child in event:
                            if child.tag != 'trigger_point':
                                elem.append(copy.deepcopy(child))
                original = event.get('type') if event is not None else ''
                manifest.append(dict(route_id=rid, town=town, scenario=kind, source=source_file,
                                     source_id=source.get('id'), source_type=original,
                                     source_event=event.get('name') if event is not None else '',
                                     origin='xml' if kind == original else 'generated',
                                     anchor_x=round(pts[idx, 0], 2), anchor_y=round(pts[idx, 1], 2),
                                     length_m=round(length, 3), approach_m=round(approach, 3),
                                     geometry_sha256=key))
        assert Counter(r['scenario'] for r in manifest) == {k: n for k in kinds}
        assert all(0 < r['length_m'] < 300 for r in manifest)
        ET.indent(xml)
        ET.ElementTree(xml).write(out / (subset + '.xml'), encoding='utf-8', xml_declaration=True)
        with (out / (subset + '.csv')).open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(manifest[0]))
            writer.writeheader()
            writer.writerows(manifest)
        print(subset, len(manifest), 'windows', Counter(r['origin'] for r in manifest),
              'distinct anchors', len({(r['anchor_x'], r['anchor_y']) for r in manifest}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--carla-root', required=True, type=Path)
    parser.add_argument('--out', type=Path, default=Path('outputs/v2_routes'))
    parser.add_argument('--seed', default=1002, type=int)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for training in (True, False):
        make_split(args.carla_root, args.out, training, args.seed + int(not training))
