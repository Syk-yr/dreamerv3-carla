"""Match dense roundabout XML points to continuous CARLA lane topology."""
import math
import numpy as np
import carla
from envs.carla_gym.core.task_actor.common.navigation.map_utils import RoadOption


def _angle(a, b):
    return abs((a - b + 180.0) % 360.0 - 180.0)


class DenseRouteNoMatch(ValueError):
    pass


def _project_dense_route(carla_map, transforms, geometric_fallback=False):
    """Map dense XML route by bounded forward topology search; fail on uncertainty."""
    if not 2 <= len(transforms) <= 512:
        raise ValueError('Dense XML route must contain 2 to 512 points')
    for a, b in zip(transforms, transforms[1:]):
        gap = a.location.distance(b.location)
        if not math.isfinite(gap) or gap < 0.1 or gap > 6.0:
            raise ValueError('Dense XML route contains duplicate, invalid or sparse points')
    first = carla_map.get_waypoint(transforms[0].location, project_to_road=True, lane_type=carla.LaneType.Driving)
    if (first is None or first.lane_type != carla.LaneType.Driving or first.lane_width <= 0 or
        first.transform.location.distance(transforms[0].location) > 0.75 or
        _angle(first.transform.rotation.yaw, transforms[0].rotation.yaw) > 30):
        raise ValueError('Dense XML route start does not match a driving lane')
    # Nodes retain predecessors to keep memory linear in route length.
    beam = [(0.0, first, None)]
    for index, target in enumerate(transforms[1:], 1):
        candidates = {}
        for state in beam:
            cost, waypoint, _ = state
            distance = waypoint.transform.location.distance(target.location)
            if distance > 7.0:
                continue
            for j in range(-8, 9):
                step = max(0.2, distance + j * 0.25)
                for nxt in waypoint.next(step):
                    gap = nxt.transform.location.distance(target.location)
                    # Some authored XML yaws interpolate through 360 degrees.
                    # A fallback may use each segment's forward tangent, but
                    # still follows only CARLA's actual successor graph.
                    if geometric_fallback:
                        prev = transforms[index - 1].location
                        yaw = math.degrees(math.atan2(target.location.y - prev.y,
                                                      target.location.x - prev.x))
                        max_gap = nxt.lane_width * 0.5
                    else:
                        yaw, max_gap = target.rotation.yaw, 0.75
                    error = _angle(nxt.transform.rotation.yaw, yaw)
                    if (gap > max_gap or error > 30 or nxt.lane_type != carla.LaneType.Driving or
                        nxt.lane_width <= 0 or not np.isfinite([gap, error, nxt.lane_width]).all()):
                        continue
                    key = (nxt.road_id, nxt.section_id, nxt.lane_id, round(nxt.s * 4))
                    score = cost + gap + error * 0.01
                    if key not in candidates or score < candidates[key][0]:
                        candidates[key] = (score, nxt, state)
        beam = sorted(candidates.values(), key=lambda x: x[0])[:16]
        if not beam:
            raise DenseRouteNoMatch(f'Dense XML route has no forward driving-lane match at point {index}')
    def unpack(node):
        result=[]
        while node is not None:
            result.append(node[1])
            node=node[2]
        return result[::-1]
    best=unpack(beam[0])
    # Similar-scoring alternatives on materially different surfaces are not
    # resolved by the supplied XML; reject rather than inventing a branch.
    for alternative in beam[1:]:
        if alternative[0] - beam[0][0] > 0.05:
            break
        other=unpack(alternative)
        if any(a.transform.location.distance(b.transform.location) > 0.5 for a,b in zip(best, other)):
            raise ValueError('Dense XML route has ambiguous forward lane matches')
    return [(waypoint, RoadOption.LANEFOLLOW) for waypoint in best]


def project_dense_route(carla_map, transforms):
    """Prefer recorded-yaw matches; retry unmatched geometry along lane successors.

    The retry uses the XML segment tangent and allows points within the
    matched driving lane's half-width. Returned points are lane-center
    projections, so they do not preserve the XML's lateral trajectory.
    Ambiguous, reverse, sparse and non-connected matches remain errors.
    """
    try:
        return _project_dense_route(carla_map, transforms)
    except DenseRouteNoMatch:
        return _project_dense_route(carla_map, transforms, geometric_fallback=True)
