"""PDM-inspired candidate scoring from current CARLA map and actor state.

Actor forecasts are constant velocity and polygons are CARLA approximations;
scores are not nuPlan PDM scores. All inputs are in ego rear-axle coordinates.
"""
import numpy as np


class ScoringError(ValueError):
    """No candidate met the scoring hard constraints."""
    def __init__(self, diagnostics):
        self.diagnostics = diagnostics
        super().__init__(f"No candidate satisfies the scoring hard constraints: {diagnostics}")


def _inside(points, polygon):
    polygon = np.asarray(polygon, dtype=float)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3 or not np.isfinite(polygon).all():
        raise ValueError('invalid drivable polygon')
    x, y = points[..., 0], points[..., 1]
    inside = np.zeros(x.shape, bool)
    for a, b in zip(polygon, np.roll(polygon, 1, axis=0)):
        inside ^= ((a[1] > y) != (b[1] > y)) & (x < (b[0]-a[0]) * (y-a[1]) / (b[1]-a[1] + 1e-20) + a[0])
    return inside


def _boxes_intersect(a, ayaw, al, aw, b, byaw, bl, bw):
    au = np.stack((np.cos(ayaw), np.sin(ayaw)), axis=-1)
    av = np.stack((-au[..., 1], au[..., 0]), axis=-1)
    bu = np.array([np.cos(byaw), np.sin(byaw)])
    bv = np.array([-bu[1], bu[0]])
    d = b - a
    result = np.ones(ayaw.shape, dtype=bool)
    for axis in (au, av, bu, bv):
        dot = lambda x, y: np.sum(x * y, axis=-1)
        result &= np.abs(dot(d, axis)) <= (al/2*np.abs(dot(au, axis)) + aw/2*np.abs(dot(av, axis)) + bl/2*np.abs(dot(bu, axis)) + bw/2*np.abs(dot(bv, axis)))
    return result


def score_candidates(trajectories, route_xy, drivable_polygons, actors, ego_geometry, dt=0.1, speed_limit=None):
    """Return (best index, diagnostics). Actors contain xy, velocity, yaw, length, width."""
    p = np.asarray(trajectories, dtype=float)
    route = np.asarray(route_xy, dtype=float)
    if p.ndim != 3 or p.shape[-1] != 4 or p.shape[1] < 3 or not np.isfinite(p).all():
        raise ValueError('trajectories must be finite [M,T,4]')
    if route.ndim != 2 or route.shape[1] != 2 or len(route) < 2 or not np.isfinite(route).all():
        raise ValueError('route must be finite [N,2]')
    if len(drivable_polygons) == 0 or not np.isfinite(dt) or dt <= 0:
        raise ValueError('drivable polygons and positive dt required')
    length, width = float(ego_geometry['length']), float(ego_geometry['width'])
    offset = float(ego_geometry['center_from_rear'])
    if not np.isfinite([length, width, offset]).all() or length <= 0 or width <= 0:
        raise ValueError('invalid ego geometry')
    xy, yaw = p[..., :2], np.arctan2(p[..., 3], p[..., 2])
    u = np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)
    v = np.stack((-u[..., 1], u[..., 0]), axis=-1)
    center = xy + offset*u
    corners = np.stack([center + sx*length/2*u + sy*width/2*v for sx,sy in ((1,1),(1,-1),(-1,1),(-1,-1))], axis=-2)
    coverage = np.zeros(corners.shape[:-1], dtype=bool)
    for polygon in drivable_polygons:
        coverage |= _inside(corners, polygon)
    drivable = coverage.all(axis=(1, 2)).astype(float)
    delta = np.diff(route, axis=0)
    lens = np.linalg.norm(delta, axis=-1)
    valid = lens > 1e-6
    starts, delta, lens = route[:-1][valid], delta[valid], lens[valid]
    if not len(lens):
        raise ValueError('route has no nonzero segment')
    rel = xy[:, :, None, :] - starts
    frac = np.clip(np.sum(rel*delta, axis=-1)/(lens*lens), 0, 1)
    distance = np.linalg.norm(rel-frac[..., None]*delta, axis=-1)
    nearest = distance.argmin(axis=-1)
    along = np.r_[0., np.cumsum(lens[:-1])][nearest] + np.take_along_axis(frac, nearest[..., None], axis=-1)[..., 0]*lens[nearest]
    progress = np.maximum(0, along[:, -1] - along[:, 0])
    direction = np.arctan2(delta[nearest, 1], delta[nearest, 0])
    direction_ok = (np.abs(np.arctan2(np.sin(yaw-direction), np.cos(yaw-direction))) < np.pi/2).all(axis=1).astype(float)
    speed = np.linalg.norm(np.diff(np.concatenate((np.zeros_like(xy[:, :1]), xy), axis=1), axis=1), axis=-1)/dt
    acceleration = np.diff(speed, axis=1)/dt
    jerk = np.diff(acceleration, axis=1)/dt
    comfortable = ((np.abs(acceleration) <= 4.0).all(axis=1) & (np.abs(jerk) <= 8.37).all(axis=1)).astype(float)
    if speed_limit is not None and (not np.isfinite(speed_limit) or speed_limit <= 0):
        raise ValueError('invalid speed limit')
    overspeed = np.ones(len(p)) if speed_limit is None else (speed.max(axis=1) <= float(speed_limit) + 2).astype(float)
    collision = np.zeros(p.shape[:2], bool)
    ttc = np.ones(len(p))
    times = (np.arange(p.shape[1])+1)*dt
    for actor in actors:
        axy = np.asarray(actor['xy'], dtype=float)
        velocity = np.asarray(actor['velocity'], dtype=float)
        if axy.shape != (2,) or velocity.shape != (2,) or not np.isfinite(np.r_[axy, velocity, actor['yaw'], actor['length'], actor['width']]).all() or actor['length'] <= 0 or actor['width'] <= 0:
            raise ValueError('invalid actor state')
        pred = axy + times[:, None]*velocity
        collision |= _boxes_intersect(center, yaw, length, width, pred, actor['yaw'], actor['length'], actor['width'])
        future = pred + velocity
        ttc *= (~_boxes_intersect(center + u*speed[..., None], yaw, length, width, future, actor['yaw'], actor['length'], actor['width']).any(axis=1)).astype(float)
    no_collision = (~collision.any(axis=1)).astype(float)
    mult = no_collision * direction_ok #  * drivable # * overspeed
    if not np.any(mult):
        raise ScoringError({'no_collision': no_collision.tolist(), 'drivable': drivable.tolist(),
                            'direction': direction_ok.tolist(), 'not_overspeed': overspeed.tolist()})
    weighted_progress = progress * mult
    norm_progress = weighted_progress / weighted_progress.max() if weighted_progress.max() > .1 else (mult != 0).astype(float)
    total = mult * (5*norm_progress + 5*ttc + 2*comfortable)/12
    best = int(np.argmax(total))
    return best, {'score': total.tolist(), 'no_collision': no_collision.tolist(), 'drivable': drivable.tolist(),
                  'direction': direction_ok.tolist(), 'not_overspeed': overspeed.tolist(), 'progress_m': progress.tolist(),
                  'normalized_progress': norm_progress.tolist(), 'ttc': ttc.tolist(), 'comfortable': comfortable.tolist(),
                  'selected_index': best, 'approximation': 'CARLA polygons and constant-velocity actors; not official PDM'}
