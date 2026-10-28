"""All internal positions use x-forward/y-left, meters and radians."""
from dataclasses import dataclass
import math
import numpy as np


def wrap_angle(angle):
    return (np.asarray(angle) + np.pi) % (2 * np.pi) - np.pi


def carla_xyz(location):
    return np.array([location.x, -location.y, location.z], dtype=np.float64)


def road_level_mask(points, pose, max_height_difference, route_points=None):
    """Keep the current road level and connected slopes, excluding other decks."""
    from scipy.spatial import cKDTree
    points = np.asarray(points, dtype=float).reshape(-1, 3)
    keep = np.abs(points[:, 2]-pose.z) <= max_height_difference
    if route_points is not None and len(route_points):
        route_points = np.asarray(route_points)
        distance, nearest = cKDTree(route_points[:, :2]).query(points[:, :2])
        keep |= (distance <= 15) & (np.abs(points[:, 2]-route_points[nearest, 2]) <= max_height_difference)
    return keep


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float
    z: float = 0.0

    @property
    def xy(self):
        return np.array([self.x, self.y], dtype=np.float64)

    @property
    def rotation(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return np.array([[c, -s], [s, c]])

    def points_to_local(self, xy):
        return (np.asarray(xy) - self.xy) @ self.rotation

    def vectors_to_local(self, xy):
        return np.asarray(xy) @ self.rotation

    def points_to_world(self, xy):
        return np.asarray(xy) @ self.rotation.T + self.xy

    @classmethod
    def from_carla(cls, transform, rear_axle_offset=0.0):
        xyz = carla_xyz(transform.location)
        yaw = -math.radians(transform.rotation.yaw)
        xyz[:2] -= rear_axle_offset * np.array([math.cos(yaw), math.sin(yaw)])
        return cls(*xyz[:2], yaw, xyz[2])


def resample_polyline(points, count):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or len(points) == 0:
        raise ValueError("A polyline needs at least one point")
    distances = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    keep = np.r_[True, np.diff(distances) > 1e-8]
    points, distances = points[keep], distances[keep]
    target = np.linspace(0, distances[-1], count)
    return np.column_stack([np.interp(target, distances, points[:, i]) for i in range(points.shape[1])])


def box_corners(xy, yaw, length, width):
    """Counterclockwise planar corners around a bounding-box center."""
    offsets = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=float)
    offsets *= np.array([length, width]) / 2
    c, s = np.cos(yaw), np.sin(yaw)
    return offsets @ np.array([[c, s], [-s, c]]) + xy


def boxes_overlap(a, b, margin=0.0):
    """Separating-axis test; touch counts as collision."""
    for poly in (a, b):
        for edge in (poly[1] - poly[0], poly[2] - poly[1]):
            axis = np.array([-edge[1], edge[0]])
            axis /= max(np.linalg.norm(axis), 1e-12)
            pa, pb = a @ axis, b @ axis
            if pa.max() + margin < pb.min() or pb.max() + margin < pa.min():
                return False
    return True


def points_in_polygon(points, polygon):
    points, polygon = np.asarray(points), np.asarray(polygon)
    x, y = points[..., 0], points[..., 1]
    inside = np.zeros(x.shape, dtype=bool)
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        if abs(b[1] - a[1]) < 1e-12:
            continue
        crossing = ((a[1] > y) != (b[1] > y)) & (x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0])
        inside ^= crossing
    return inside
