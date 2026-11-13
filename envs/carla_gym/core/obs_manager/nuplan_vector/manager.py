"""HR observation manager for the HDP vector input (CARLA privileged state)."""
import math
import time
from types import SimpleNamespace

import numpy as np
from gym import spaces

from envs.carla_gym.core.obs_manager.obs_manager import ObsManagerBase
from .map_adapter import CarlaMapAdapter
from .observation import ObservationBuilder, capture_scene


def _distance(a, b):
    a, b = a.transform.location, b.transform.location
    return math.sqrt((a.x-b.x)**2 + (a.y-b.y)**2 + (a.z-b.z)**2)


def _marker(wp):
    return (wp.road_id, wp.section_id, wp.lane_id, round(float(wp.s), 2))


def rear_axle_offset_from_physics(vehicle):
    """Actor-origin to rear axle in meters; CARLA 0.9.15 wheels are world cm."""
    wheels = list(vehicle.get_physics_control().wheels)
    if len(wheels) != 4:
        raise ValueError('Automatic rear axle offset requires exactly four wheels')
    inverse = np.asarray(vehicle.get_transform().get_inverse_matrix(), dtype=np.float64)
    points = np.array([[w.position.x / 100.0, w.position.y / 100.0,
                        w.position.z / 100.0, 1.0] for w in wheels], dtype=np.float64)
    if inverse.shape != (4, 4) or not np.isfinite(inverse).all() or not np.isfinite(points).all():
        raise ValueError('Invalid CARLA wheel positions or vehicle transform')
    longitudinal = np.sort((inverse @ points.T).T[:, 0])
    rear = float(longitudinal[:2].mean())
    front = float(longitudinal[2:].mean())
    offset, wheelbase = -rear, front - rear
    if not (0 < offset < 5 and 1 < wheelbase < 8):
        raise ValueError(f'Unreasonable CARLA rear axle offset={offset}, wheelbase={wheelbase}; '
                         f'inverse_transform={inverse.tolist()}, wheel_world_cm={points[:, :3].__mul__(100).tolist()}; '
                         'set a measured rear_axle_offset explicitly')
    return offset


class ObsManager(ObsManagerBase):
    """Use as ``{'module': 'drift_vector.manager'}`` in hero obs_configs."""

    def __init__(self, obs_configs):
        self.spec = SimpleNamespace(agent_num=32, time_len=21, static_objects_num=5,
                                    lane_num=70, lane_len=20, route_num=25, route_len=20)
        options = dict(model_dt=0.1, control_dt=0.05, map_radius=100.0,
                       map_sample_distance=2.0, map_segment_length=50.0,
                       max_height_difference=3.0, rear_axle_offset=None,
                       warmup_seconds=2.0, require_route=True)
        for key in options:
            if key in obs_configs:
                options[key] = obs_configs[key]
        if abs(float(options['model_dt']) - 0.1) > 1e-8:
            raise ValueError('The planner history interval must be 0.1 seconds')
        if any(not math.isfinite(float(options[k])) or float(options[k]) <= 0 for k in
               ('model_dt', 'control_dt', 'map_radius', 'map_sample_distance',
                'map_segment_length', 'max_height_difference')):
            raise ValueError('Drift vector spacing, periods and radius must be finite and positive')
        if options['rear_axle_offset'] is not None and (not math.isfinite(float(options['rear_axle_offset'])) or float(options['rear_axle_offset']) < 0):
            raise ValueError('rear_axle_offset must be finite and nonnegative')
        if (not math.isfinite(float(options['warmup_seconds'])) or
                float(options['warmup_seconds']) < (self.spec.time_len - 1) * float(options['model_dt'])):
            raise ValueError('warmup_seconds must cover the complete model history')
        self.config = SimpleNamespace(**options)
        self._configured_rear_axle_offset = options['rear_axle_offset']
        self.parent = self.world = self.adapter = self.history = self._planner = None
        self._route_signature = ()
        self._route_revision = None
        self._route_offset = 0
        self.route_repairs = dict(lane_change=0, walk=0, plan_jumps=[])
        super().__init__()

    def _define_obs_space(self):
        f = lambda shape: spaces.Box(-np.inf, np.inf, shape=shape, dtype=np.float32)
        b = lambda shape: spaces.Box(0, 1, shape=shape, dtype=np.bool_)
        self.obs_space = spaces.Dict({
            'inputs': spaces.Dict({
                'ego_current_state': f((10,)),
                'neighbor_agents_past': f((32, 21, 11)),
                'static_objects': f((5, 10)),
                'lanes': f((70, 20, 12)),
                'lanes_speed_limit': f((70, 1)),
                'lanes_has_speed_limit': b((70, 1)),
                'route_lanes': f((25, 20, 12)),
                'route_lanes_speed_limit': f((25, 1)),
                'route_lanes_has_speed_limit': b((25, 1)),
            }),
            'history_ready': spaces.Box(0, 1, shape=(1,), dtype=np.uint8),
        })

    def attach_ego_vehicle(self, parent_actor):
        self.parent = parent_actor
        self.config.rear_axle_offset = (None if self._configured_rear_axle_offset is None
                                        else float(self._configured_rear_axle_offset))
        self.world = parent_actor.vehicle.get_world()
        started = time.perf_counter()
        try:
            import resource
            rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        except ImportError:
            rss_before = None
        self.adapter = CarlaMapAdapter(self.world.get_map(), self.spec, self.config)
        try:
            rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        except NameError:
            rss_after = None
        self.map_index_stats = dict(seconds=time.perf_counter() - started,
                                    process_peak_rss_before_kib=rss_before,
                                    process_peak_rss_after_kib=rss_after)
        self.history = ObservationBuilder(self.spec, self.config)
        self._planner = None
        self._route_signature = ()
        self._route_revision = None
        self._route_offset = 0
        self.route_repairs = dict(lane_change=0, walk=0, plan_jumps=[])

    def _trace(self, start, end):
        if self._planner is None:
            from envs.carla_gym.core.task_actor.common.navigation.global_route_planner import GlobalRoutePlanner
            self._planner = GlobalRoutePlanner(self.world.get_map(), resolution=2.0)
        try:
            result = self._planner.trace_route(start.transform.location, end.transform.location)
        except Exception as exc:
            raise RuntimeError('Cannot trace the HR route through the CARLA lane graph') from exc
        if not result or _distance(result[0][0], start) > 6 or _distance(result[-1][0], end) > 6:
            raise ValueError('CARLA route trace did not reach its requested endpoints')
        return [(start, None)] + result + [(end, None)]

    @staticmethod
    def _lane_change(option):
        return 'CHANGELANE' in str(getattr(option, 'name', option)).upper()

    def _walk_route(self, start, end, max_distance=40.0):
        """Follow lane successors across a gap that the A* trace collapsed.

        Inside junctions the route planner can localize both endpoints to the
        same graph edge and return a single waypoint, so the plan contains a
        real ~10-15 m gap that still follows the road. Walking to the next
        waypoint in 2 m steps rebuilds that geometry without leaving the lane
        graph. The walk must make progress towards the destination; otherwise
        it is rejected and the caller keeps the original trace failure.
        """
        path = [start]
        waypoint = start
        traveled = 0.0
        for _ in range(int(math.ceil(max_distance / 2.0))):
            remaining = _distance(waypoint, end)
            if remaining <= 6.0:
                path.append(end)
                return path
            successors = waypoint.next(2.0)
            if not successors:
                return None
            nxt = min(successors, key=lambda item: _distance(item, end))
            step = _distance(waypoint, nxt)
            if step <= 1e-3 or _distance(nxt, end) >= remaining - 1e-3:
                return None
            traveled += step
            if traveled > max_distance:
                return None
            path.append(nxt)
            waypoint = nxt
        return None

    def _connect(self, start, end):
        """Densify a plan gap, preferring the lane graph planner."""
        try:
            return self._trace(start, end)
        except ValueError:
            if _distance(start, end) <= 40.0:
                walked = self._walk_route(start, end)
                if walked is not None:
                    repairs = getattr(self, 'route_repairs', None)
                    if repairs is not None:
                        repairs['walk'] += 1
                    return walked
            raise

    @staticmethod
    def _driving_lane(waypoint):
        return (waypoint is not None
                and str(waypoint.lane_type).split('.')[-1] == 'Driving')

    def _lane_change_waypoint(self, location):
        """Return the lane that contains a point of a lane-change chord.

        The chord between two lane centres straddles their shared boundary, so
        the nearest centre alone is not enough: at a tapered lane entrance the
        nearest lane can be a few decimetres wide while the point still lies
        inside the older, wider lane. Accept the nearest driving lane or an
        adjacent lane of the same carriageway (same road, same section, same
        travel-direction sign). Opposite-direction lanes, other roads and
        wrong-height points still fail, so off-road interpolation is rejected.
        """
        carla_map = self.world.get_map()
        nearest = carla_map.get_waypoint(location)
        if not self._driving_lane(nearest):
            raise ValueError('Lane-change interpolation is not on a driving lane')
        candidates = [nearest]
        for accessor in ('get_left_lane', 'get_right_lane'):
            getter = getattr(nearest, accessor, None)
            neighbor = getter() if callable(getter) else None
            if not self._driving_lane(neighbor):
                continue
            if (neighbor.road_id != nearest.road_id
                    or neighbor.section_id != nearest.section_id
                    or neighbor.lane_id * nearest.lane_id <= 0):
                continue
            candidates.append(neighbor)
        best = None
        for candidate in candidates:
            center = candidate.transform.location
            lateral = math.hypot(location.x-center.x, location.y-center.y)
            if lateral > float(candidate.lane_width)/2 + 0.25:
                continue
            if abs(location.z-center.z) > self.config.max_height_difference:
                continue
            if best is None or lateral < best[1]:
                best = (candidate, lateral)
        if best is None:
            raise ValueError('Lane-change interpolation leaves drivable lane geometry')
        return best[0]

    def _expand_lane_change(self, start, end):
        # CARLA's global planner deliberately skips ~5 waypoints on a lane
        # change. Interpolate only that explicit graph edge and reject points
        # outside the drivable lane pair or on a different road level.
        a, b = start.transform.location, end.transform.location
        distance = _distance(start, end)
        count = int(math.ceil(distance / 2.0))
        points = []
        for i in range(1, count):
            t = i / count
            loc = a.__class__(x=a.x + t*(b.x-a.x), y=a.y + t*(b.y-a.y), z=a.z + t*(b.z-a.z))
            wp = self._lane_change_waypoint(loc)
            points.append(SimpleNamespace(
                road_id=wp.road_id, section_id=wp.section_id, lane_id=wp.lane_id, s=wp.s,
                transform=SimpleNamespace(location=loc)))
        return points + [end]

    def _dense_route(self, plan):
        ego_wp = self.world.get_map().get_waypoint(self.parent.vehicle.get_location())
        if ego_wp is None:
            raise ValueError('Ego vehicle is not associated with a CARLA driving lane')
        anchors = [(item[0], item[1] if len(item) > 1 else None)
                   if isinstance(item, (tuple, list)) else (item, None) for item in plan]
        if len(anchors) == 1 or _distance(ego_wp, anchors[0][0]) > 6:
            anchors.insert(0, (ego_wp, None))
        dense = [anchors[0][0]]
        self.route_repairs = dict(lane_change=0, walk=0, plan_jumps=[])
        for (start, start_option), (end, end_option) in zip(anchors, anchors[1:]):
            change = self._lane_change(start_option) and self._lane_change(end_option)
            if _distance(start, end) <= 6 or change:
                segment = [(start, start_option), (end, end_option)]
            else:
                try:
                    segment = self._connect(start, end)
                except ValueError:
                    # CARLA's planner starts each per-keypoint trace at the
                    # path point closest to the previous target, which can lie
                    # behind the previous segment at a junction. Keep the plan
                    # verbatim instead of inventing a drivable chord, and
                    # report the discontinuity for the consumer.
                    segment = [(start, start_option), (end, end_option)]
            for (a, ao), (b, bo) in zip(segment, segment[1:]):
                distance = _distance(a, b)
                if distance <= 1e-4:
                    continue
                if distance > 6:
                    if self._lane_change(ao) and self._lane_change(bo):
                        dense.extend(self._expand_lane_change(a, b))
                        self.route_repairs['lane_change'] += 1
                    else:
                        self.route_repairs['plan_jumps'].append(
                            dict(index=len(dense), gap=round(float(distance), 3)))
                        dense.append(b)
                else:
                    dense.append(b)
        if len(dense) == 1:
            dense.append(dense[0])
        return dense

    def _rebuild_route(self, plan):
        dense = self._dense_route(plan)
        repairs = getattr(self, 'route_repairs', None) or {}
        if repairs.get('plan_jumps'):
            self.adapter.set_route(dense, allow_gaps=True)
        else:
            self.adapter.set_route(dense)
        return dense

    def _sync_route(self):
        plan = self.parent.route_plan
        if not plan:
            raise ValueError('HR route_plan is empty; a navigation route is required')
        # TaskVehicle revisions change on route replacement/extension; consuming
        # the head changes only offset. Avoid copying the remaining long route
        # every simulation tick while preserving rebuild on changes.
        revision = getattr(self.parent, 'route_revision', None)
        offset = getattr(self.parent, 'route_offset', None)
        if revision is not None and offset is not None:
            if revision == self._route_revision and offset >= self._route_offset:
                self._route_offset = offset
                return
            self._rebuild_route(plan)
            self._route_revision, self._route_offset = revision, offset
            return
        # Preserve compatibility with older TaskVehicle-like providers.
        plan = list(plan)
        waypoints = [entry[0] if isinstance(entry, (tuple, list)) else entry for entry in plan]
        if any(wp is None or not hasattr(wp, 'road_id') for wp in waypoints):
            raise ValueError('HR route_plan must contain valid CARLA waypoints')
        signature = tuple(_marker(wp) for wp in waypoints)
        old = self._route_signature
        # Ordinary HR route progress removes a prefix; preserve the adapter's
        # cursor at loops and junctions. A changed end means an endless route
        # was extended (or another route was selected), so rebuild it.
        suffix = bool(old) and len(signature) <= len(old) and old[-len(signature):] == signature
        if not suffix:
            self._rebuild_route(plan)
        self._route_signature = signature

    def get_observation(self):
        if self.parent is None:
            raise RuntimeError('Attach an ego vehicle before collecting drift input')
        if self.config.rear_axle_offset is None:
            self.config.rear_axle_offset = rear_axle_offset_from_physics(self.parent.vehicle)
        self._sync_route()
        ego = self.parent.vehicle
        timestamp = float(self.world.get_snapshot().timestamp.elapsed_seconds)
        if not math.isfinite(timestamp):
            raise ValueError('CARLA snapshot has an invalid simulation timestamp')
        frame = capture_scene(self.world, ego, timestamp, self.config, self.adapter.route)
        self.history.append(frame)
        features = self.adapter.features(frame.ego_pose, self.world, ego)
        return {'inputs': self.history.build(features),
                'history_ready': np.array([self.history.ready], dtype=np.uint8)}

    def clean(self):
        self.parent = self.world = self.adapter = self.history = self._planner = None
        self._route_signature = ()
        self._route_revision = None
        self._route_offset = 0
