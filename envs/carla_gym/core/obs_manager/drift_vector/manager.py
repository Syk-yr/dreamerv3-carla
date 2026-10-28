"""HR observation manager for the HDP vector input (CARLA privileged state)."""
import math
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


class ObsManager(ObsManagerBase):
    """Use as ``{'module': 'drift_vector.manager'}`` in hero obs_configs."""

    def __init__(self, obs_configs):
        self.spec = SimpleNamespace(agent_num=32, time_len=21, static_objects_num=5,
                                    lane_num=70, lane_len=20, route_num=25, route_len=20)
        options = dict(model_dt=0.1, control_dt=0.05, map_radius=100.0,
                       map_sample_distance=2.0, map_segment_length=50.0,
                       max_height_difference=3.0, rear_axle_offset=1.4,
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
        if not math.isfinite(float(options['rear_axle_offset'])) or options['rear_axle_offset'] < 0:
            raise ValueError('rear_axle_offset must be finite and nonnegative')
        if (not math.isfinite(float(options['warmup_seconds'])) or
                float(options['warmup_seconds']) < (self.spec.time_len - 1) * float(options['model_dt'])):
            raise ValueError('warmup_seconds must cover the complete model history')
        self.config = SimpleNamespace(**options)
        self.parent = self.world = self.adapter = self.history = self._planner = None
        self._route_signature = ()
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
        self.world = parent_actor.vehicle.get_world()
        self.adapter = CarlaMapAdapter(self.world.get_map(), self.spec, self.config)
        self.history = ObservationBuilder(self.spec, self.config)
        self._planner = None
        self._route_signature = ()

    def _trace(self, start, end):
        if self._planner is None:
            from envs.carla_gym.core.task_actor.common.navigation.global_route_planner import GlobalRoutePlanner
            self._planner = GlobalRoutePlanner(self.world.get_map(), resolution=2.0)
        try:
            result = [entry[0] for entry in self._planner.trace_route(start.transform.location, end.transform.location)]
        except Exception as exc:
            raise RuntimeError('Cannot trace the HR route through the CARLA lane graph') from exc
        if not result or _distance(result[0], start) > 6 or _distance(result[-1], end) > 6:
            raise ValueError('CARLA route trace did not reach its requested endpoints')
        return [start] + result + [end]

    def _dense_route(self, waypoints):
        ego_wp = self.world.get_map().get_waypoint(self.parent.vehicle.get_location())
        if ego_wp is None:
            raise ValueError('Ego vehicle is not associated with a CARLA driving lane')
        # Only prepend ego if necessary; the route can begin slightly behind it.
        anchors = list(waypoints)
        if len(anchors) == 1 or _distance(ego_wp, anchors[0]) > 6:
            anchors.insert(0, ego_wp)
        dense = [anchors[0]]
        for end in anchors[1:]:
            start = dense[-1]
            segment = self._trace(start, end) if _distance(start, end) > 6 else [start, end]
            for wp in segment[1:]:
                if _distance(dense[-1], wp) > 1e-4:
                    dense.append(wp)
        if len(dense) == 1:  # At the end of a finite route.
            dense.append(dense[0])
        if any(_distance(a, b) > 6 for a, b in zip(dense, dense[1:])):
            raise ValueError('CARLA route trace contains a gap over 6 m')
        return dense

    def _sync_route(self):
        plan = list(self.parent.route_plan)
        if not plan:
            raise ValueError('HR route_plan is empty; a navigation route is required')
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
            self.adapter.set_route(self._dense_route(waypoints))
        self._route_signature = signature

    def get_observation(self):
        if self.parent is None:
            raise RuntimeError('Attach an ego vehicle before collecting drift input')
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
