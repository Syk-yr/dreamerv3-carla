"""Adapted from https://github.com/zhejz/carla-roach/ CC-BY-NC 4.0 license."""

import carla
# import weakref
from .navigation.global_route_planner import GlobalRoutePlanner
from .navigation.map_utils import RoadOption, remove_retraced_lane_prefix as _remove_retraced_lane_prefix
from .navigation.route_manipulation import location_route_to_gps, downsample_route
import numpy as np

import logging
# import copy

from .criteria import blocked, collision, outside_route_lane, route_deviation, run_stop_sign
from .criteria import encounter_light, run_red_light

logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


class TaskVehicle(object):

    def __init__(self, vehicle, target_transforms, spawn_transforms, endless, route_plan=None):
        """
        vehicle: carla.Vehicle
        target_transforms: list of carla.Transform
        """
        self.vehicle = vehicle
        world = self.vehicle.get_world()
        self._map = world.get_map()
        self._world = world
        full_map_name = self._map.name
        map_name = full_map_name.split('/')[-1]  # 获取路径的最后一部分作为地图名

        if route_plan is not None:
            route_plan = list(route_plan)
            if len(route_plan) < 2 or self._compute_route_length(route_plan) <= 0:
                raise ValueError('Route plan must contain at least two distinct waypoints')
            if endless:
                raise ValueError('An explicit route plan cannot be combined with endless mode')

        self.criteria_blocked = blocked.Blocked()
        self.criteria_collision = collision.Collision(self.vehicle, world)
        self.criteria_light = run_red_light.RunRedLight(self._map)
        self.criteria_encounter_light = encounter_light.EncounterLight()
        self.criteria_stop = run_stop_sign.RunStopSign(world)
        self.criteria_outside_route_lane = outside_route_lane.OutsideRouteLane(self._map, self.vehicle.get_location())
        self.criteria_route_deviation = route_deviation.RouteDeviation()

        # navigation
        self._route_completed = 0.0
        self._route_length = 0.0

        self._target_transforms = target_transforms  # transforms

        self._planner = None if map_name == "Town03" or route_plan is not None else GlobalRoutePlanner(self._map, resolution=2.0)

        self._global_route = []
        # Changes to route content and movement along it are tracked independently.
        self._route_revision = 0
        self._route_offset = 0
        self._global_plan_gps = []
        self._global_plan_world_coord = []

        if route_plan is None:
            self._trace_route_to_global_target()
        else:
            self._global_route = list(route_plan)
            self._route_length = self._compute_route_length(self._global_route)
            self._update_leaderboard_plan(self._global_route)

        self._spawn_transforms = spawn_transforms
        self._target_idx = 0

        self._endless = endless
        if len(self._target_transforms) == 0:
            self._fill_initial_route()

        if not np.isfinite(self._route_length) or self._route_length <= 0:
            raise ValueError('TaskVehicle route has zero or non-finite length')

        self._last_route_location = self.vehicle.get_location()
        self.collision_px = False
        self.ev_loc = None

    def _fill_initial_route(self):
        for _ in range(64):
            if self._route_length >= 500.0:
                return
            self._add_random_target()
        if self._route_length < 500.0:
            raise RuntimeError('Could not build 500m of endless route after 64 extensions')

    def _update_leaderboard_plan(self, route_trace):
        plan_gps = location_route_to_gps(route_trace)
        ds_ids = downsample_route(route_trace, 50)

        self._global_plan_gps += [plan_gps[x] for x in ds_ids]
        self._global_plan_world_coord += [(route_trace[x][0].transform.location, route_trace[x][1]) for x in ds_ids]

    def _add_random_target(self):
        route_trace = None
        if len(self._target_transforms) == 0:
            last_target_loc = self.vehicle.get_location()
            ev_wp = self._map.get_waypoint(last_target_loc)
            if ev_wp is None:
                raise RuntimeError('Cannot locate endless spawn on a driving lane')
            candidates = ev_wp.next(6)
            if not candidates:
                raise RuntimeError('Endless spawn has no drivable successor at 6m')
            new_target_transform = candidates[0].transform
        else:
            last_target_loc = self._target_transforms[-1].location
            last_waypoint = self._map.get_waypoint(last_target_loc)
            if last_waypoint is None:
                raise RuntimeError('Cannot locate endless target on a driving lane')
            choices = [x[1] for x in self._spawn_transforms if x[0] != last_waypoint.road_id]
            if not choices:
                raise RuntimeError('No different-road spawn target for endless extension')
            order = np.random.permutation(len(choices))[:8]
            errors = []
            for position in order:
                candidate = choices[int(position)]
                try:
                    trace = self._planner.trace_route(last_target_loc, candidate.location)
                except Exception as exc:
                    errors.append(type(exc).__name__)
                    continue
                if len(trace) < 2 or self._compute_route_length(trace) <= 0.01:
                    errors.append('empty route')
                    continue
                route_trace, new_target_transform = trace, candidate
                break
            if route_trace is None:
                raise RuntimeError(
                    'Endless extension could not connect to any of {} spawn targets: {}'.format(
                        len(order), ', '.join(errors)))

        if route_trace is None:
            route_trace = self._planner.trace_route(last_target_loc, new_target_transform.location)
        length = self._compute_route_length(route_trace)
        if len(route_trace) < 2 or length <= 0.01:
            raise RuntimeError('Endless extension produced an empty or zero-length route')
        self._global_route += route_trace
        self._route_revision += 1
        if self._endless:
            self._target_transforms[:] = [new_target_transform]
        else:
            self._target_transforms.append(new_target_transform)
        self._route_length += length
        self._update_leaderboard_plan(route_trace)

    def _trace_route_to_global_target(self):
        """
        计算从当前车辆位置到所有目标点的全局路径，并更新全局路径和总路径长度。
        """
        if self._planner is not None:
            current_location = self.vehicle.get_location()  # 获取当前车辆位置
            for tt in self._target_transforms:
                next_target_location = tt.location  # 获取下一个目标点的位置
                # 使用全局路径规划器计算从当前位置到下一个目标点的路径
                route_trace = self._planner.trace_route(current_location, next_target_location)
                route_trace = _remove_retraced_lane_prefix(self._global_route, route_trace)
                self._global_route += route_trace  # 将新路径添加到全局路径中
                current_location = next_target_location  # 更新当前位置为下一个目标点
            self._route_length = self._compute_route_length(self._global_route)
        else:
            self._global_route = [(self._map.get_waypoint(x.location), RoadOption.VOID) for x in self._target_transforms]
            self._route_length = self._compute_route_length(self._global_route)

        # 更新用于leaderboard评测的全局计划
        self._route_revision += 1
        self._update_leaderboard_plan(self._global_route)

    @staticmethod
    def _compute_route_length(route):
        length_in_m = 0.0
        for i in range(len(route)-1):
            d = route[i][0].transform.location.distance(route[i+1][0].transform.location)
            length_in_m += d
        return length_in_m

    def _truncate_global_route_till_local_target(self, windows_size=5):
        # 获取当前车辆的位置
        ev_location = self.vehicle.get_location()
        closest_idx = 0  # 初始化最近的全局路径点索引

        # 遍历全局路径点，寻找距离车辆最近且在前方的路径点
        for i in range(len(self._global_route)-1):
            if i > windows_size:
                # 只在窗口范围内查找，避免过多计算
                break

            loc0 = self._global_route[i][0].transform.location  # 当前路径点位置
            loc1 = self._global_route[i+1][0].transform.location  # 下一个路径点位置

            wp_dir = loc1 - loc0  # 路径点方向向量
            wp_veh = ev_location - loc0  # 车辆到当前路径点的向量
            # 计算车辆与路径方向的点积，判断车辆是否已经超过该路径段
            dot_ve_wp = wp_veh.x * wp_dir.x + wp_veh.y * wp_dir.y # + wp_veh.z * wp_dir.z

            if dot_ve_wp > 0:
                # 如果点积大于0，说明车辆已经超过当前路径段，更新最近索引
                closest_idx = i+1

        # 计算车辆在本步中沿路径前进的距离
        distance_traveled = self._compute_route_length(self._global_route[:closest_idx+1])
        self._route_completed += distance_traveled  # 累加已完成的路径长度

        if closest_idx > 0:
            # 如果有前进，更新上一个路径点位置
            self._last_route_location = carla.Location(self._global_route[0][0].transform.location)

        # 截断全局路径，只保留未到达的部分
        if closest_idx:
            self._global_route = self._global_route[closest_idx:]
            self._route_offset += closest_idx
        return distance_traveled  # 返回本步前进的距离
    
    def _compute_ev_drive(self):
        ev_loc = self.vehicle.get_location()
        if self.ev_loc is None:
            self.ev_loc = ev_loc
            return 0.0
        dist = np.sqrt((ev_loc.x - self.ev_loc.x) ** 2 + (ev_loc.y - self.ev_loc.y) ** 2)
        self.ev_loc = ev_loc
        return dist

    def _is_route_completed(self, percentage_threshold=0.99, distance_threshold=10.0):
        # distance_threshold=10.0
        ev_loc = self.vehicle.get_location()

        percentage_route_completed = self._route_completed / self._route_length
        is_completed = percentage_route_completed > percentage_threshold
        is_within_dist = ev_loc.distance(self._target_transforms[-1].location) < distance_threshold

        return is_completed and is_within_dist

    def tick(self, timestamp):
        distance_traveled = self._truncate_global_route_till_local_target()
        route_completed = self._is_route_completed()
        # 当self._endless为True时，表示车辆任务为“无尽模式”，即车辆在完成当前路线或路线点不足时，会自动添加新的随机目标，任务不会结束，车辆会持续行驶。
        # 当self._endless为False时，表示车辆任务为“有限模式”，车辆只需完成当前预设路线，完成后任务结束，不会再添加新的目标。
        if self._endless and (len(self._global_route) < 10 or route_completed):
            self._add_random_target()
            route_completed = False

        info_blocked = self.criteria_blocked.tick(self.vehicle, timestamp)
        info_collision = self.criteria_collision.tick(self.vehicle, timestamp)
        info_light = self.criteria_light.tick(self.vehicle, timestamp)
        info_encounter_light = self.criteria_encounter_light.tick(self.vehicle, timestamp)
        info_stop = self.criteria_stop.tick(self.vehicle, timestamp)
        info_outside_route_lane = self.criteria_outside_route_lane.tick(self.vehicle, timestamp, distance_traveled)
        info_route_deviation = self.criteria_route_deviation.tick(
            self.vehicle, timestamp, self._global_route[0][0], distance_traveled, self._route_length)

        info_route_completion = {
            'step': timestamp['step'],
            'simulation_time': timestamp['relative_simulation_time'],
            'route_completed_in_m': self._route_completed,
            'route_length_in_m': self._route_length,
            'is_route_completed': route_completed,
            'distance_traveled': distance_traveled
        }

        self._info_criteria = {
            'route_completion': info_route_completion,
            'outside_route_lane': info_outside_route_lane,
            'route_deviation': info_route_deviation,
            'blocked': info_blocked,
            'collision': info_collision,
            'run_red_light': info_light,
            'encounter_light': info_encounter_light,
            'run_stop_sign': info_stop
        }

        # # turn on light
        # weather = self._world.get_weather()
        # if weather.sun_altitude_angle < 0.0:
        #     vehicle_lights = carla.VehicleLightState.Position | carla.VehicleLightState.LowBeam
        # else:
        #     vehicle_lights = carla.VehicleLightState.NONE
        # self.vehicle.set_light_state(carla.VehicleLightState(vehicle_lights))

        return self._info_criteria

    def clean(self):
        self.criteria_collision.clean()
        self.vehicle.destroy()

    @property
    def info_criteria(self):
        return self._info_criteria

    @property
    def dest_transform(self):
        return self._target_transforms[-1]

    @property
    def route_revision(self):
        """Revision of the route content; advancing the head does not change it."""
        return self._route_revision

    @property
    def route_offset(self):
        """Number of leading waypoints consumed since this vehicle was constructed."""
        return self._route_offset

    @property
    def route_plan(self):
        return self._global_route

    @property
    def global_plan_gps(self):
        return self._global_plan_gps

    @property
    def global_plan_world_coord(self):
        return self._global_plan_world_coord

    @property
    def route_length(self):
        return self._route_length

    @property
    def route_completed(self):
        return self._route_completed

    def get_route_transform(self):
        loc0 = self._last_route_location
        loc1 = self._global_route[0][0].transform.location
        dist = np.linalg.norm(np.array([loc1.x - loc0.x, loc1.y - loc0.y]))
        if dist < 0.1:
            yaw = self._global_route[0][0].transform.rotation.yaw
        else:
            f_vec = loc1 - loc0
            yaw = float(np.rad2deg(np.arctan2(f_vec.y, f_vec.x)))
        rot = carla.Rotation(yaw=yaw)
        return carla.Transform(location=loc0, rotation=rot)
