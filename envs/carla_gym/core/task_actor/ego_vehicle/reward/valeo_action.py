"""Adapted from https://github.com/zhejz/carla-roach/ CC-BY-NC 4.0 license."""

import numpy as np

import carla

import envs.carla_gym.utils.transforms as trans_utils
from envs.carla_gym.core.obs_manager.object_finder.vehicle import ObsManager as OmVehicle
# from envs.carla_gym.core.obs_manager.object_finder.pedestrian import ObsManager as OmPedestrian
from envs.carla_gym.core.task_actor.common.task_vehicle import TaskVehicle
# from envs.carla_gym.utils.traffic_light import TrafficLightHandler
from envs.carla_gym.utils.hazard_actor import lbc_hazard_vehicle #, lbc_hazard_walker

class ValeoAction(object):

    def __init__(self, ego_vehicle):
        self._ego_vehicle: TaskVehicle = ego_vehicle

        self.om_vehicle = OmVehicle({'max_detection_number': 10, 'distance_threshold': 15})
        # self.om_pedestrian = OmPedestrian({'max_detection_number': 10, 'distance_threshold': 15})
        self.om_vehicle.attach_ego_vehicle(self._ego_vehicle)
        # self.om_pedestrian.attach_ego_vehicle(self._ego_vehicle)

        self._maxium_speed = 7.6
        self._last_steer = 0.0
        self._last_action = np.zeros(2)
        self._tl_offset = -0.8 * self._ego_vehicle.vehicle.bounding_box.extent.x

    def get(self, terminal_reward):
        ego_info = self._ego_vehicle.info_criteria
        ev_transform = self._ego_vehicle.vehicle.get_transform()
        ev_head_transform = ev_transform
        ev_control = self._ego_vehicle.vehicle.get_control()
        ev_vel = self._ego_vehicle.vehicle.get_velocity()
        ev_speed = np.linalg.norm(np.array([ev_vel.x, ev_vel.y]))
        ev_yaw = np.deg2rad(ev_transform.rotation.yaw)
        # 将ev_speed分解为车辆纵向速度和侧向速度
        # 首先获取车辆的朝向单位向量
        forward_vec = np.array([np.cos(ev_yaw), np.sin(ev_yaw)])
        ev_head_transform.location.x += forward_vec[0] * 2.0
        ev_head_transform.location.y += forward_vec[1] * 2.0
        wp_transform = self._ego_vehicle.get_route_transform()

        # 速度向量
        vel_vec = np.array([ev_vel.x, ev_vel.y])
        # 纵向速度（朝向方向的投影）
        ev_speed_long = np.dot(vel_vec, forward_vec)

        action = np.array([ev_control.throttle if ev_control.throttle > 0.0 else -ev_control.brake, ev_control.steer])
        r_action = 0.0
        # 动作奖励：惩罚转向变化过大，鼓励平稳驾驶
        if abs(action[-1] - self._last_action[-1]) > 0.01:
            r_action = -5.0 * abs(action[-1] - self._last_action[-1])
        if abs(action[0] - self._last_action[0]) > 0.01:
            r_action = -1.0 * abs(action[0] - self._last_action[0])
            
        self._last_action = action

        # 获取周围车辆和行人观测
        obs_vehicle = self.om_vehicle.get_observation()
        # obs_pedestrian = self.om_pedestrian.get_observation()

        # 检测危险车辆、行人和红绿灯
        hazard_vehicle_loc = lbc_hazard_vehicle(obs_vehicle, proximity_threshold=9.5)
        # hazard_ped_loc = lbc_hazard_walker(obs_pedestrian, proximity_threshold=9.5)
        # light_state, light_loc, _ = TrafficLightHandler.get_light_state(self._ego_vehicle.vehicle,
        #                                                                 offset=self._tl_offset, dist_threshold=18.0)

        # 初始化各类期望速度为最大速度
        desired_spd_veh = desired_spd_ped = desired_spd_rl = desired_spd_stop = self._maxium_speed

        # 车辆危险：距离越近期望速度越低
        if hazard_vehicle_loc is not None:
            dist_veh = max(0.0, np.linalg.norm(hazard_vehicle_loc[0:2])-7.6)
            desired_spd_veh = self._maxium_speed * np.clip(dist_veh, 0.0, 5.0)/5.0

        # # 行人危险：距离越近期望速度越低
        # if hazard_ped_loc is not None:
        #     dist_ped = max(0.0, np.linalg.norm(hazard_ped_loc[0:2])-6.0)
        #     desired_spd_ped = self._maxium_speed * np.clip(dist_ped, 0.0, 5.0)/5.0

        # # 红灯或黄灯：距离越近期望速度越低
        # if (light_state == carla.TrafficLightState.Red or light_state == carla.TrafficLightState.Yellow):
        #     dist_rl = max(0.0, np.linalg.norm(light_loc[0:2])-5.0)
        #     desired_spd_rl = self._maxium_speed * np.clip(dist_rl, 0.0, 5.0)/5.0

        # # 停车标志：距离越近期望速度越低
        # stop_sign = self._ego_vehicle.criteria_stop._target_stop_sign
        # stop_loc = None
        # if (stop_sign is not None) and (not self._ego_vehicle.criteria_stop._stop_completed):
        #     trans = stop_sign.get_transform()
        #     tv_loc = stop_sign.trigger_volume.location
        #     loc_in_world = trans.transform(tv_loc)
        #     loc_in_ev = trans_utils.loc_global_to_ref(loc_in_world, ev_transform)
        #     stop_loc = np.array([loc_in_ev.x, loc_in_ev.y, loc_in_ev.z], dtype=np.float32)
        #     dist_stop = max(0.0, np.linalg.norm(stop_loc[0:2])-5.0)
        #     desired_spd_stop = self._maxium_speed * np.clip(dist_stop, 0.0, 5.0)/5.0

        # 取所有期望速度的最小值作为最终期望速度
        desired_speed = min(self._maxium_speed, desired_spd_veh, desired_spd_ped, desired_spd_rl, desired_spd_stop)
        if ev_speed_long < 0.1 and desired_speed > 5.0 and hazard_vehicle_loc is None:
            r_speed = -10
        else:
            # compute the wpt line direction
            yaw_radius = np.deg2rad(wp_transform.rotation.yaw)
            waypoint_direction = np.array([np.cos(yaw_radius), np.sin(yaw_radius)])

            # compute the perpendicular direction
            goal_offset = wp_transform.location - ev_transform.location
            goal_offset = np.array([goal_offset.x, goal_offset.y])
            perp_direction = goal_offset - np.dot(goal_offset, waypoint_direction) * waypoint_direction
            perp_direction_norm = np.linalg.norm(perp_direction) # 横向偏移
            if perp_direction_norm > 0.05:
                perp_direction = perp_direction / perp_direction_norm
            else:
                perp_direction = np.array([0.0, 0.0])

            # compute the speed reward
            speed_parallel = np.dot(vel_vec, waypoint_direction)
            speed_perpendicular = np.abs(np.dot(vel_vec, perp_direction))
            r_speed = 0.5 * (desired_speed - np.abs(speed_parallel - desired_speed) - 2 * min(speed_perpendicular, 0.5))
        if ev_speed_long > (self._maxium_speed -0.6):
            r_speed -= 3 * (ev_speed_long - (self._maxium_speed -0.6))

        # # 速度奖励：鼓励实际速度接近期望速度
        # if ev_speed_long > desired_speed:
        #     # r_speed = 0.0
        #     r_speed = -0.2 - np.abs(ev_speed_long-desired_speed) / self._maxium_speed
        # elif ev_speed_long < 0.01:
        #     r_speed = -0.5
        # else:
        #     r_speed = 1.0 - np.abs(ev_speed_long-desired_speed) / self._maxium_speed

        # 位置奖励：鼓励车辆靠近航迹中心线
        d_vec = ev_head_transform.location - wp_transform.location
        np_d_vec = np.array([d_vec.x, d_vec.y], dtype=np.float32)
        wp_unit_forward = wp_transform.rotation.get_forward_vector()
        np_wp_unit_right = np.array([-wp_unit_forward.y, wp_unit_forward.x], dtype=np.float32)
        lateral_distance = np.abs(np.dot(np_wp_unit_right, np_d_vec))      
        r_position = -3.0 * (lateral_distance - 0.1) if lateral_distance > 0.1 else 0.0
        # loc = wp_transform.location
        # loc.z += 2.0
        # ev_loc = ev_head_transform.location
        # ev_loc.z += 1.5
        # self._ego_vehicle._world.debug.draw_point(loc,color=carla.Color(r=25, g=25, b=25),size=0.1 ,life_time=1)
        # self._ego_vehicle._world.debug.draw_point(ev_loc,color=carla.Color(r=255, g=0, b=0),size=0.15 ,life_time=1)

        # 朝向奖励：鼓励车辆航向与航迹一致
        angle_difference = np.deg2rad(np.abs(trans_utils.cast_angle(
            ev_transform.rotation.yaw - wp_transform.rotation.yaw)))
        # r_rotation = -1.0 * (angle_difference / np.pi)
        r_rotation = -3.0 * (angle_difference - 0.1) if angle_difference > 0.1 else 0.0

        
        r_driving = ego_info['route_completion']['distance_traveled'] * 3
        # 总奖励 = 速度奖励 + 位置奖励 + 朝向奖励 + 终止奖励 + 动作奖励
        reward = r_speed + r_position + r_rotation + terminal_reward + r_action + r_driving

        # 以下为调试信息
        if hazard_vehicle_loc is None:
            txt_hazard_veh = '[]'
        else:
            txt_hazard_veh = np.array2string(hazard_vehicle_loc[0:2], precision=1, separator=',', suppress_small=True)
        # if hazard_ped_loc is None:
        #     txt_hazard_ped = '[]'
        # else:
        #     txt_hazard_ped = np.array2string(hazard_ped_loc[0:2], precision=1, separator=',', suppress_small=True)
        # if light_loc is None:
        #     txt_light = '[]'
        # else:
        #     txt_light = np.array2string(light_loc[0:2], precision=1, separator=',', suppress_small=True)
        # if stop_loc is None:
        #     txt_stop = '[]'
        # else:
        #     txt_stop = np.array2string(stop_loc[0:2], precision=1, separator=',', suppress_small=True)

        debug_texts = [
            f'Desired speed: {desired_speed:5.2f}m/s',
            f'Vehicles desired speed:{desired_spd_veh:5.2f}m/s {txt_hazard_veh}',
            # f'Pedestrians desired speed:{desired_spd_ped:5.2f}m/s {txt_hazard_ped}',
            # f'Traffic light desired speed:{desired_spd_rl:5.2f}m/s, light state: {light_state} {txt_light}',
            # f'Stop sign desired speed:{desired_spd_stop:5.2f}m/s {txt_stop}',
            f'Reward_terminal:{terminal_reward:5.2f}'
        ]
        reward_debug = {
            'debug_texts': debug_texts,
            'reward': reward,
            'reward_speed': r_speed,         # 速度奖励
            'reward_position': r_position,   # 位置奖励
            'reward_angle': r_rotation,      # 朝向奖励
            'reward_oscillation': r_action,  # 动作奖励（转向抖动惩罚）
            'terminal_reward': terminal_reward,
            'reward_driving': r_driving
        }
        return reward, reward_debug
