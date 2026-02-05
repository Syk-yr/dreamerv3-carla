"""Adapted from https://github.com/zhejz/carla-roach/ CC-BY-NC 4.0 license."""

import numpy as np

from collections import deque
import carla
import envs.carla_gym.utils.transforms as trans_utils
from envs.carla_gym.core.obs_manager.object_finder.vehicle import ObsManager as OmVehicle
from envs.carla_gym.core.obs_manager.object_finder.pedestrian import ObsManager as OmPedestrian
from envs.carla_gym.utils.hazard_actor import lbc_hazard_vehicle, lbc_hazard_walker
from envs.carla_gym.utils.traffic_light import TrafficLightHandler


class Valeo(object):
    '''
    Follow valeo paper as close as possible
    '''

    def __init__(self, ego_vehicle, exploration_suggest=True, eval_mode=False, \
                 max_step=500, no_run_rl=False, no_run_stop=False, is_timeout=False):
        self._ego_vehicle = ego_vehicle
        self._exploration_suggest = exploration_suggest

        self.om_vehicle = OmVehicle({'max_detection_number': 10, 'distance_threshold': 15})
        self.om_pedestrian = OmPedestrian({'max_detection_number': 10, 'distance_threshold': 15})
        self.om_vehicle.attach_ego_vehicle(self._ego_vehicle)
        self.om_pedestrian.attach_ego_vehicle(self._ego_vehicle)

        self._vehicle_stuck_step = 150
        self._vehicle_stuck_counter = 0
        self._speed_queue = deque(maxlen=10)
        self._tl_offset = -0.8 * self._ego_vehicle.vehicle.bounding_box.extent.x
        self._last_lat_dist = 0.0
        self._min_thresh_lat_dist = 3.5

        self._eval_mode = eval_mode
        self._eval_time = 1200
        self._max_step = max_step
        self._no_run_rl = no_run_rl
        self._no_run_stop = no_run_stop
        self._is_timeout = is_timeout

    def get(self, timestamp):
        # Done condition 1: vehicle stuck
        ev_vel = self._ego_vehicle.vehicle.get_velocity()
        ev_speed = np.linalg.norm(np.array([ev_vel.x, ev_vel.y]))
        self._speed_queue.append(ev_speed)
        obs_vehicle = self.om_vehicle.get_observation()
        obs_pedestrian = self.om_pedestrian.get_observation()
        hazard_vehicle_loc = lbc_hazard_vehicle(obs_vehicle, proximity_threshold=9.5)
        hazard_ped_loc = lbc_hazard_walker(obs_pedestrian, proximity_threshold=9.5)

        light_state, light_loc, _ = TrafficLightHandler.get_light_state(self._ego_vehicle.vehicle,
                                                                        offset=self._tl_offset, dist_threshold=18.0)

        is_free_road = (hazard_vehicle_loc is None) and (hazard_ped_loc is None) \
            and (light_state is None or light_state == carla.TrafficLightState.Green)

        if is_free_road and np.mean(self._speed_queue) < 0.2:
            self._vehicle_stuck_counter += 1
        if np.mean(self._speed_queue) >= 0.2:
            self._vehicle_stuck_counter = 0

        c_vehicle_stuck = self._vehicle_stuck_counter >= self._vehicle_stuck_step

        # 终止条件2：横向距离过大
        # 获取自车当前位置
        ev_transform = self._ego_vehicle.vehicle.get_transform()
        ev_loc = ev_transform.location        
        # 获取当前航迹点的位置信息
        wp_transform = self._ego_vehicle.get_route_transform()
        # 计算自车与航迹点的相对位置向量
        d_vec = ev_loc - wp_transform.location
        # 转为numpy数组，仅取x、y分量
        np_d_vec = np.array([d_vec.x, d_vec.y], dtype=np.float32)
        # 获取航迹点的前进方向单位向量
        wp_unit_forward = wp_transform.rotation.get_forward_vector()
        # 计算航迹点的右侧单位向量（垂直于前进方向）
        np_wp_unit_right = np.array([-wp_unit_forward.y, wp_unit_forward.x], dtype=np.float32)
        # 计算自车到航迹中心线的横向距离（点乘取绝对值）
        lat_dist = np.abs(np.dot(np_wp_unit_right, np_d_vec))

        # # 如果横向距离比上一步骤增加超过0.8米，则动态增大阈值（允许更大偏移）
        # if lat_dist - self._last_lat_dist > 0.8:
        #     thresh_lat_dist = lat_dist + 0.5
        # else:
        #     # 否则，阈值取最小允许值和上一次横向距离的较大者
        #     thresh_lat_dist = max(self._min_thresh_lat_dist, self._last_lat_dist)
        # # 判断当前横向距离是否超过阈值（加上微小容差）
        # c_lat_dist = lat_dist > thresh_lat_dist + 1e-2
        # # 记录本次横向距离，供下次使用
        # self._last_lat_dist = lat_dist
        thresh_lat_dist = 6.0

        # if lat_dist > 4.0:
        #     c_lat_dist = True if la
        c_lat_dist = True if lat_dist > thresh_lat_dist else False

        c_lat_angle = False
        angle_difference = np.abs(trans_utils.cast_angle(
            ev_transform.rotation.yaw - wp_transform.rotation.yaw))
        if angle_difference > 90 and timestamp['step'] > 3:
            c_lat_angle = True

        # Done condition 3: running red light
        c_run_rl = self._ego_vehicle.info_criteria['run_red_light'] is not None and self._no_run_rl
        # Done condition 4: collision
        c_collision = self._ego_vehicle.info_criteria['collision'] is not None
        # Done condition 5: run stop sign
        if self._ego_vehicle.info_criteria['run_stop_sign'] is not None \
                and self._ego_vehicle.info_criteria['run_stop_sign']['event'] == 'run':
            c_run_stop = True
        else:
            c_run_stop = False
        c_run_stop = c_run_stop and self._no_run_stop
        # Done condition 6: vehicle blocked
        c_blocked = self._ego_vehicle.info_criteria['blocked'] is not None

        # endless env: timeout means succeed
        if self._eval_mode:
            timeout = timestamp['relative_simulation_time'] > self._eval_time
        else:
            timeout = timestamp['step'] > self._max_step and self._is_timeout

        # Done condition 7: vehicle stuck
        c_route_deviation = self._ego_vehicle.info_criteria['route_deviation'] is not None
        
        c_success = self._ego_vehicle.info_criteria['route_completion']['is_route_completed']
        
        done = c_blocked or c_route_deviation or c_collision  or timeout or c_vehicle_stuck or c_lat_dist or c_lat_angle or c_success
        # or c_run_rl or c_run_stop

        
        # terminal reward
        terminal_reward = 0.0
        if done and not c_success:
            terminal_reward = -1.0
        if c_collision  or c_lat_dist or c_lat_angle: # c_run_rl or c_run_stop
            terminal_reward -= (max(ev_speed,0.5) * np.sum([c_collision , c_lat_dist, c_lat_angle]))* 30
        elif c_success:
            terminal_reward += c_success * 30

        # terminal guide
        exploration_suggest = {
            'n_steps': 0,
            'suggest': ('', '')
        }
        # 如果启用探索建议功能，根据不同终止条件给出建议
        if self._exploration_suggest:
            # 如果车辆卡住或被阻塞，建议“go”（前进）
            if c_vehicle_stuck or c_blocked:
                exploration_suggest['n_steps'] = 100
                exploration_suggest['suggest'] = ('go', '')
            # 如果横向偏移过大，建议“turn”（转向）
            if c_lat_dist:
                exploration_suggest['n_steps'] = 100
                exploration_suggest['suggest'] = ('', 'turn')
            # 如果闯红灯、碰撞或闯停车标志，建议“stop”（停车）
            if c_run_rl or c_collision or c_run_stop:
                exploration_suggest['n_steps'] = 100
                exploration_suggest['suggest'] = ('stop', '')

        # debug info
        if hazard_vehicle_loc is None:
            txt_hazard_veh = '[]'
        else:
            txt_hazard_veh = np.array2string(hazard_vehicle_loc[0:2], precision=1, separator=',', suppress_small=True)
        if hazard_ped_loc is None:
            txt_hazard_ped = '[]'
        else:
            txt_hazard_ped = np.array2string(hazard_ped_loc[0:2], precision=1, separator=',', suppress_small=True)
        if light_loc is None:
            txt_hazard_rl = '[]'
        else:
            txt_hazard_rl = np.array2string(light_loc[0:2], precision=1, separator=',', suppress_small=True)

        debug_texts = [
            f'{self._vehicle_stuck_counter:3}/{self._vehicle_stuck_step}'
            f' fre:{int(is_free_road)} stu:{int(c_vehicle_stuck)} blo:{int(c_blocked)}',
            f'v:{txt_hazard_veh} p:{txt_hazard_ped} {light_state}{txt_hazard_rl}',
            f'ev: {int(self._eval_mode)} col:{int(c_collision)} red:{int(c_run_rl)} st:{int(c_run_stop)}',
            f'latd:{int(c_lat_dist)}, {lat_dist:.2f}/{thresh_lat_dist:.2f}',
            f"[{exploration_suggest['n_steps']} {exploration_suggest['suggest']}]"
        ]
        end_info = {'c_blocked': c_blocked, 
                    'c_route_deviation': c_route_deviation, 
                    'c_collision': c_collision, 
                    'timeout': timeout, 
                    'c_vehicle_stuck': c_vehicle_stuck, 
                    'c_lat_dist': c_lat_dist, 
                    'c_lat_angle': c_lat_angle, 
                    'c_success': c_success
            }
        terminal_debug = {
            'exploration_suggest': exploration_suggest,
            'debug_texts': debug_texts,
            'success': c_success or timeout,
            'end_info': end_info,

        }
        return done, timeout, terminal_reward, terminal_debug
