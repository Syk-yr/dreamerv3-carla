import gym
import numpy as np

# import torch
from gym import spaces
from envs.carla_gym.utils import config_utils, server_utils
from omegaconf import DictConfig, OmegaConf
# from envs.carla_gym.envs.suites.endless_env import EndlessEnv
# from envs.carla_gym.envs.suites.leaderboard_env import LeaderboardEnv
# from envs.carla_gym.carla_multi_agent_env import CarlaMultiAgentEnv
# from envs.carla_gym.data.dataset_utils import binary_to_integer
# from envs.carla_gym.data.dataset_utils import preprocess_birdview, preprocess_measurements, calculate_birdview_labels
class Carla(gym.Env):
    def __init__(self, cfg) -> None:
        super().__init__()

        obs_configs =  {}
        reward_configs = {}
        terminal_configs = {}
        self.is_test = cfg.get('is_test', False)
        for ev_id, ev_cfg in cfg['actors'].items():
            obs_configs[ev_id] = cfg.agent.dreamer.obs_configs
            self._ev_id = ev_id

            # get obs_configs from agent
            reward_configs[ev_id] = OmegaConf.to_container(ev_cfg.reward)
            terminal_configs[ev_id] = OmegaConf.to_container(ev_cfg.terminal)

        # check h5 birdview maps have been generated
        config_utils.check_h5_maps(cfg.train_envs, obs_configs, cfg.carla_sh_path)
        # make env
        env_setup = OmegaConf.to_container(cfg.train_envs[cfg.env_idx])
        self._env = gym.make(env_setup['env_id'], obs_configs=obs_configs, reward_configs=reward_configs,
                    terminal_configs=terminal_configs, host='127.0.0.1', port=cfg.port,
                    seed=cfg.seed, no_rendering=cfg.no_rendering, **env_setup['env_configs'])
        self.pid_info = {}
        self.forward_speed = 0
        self.post_ev_pos = None
        self.distence = 0
        self.pre_ttc = 0
        self.idx = 0

    
    @staticmethod
    def action_space():
        # return self._env.action_space[self._ev_id]
        return spaces.Box(low=np.array([-1, -1]), high=np.array([1, 1]),shape=(2,), dtype=np.float32)
        # return spaces.Discrete(15)
        
    @staticmethod
    def observation_space():
        obs_state = spaces.Box(low=-100.0,high=100.0,shape=(13,),dtype=np.float32)
        image_space = spaces.Box(low=0, high=255, shape=(128, 128, 3), dtype=np.uint8)
        return spaces.Dict({'obs_state': obs_state,'image': image_space})
    
    def get_pid_info(self):
        return self.pid_info

    def preprocess_data(self, input_data):
        lateral_dist = input_data['route']['lateral_dist']
        angle_diff = input_data['route']['angle_diff']
        route_locs = input_data['route']['route_locs'][:3].flatten()
        dist_remaining = input_data['route']['dist_remaining']
        ev_heading = input_data['route']['ev_heading']
        ev_heading = np.array([np.cos(ev_heading),np.sin(ev_heading)],dtype=np.float32)
        speed = input_data['speed']['speed_xy'][0]
        self.forward_speed = speed[0]
        ev_pos = input_data['route']['ev_pos']
        if self.post_ev_pos is None:
            self.post_ev_pos = ev_pos
        else:
            self.distence +=  np.linalg.norm(ev_pos-self.post_ev_pos)
            self.post_ev_pos = ev_pos


        self.pid_info['waypoint'] =  input_data['route']['route_points'][-3]
        self.pid_info['ev_pos'] =  input_data['route']['ev_pos']
        self.pid_info['ev_heading'] = ev_heading
        self.pid_info['forward_speed'] =  input_data['speed']['forward_speed'][0]

        

        # Fill the input queue with new elements
        # image = input_data['central_rgb']['data']

        # route_command, gps_vector = preprocess_measurements(
        #     input_data['gnss']['command'].squeeze(0),
        #     input_data['gnss']['gnss'],
        #     input_data['gnss']['target_gps'],
        #     input_data['gnss']['imu'],
        # )

        # route_command_next, gps_vector_next = preprocess_measurements(
        #     input_data['gnss']['command_next'].squeeze(0),
        #     input_data['gnss']['gnss'],
        #     input_data['gnss']['target_gps_next'],
        #     input_data['gnss']['imu'],
        # )
        
        # birdview = preprocess_birdview(torch.from_numpy(input_data['birdview']['masks']).cuda())
        # n_bits, h, w = birdview.shape
        # birdview = birdview.reshape(n_bits, -1)
        # birdview = birdview.transpose((1, 0))
        # # Convert bits to integer for storage
        # birdview = binary_to_integer(birdview, n_bits).reshape(h, w, 1)

        birdview = input_data['birdview']['rendered']
        
        # 确保所有变量都有正确的形状
        # route_command = np.array([route_command], dtype=np.float32)  # 转换为(1,)形状
        # route_command_next = np.array([route_command_next], dtype=np.float32)  # 转换为(1,)形状
        speed = np.array(speed, dtype=np.float32) if np.isscalar(speed) else speed.astype(np.float32)  # 确保是(1,)形状
        # route_plan = input_data['route_plan']['location'][::2].flatten()
        acc = input_data['control']['throttle'] if input_data['control']['throttle'] > 0 else -input_data['control']['brake']
        action = np.array([acc, input_data['control']['steer']], dtype=np.float32).flatten()
        
        # state = np.concatenate([route_command, route_plan, gps_vector, route_command_next, gps_vector_next, speed, action], axis=0)
        # state = np.concatenate([lateral_dist, angle_diff, route_locs, dist_remaining, ev_pos, ev_heading, speed, action], axis=0)
        state = np.concatenate([route_locs, speed, action])
        return {'obs_state': state,'image': birdview}

    def ttc(self,action):
        ttc_1,other_vehicle = self._env.get_ttc_1()
        # if ttc_1 > 0.2:
        #     import math
        #     alpha = 2.0
        #     acc_brake = -1.0 + 2.0 / (1 + math.exp(alpha * (min(ttc_1,3) - 0.2)))
        #     action[0]['action'][0] = min(action[0]['action'][0], acc_brake)
        return action,other_vehicle
    def step(self, action):
        ev_action = self._env.process_act(action)
        ev_action = {self._ev_id: ev_action}
        obs_dict, reward_dict, done_dict, info_dict = self._env.step(ev_action)

        state = self.preprocess_data(obs_dict[self._ev_id])
        info = info_dict[self._ev_id]
        
        obs = {}
        obs["is_first"] = False
        obs["is_last"] = bool(done_dict[self._ev_id])
        obs["collision"] = info['step_penalty']
        obs["is_terminal"] = bool(done_dict[self._ev_id])
        obs["obs_state"] = state["obs_state"]
        obs["image"] = state['image']
        return obs, reward_dict[self._ev_id], done_dict[self._ev_id], info_dict[self._ev_id]
    
    def reset(self):
        # print(self.distence)
        self.distence = 0
        self.post_ev_pos = None
        # inventory will be added in _obs
        self._inventory = {}
        self._max_inventory = None
        
        obs_dict = self._env.reset()
        state = self.preprocess_data(obs_dict[self._ev_id])
        obs = {}
        obs["is_first"] = True
        obs["is_last"] = False
        obs["is_terminal"] = False
        obs["collision"] = 0
        obs["obs_state"] = state["obs_state"]
        obs["image"] = state["image"]
        return obs
    def set_evaluation(self,evaluation=False):
        self._env.set_evaluation(evaluation)

    # def get_msgs(self):
    #     ego_pos = self._env.ego_pos
    #     ego_v = self._env.v_t
    #     ego_head = self._env.ego_head
    #     waypoints = self._env.waypoints
    #     wp_num = self._env.record_wp_num
    #     pos_tag = self._env.pos_tag
    #     P_actors = self._env.P_actors
    #     actor_dist = self._env.actor_dist
    #     return ego_pos, ego_v, ego_head, waypoints, wp_num, pos_tag, P_actors, actor_dist

    # def change_evaluation(self, tag):
    #     self._env.change_evaluation(tag)
    
    # def save_evaluation_test(self,times,path):
    #     data = {
    #         # evaluation
    #         'all_time':times,
    #         'drive_all_long':self._env.drive_all_long,
    #         'collision_all':self._env.collision_all,
    #         'collision_inter':self._env.collision_inter,
    #         'collision_outer':self._env.collision_outer,
    #         'OutOfLane':self._env.OutOfLane,
    #         'all_traj':self._env.all_traj,
    #         'done_type':self._env.done_type,
    #         'speed_eval':self._env.speed_eval,
    #         'acc_eval':self._env.acc_eval,
    #         'dyaw_dt_t':self._env.dyaw_dt_t,
    #         }
    #     torch.save(data,path)

  