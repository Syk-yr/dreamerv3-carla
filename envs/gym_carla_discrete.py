from ast import Dict
import gym
import numpy as np
import cv2
import carla

eval_num_zombie_vehicles = {
    'Town01': 120,
    'Town02': 70,
    'Town03': 70,
    'Town04': 150,
    'Town05': 120,
    'Town06': 120
}
eval_num_zombie_walkers = {
    'Town01': 120,
    'Town02': 70,
    'Town03': 70,
    'Town04': 80,
    'Town05': 120,
    'Town06': 80
}
from envs.carla_gym.utils import server_utils
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.utils import set_random_seed
from omegaconf import DictConfig, OmegaConf
from envs.carla_gym.utils import config_utils
import datetime

def ttc(ttc_1, acc):
    if ttc_1 > 0.2:
        import math
        alpha = 2.0
        acc_brake = -1.0 + 2.0 / (1 + math.exp(alpha * (min(ttc_1,3) - 0.2)))
        acc = min(acc, acc_brake)
    return acc

def create_env(cfg, if_dummy=False):
    # if cfg.kill_running:
    #     server_utils.kill_carla()
    agent_name = cfg.actors[cfg.ev_id].agent
    OmegaConf.save(config=cfg.agent[agent_name], f='config_agent.yaml')
    cfg_agent = OmegaConf.load('config_agent.yaml')
    set_random_seed(cfg.seed, using_cuda=True)

    # start carla servers
    server_manager = server_utils.CarlaServerManager(cfg.carla_sh_path, port=cfg.port, configs=cfg.train_envs)
    server_manager.start()

    obs_configs = {cfg.ev_id: OmegaConf.to_container(cfg_agent.obs_configs)}
    reward_configs = {cfg.ev_id: OmegaConf.to_container(cfg.actors[cfg.ev_id].reward)}
    terminal_configs = {cfg.ev_id: OmegaConf.to_container(cfg.actors[cfg.ev_id].terminal)}

    # env wrapper
    EnvWrapper = config_utils.load_entry_point(cfg_agent.env_wrapper.entry_point)
    wrapper_kargs = cfg_agent.env_wrapper.kwargs

    config_utils.check_h5_maps(cfg.train_envs, obs_configs, cfg.carla_sh_path)

    def env_maker(config):
        env = gym.make(config['env_id'], obs_configs=obs_configs, reward_configs=reward_configs,
                       terminal_configs=terminal_configs, host='localhost', port=config['port'],
                       seed=cfg.seed, no_rendering=False, **config['env_configs'])
        env = EnvWrapper(env, **wrapper_kargs)
        return env
    
    if if_dummy:
        if cfg.dummy or len(server_manager.env_configs) == 1:
            env = DummyVecEnv([lambda config=config: env_maker(config) for config in server_manager.env_configs])
        elif len(server_manager.env_configs) > 1:
            env = SubprocVecEnv([lambda config=config: env_maker(config) for config in server_manager.env_configs])
        return env
    else:
        return env_maker(server_manager.env_configs[0])

discrete_steer = [-0.2, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2]
discrete_acc = [-1, -0.5, 0.0, 0.5, 1.0]

class RlBirdviewWrapper(gym.Wrapper):
    def __init__(self, env, input_states=[], acc_as_action=False, discrete=False,only_image=False):
        assert len(env.obs_configs) == 1
        self._ev_id = list(env.obs_configs.keys())[0]
        self._masks = env.obs_configs[self._ev_id]['birdview']['masks']
        self._input_states = input_states
        self._acc_as_action = acc_as_action
        self._render_dict = {}
        self.pid_info = {}
        self.last_steer = 0
        self.discrete = discrete
        self.only_image = only_image
        self.use_ttc = True
        

        state_spaces = []
        if 'speed' in self._input_states:
            state_spaces.append(env.observation_space[self._ev_id]['speed']['speed_xy'])
        if 'speed_limit' in self._input_states:
            state_spaces.append(env.observation_space[self._ev_id]['control']['speed_limit'])
        if 'control' in self._input_states:
            state_spaces.append(env.observation_space[self._ev_id]['control']['throttle'])
            state_spaces.append(env.observation_space[self._ev_id]['control']['steer'])
            state_spaces.append(env.observation_space[self._ev_id]['control']['brake'])
            state_spaces.append(env.observation_space[self._ev_id]['control']['gear'])
        if 'acc_xy' in self._input_states:
            state_spaces.append(env.observation_space[self._ev_id]['velocity']['acc_xy'])
        if 'vel_xy' in self._input_states:
            state_spaces.append(env.observation_space[self._ev_id]['velocity']['vel_xy'])
        if 'vel_ang_z' in self._input_states:
            state_spaces.append(env.observation_space[self._ev_id]['velocity']['vel_ang_z'])

        state_low = np.concatenate([s.low for s in state_spaces])
        state_high = np.concatenate([s.high for s in state_spaces])

        if self._masks:
            image_obs = env.observation_space[self._ev_id]['birdview']['masks']
        else:
            image_obs = env.observation_space[self._ev_id]['birdview']['rendered']
        if self.only_image:
            env.observation_space = gym.spaces.Dict({'image': image_obs})
        else:
            env.observation_space = gym.spaces.Dict({
                'state': gym.spaces.Box(low=state_low, high=state_high, dtype=np.float32),
                'image':  image_obs})
        

        if self._acc_as_action:
            if self.discrete:
                self.n_steer = len(discrete_steer)
                self.n_acc = len(discrete_acc)
                env.action_space = gym.spaces.Discrete(self.n_steer * self.n_acc)
            else:
                # act: acc(throttle/brake), steer
                env.action_space = gym.spaces.Box(low=np.array([-1, -1]), high=np.array([1, 1]), dtype=np.float32)
        else:
            # act: throttle, steer, brake
            env.action_space = gym.spaces.Box(low=np.array([0, -1, 0]), high=np.array([1, 1, 1]), dtype=np.float32)
        timestamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        self.id = f"{timestamp}"
        super(RlBirdviewWrapper, self).__init__(env)

        self.eval_mode = False
        

    def reset(self):
        self.env.set_task_idx(np.random.choice(self.env.num_tasks))
        self.last_steer = 0
        if self.eval_mode:
            self.env._task['num_zombie_vehicles'] = eval_num_zombie_vehicles[self.env._carla_map]
            self.env._task['num_zombie_walkers'] = eval_num_zombie_walkers[self.env._carla_map]
            for ev_id in self.env.ev_handler._terminal_configs:
                self.env.ev_handler._terminal_configs[ev_id]['kwargs']['eval_mode'] = True
        else:
            for ev_id in self.env.ev_handler._terminal_configs:
                self.env.ev_handler._terminal_configs[ev_id]['kwargs']['eval_mode'] = False

        obs_ma = self.env.reset()
        action_ma = {self._ev_id: carla.VehicleControl(manual_gear_shift=True, gear=1)}
        obs_ma, _, _, _ = self.env.step(action_ma)
        action_ma = {self._ev_id: carla.VehicleControl(manual_gear_shift=False)}
        obs_ma, _, _, _ = self.env.step(action_ma)

        snap_shot = self.env.world.get_snapshot()
        self.env._timestamp = {
            'step': 0,
            'frame': 0,
            'relative_wall_time': 0.0,
            'wall_time': snap_shot.timestamp.platform_timestamp,
            'relative_simulation_time': 0.0,
            'simulation_time': snap_shot.timestamp.elapsed_seconds,
            'start_frame': snap_shot.timestamp.frame,
            'start_wall_time': snap_shot.timestamp.platform_timestamp,
            'start_simulation_time': snap_shot.timestamp.elapsed_seconds
        }
        self.pid_info = self.update_pid_info(obs_ma[self._ev_id])
        obs = self.process_obs(obs_ma[self._ev_id], self._input_states, masks=self._masks,only_image=self.only_image)
        obs = self.update_obs(obs, is_first=True, done = False, info = {'step_penalty':0})

        self._render_dict['prev_obs'] = obs
        self._render_dict['prev_im_render'] = obs_ma[self._ev_id]['birdview']['rendered']
        timestamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        self.id = f"{timestamp}"
        return obs

    def get_pid_info(self):
        return self.pid_info
    
    def rand_act(self):
        return np.array([self.action_space.sample()])
    
    @staticmethod
    def update_pid_info(obs):
        pid_info = {}
        ev_heading = obs['route']['ev_heading']
        ev_heading = np.array([np.cos(ev_heading),np.sin(ev_heading)],dtype=np.float32)
        pid_info['waypoint'] =  obs['route']['route_points'][-3]
        pid_info['ev_pos'] =  obs['route']['ev_pos']
        pid_info['ev_heading'] = ev_heading
        pid_info['forward_speed'] =  obs['speed']['forward_speed'][0]
        return pid_info

    @staticmethod
    def update_obs(obs, is_first, done, info):
        obs["is_first"] = is_first
        obs["is_last"] = bool(done)
        obs["collision"] = info['step_penalty']
        obs["is_terminal"] = bool(done)
        return obs

    def step(self, action):
        ttc_1,other_vehicle = self.env.get_ttc_1() if self.use_ttc else (None, None)
        if isinstance(action, dict):
            action = action['action']
        # action,other_vehicle = self.ttc(action)
        action[1] = 0.5 * action[1] / 4 + 0.5 * self.last_steer
        self.last_steer = action[1]
        if self.discrete:
            action = self.process_discrete(action)
        action_ma = {self._ev_id: self.process_act(action, self._acc_as_action, ttc_1=ttc_1)}

        obs_ma, reward_ma, done_ma, info_ma = self.env.step(action_ma)
        self.pid_info = self.update_pid_info(obs_ma[self._ev_id])
        obs = self.process_obs(obs_ma[self._ev_id], self._input_states, masks=self._masks,only_image=self.only_image)
        reward = reward_ma[self._ev_id]
        done = done_ma[self._ev_id]
        info = info_ma[self._ev_id]
        # trunc = info_ma[self._ev_id]['timeout']
        obs = self.update_obs(obs, is_first=False, done = done, info = info)

        self._render_dict = {
            'timestamp': self.env.timestamp,
            'obs': self._render_dict['prev_obs'],
            'prev_obs': obs,
            'im_render': self._render_dict['prev_im_render'],
            'prev_im_render': obs_ma[self._ev_id]['birdview']['rendered'],
            'action': action,
            'reward_debug': info['reward_debug'],
            'terminal_debug': info['terminal_debug']
        }
        return obs, reward, done, info

    def render(self, mode='human'):
        '''
        train render: used in train_rl.py
        '''
        self._render_dict['action_value'] = self.action_value
        self._render_dict['action_log_probs'] = self.action_log_probs
        self._render_dict['action_mu'] = self.action_mu
        self._render_dict['action_sigma'] = self.action_sigma
        return self.im_render(self._render_dict)



    @staticmethod
    def im_render(render_dict):
        im_birdview = render_dict['im_render']
        h, w, c = im_birdview.shape
        im = np.zeros([h, w*2, c], dtype=np.uint8)
        im[:h, :w] = im_birdview

        action_str = np.array2string(render_dict['action'], precision=2, separator=',', suppress_small=True)
        mu_str = np.array2string(render_dict['action_mu'], precision=2, separator=',', suppress_small=True)
        sigma_str = np.array2string(render_dict['action_sigma'], precision=2, separator=',', suppress_small=True)
        state_str = np.array2string(render_dict['obs']['state'], precision=2, separator=',', suppress_small=True)

        txt_t = f'step:{render_dict["timestamp"]["step"]:5}, frame:{render_dict["timestamp"]["frame"]:5}'
        im = cv2.putText(im, txt_t, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        txt_1 = f'a{action_str} v:{render_dict["action_value"]:5.2f} p:{render_dict["action_log_probs"]:5.2f}'
        im = cv2.putText(im, txt_1, (3, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        txt_2 = f's{state_str}'
        im = cv2.putText(im, txt_2, (3, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

        txt_3 = f'a{mu_str} b{sigma_str}'
        im = cv2.putText(im, txt_3, (w, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        for i, txt in enumerate(render_dict['reward_debug']['debug_texts'] +
                                render_dict['terminal_debug']['debug_texts']):
            im = cv2.putText(im, txt, (w, (i+2)*12), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        return im

    @staticmethod
    def process_obs(obs, input_states, train=True, masks=True,only_image=True):
        state_list = []
        if 'speed' in input_states:
            state_list.append(obs['speed']['speed_xy'])
        if 'speed_limit' in input_states:
            state_list.append(obs['control']['speed_limit'])
        if 'control' in input_states:
            state_list.append(obs['control']['throttle'])
            state_list.append(obs['control']['steer'])
            state_list.append(obs['control']['brake'])
            state_list.append(obs['control']['gear']/5.0)
        if 'acc_xy' in input_states:
            state_list.append(obs['velocity']['acc_xy'])
        if 'vel_xy' in input_states:
            state_list.append(obs['velocity']['vel_xy'])
        if 'vel_ang_z' in input_states:
            state_list.append(obs['velocity']['vel_ang_z'])

        state = np.concatenate(state_list)
        if masks:
            birdview = obs['birdview']['masks']
        else:
            birdview = obs['birdview']['rendered']

        if not train:
            birdview = np.expand_dims(birdview, 0)
            state = np.expand_dims(state, 0)
        
        if only_image:
            obs_dict = {'image': birdview,}
        else:
            obs_dict = {
                'state': state.astype(np.float32),
                'image': birdview,
            }
        return obs_dict

    @staticmethod
    def process_act(action, acc_as_action, train=True, ttc_1=None):
        if not train:
            action = action[0]
        if acc_as_action:
            acc, steer = action.astype(np.float32)
            acc = ttc(ttc_1, acc) if ttc_1 is not None else acc
            if acc >= 0.0:
                throttle = acc
                brake = 0.0
            else:
                throttle = 0.0
                brake = np.abs(acc)
        else:
            throttle, steer, brake = action.astype(np.float32)

        throttle = np.clip(throttle, 0, 1)
        steer = np.clip(steer, -1, 1)
        brake = np.clip(brake, 0, 1)
        control = carla.VehicleControl(throttle=throttle, steer=steer, brake=brake)
        return control
    
    def process_discrete(self,action):
        if isinstance(action, np.ndarray):
            return action
        acc = discrete_acc[action // self.n_steer]
        steer = discrete_steer[action % self.n_steer]
        return np.array([acc,steer],dtype=np.float32)