import math
import numpy as np

from collections import deque
import torch
from torch import distributions as torchd

def get_heading(angles):
  return np.array([np.cos(angles), np.sin(angles)])

def vec_decompose(vec_to_be_decomposed, direction):
  assert vec_to_be_decomposed.shape[0] == 2, direction.shape[0] == 2
  lon_scalar = np.inner(vec_to_be_decomposed, direction)
  lat_vec = vec_to_be_decomposed - lon_scalar * direction
  lat_scalar = np.linalg.norm(lat_vec) * np.sign(lat_vec[0] * direction[1] -
                                                  lat_vec[1] * direction[0])
  return np.array([lon_scalar, lat_scalar], dtype=np.float32)

def location_to_xy(point):
  return np.array([point.x,point.y])

def init_controller(FPS,is_use_long):
    """
    Controller initialization.
    dt -- time difference between physics control in seconds.
    This is can be fixed from server side
    using the arguments -benchmark -fps=F, since dt = 1/F
    target_speed -- desired cruise speed in km/h
    min_distance -- minimum distance to remove waypoint from queue
    lateral_dict -- dictionary of arguments to setup the lateral PID controller
                        {'K_P':, 'K_D':, 'K_I':, 'dt'}
    longitudinal_dict -- dictionary of arguments to setup the longitudinal PID controller
                        {'K_P':, 'K_D':, 'K_I':, 'dt'}
    """
    # Default parameters
    args_lat_hw_dict = {'K_P': 0.75,'K_D': 0.02,'K_I': 0.4,'dt': 1.0 / FPS}
    args_lat_city_dict = {'K_P': 0.40,'K_D': 0.02,'K_I': 0.5,'dt': 1.0 / FPS}
    args_long_hw_dict = {'K_P': 0.60,'K_D': 0.024,'K_I': 0.032,'dt': 1.0 / FPS}
    args_long_city_dict = {'K_P': 0.55,'K_D': 0.05,'K_I': 0.07,'dt': 1.0 / FPS}
    
    if is_use_long:
        return args_long_city_dict
    else:
        return args_lat_city_dict
    
class PIDLongitudinalController():
    """
    PIDLongitudinalController implements longitudinal control using a PID.
    """
    def __init__(self, K_P=1.0, K_D=0.0, K_I=0.0, dt=0.03):
        """
        Constructor method.
            :param K_P: Proportional term
            :param K_D: Differential term
            :param K_I: Integral term
            :param dt: time differential in seconds
        """
        self._k_p = K_P
        self._k_d = K_D
        self._k_i = K_I
        self._dt = dt
        self._error_buffer = deque(maxlen=10)

    def run_step(self, target_speed, current_speed):
        """
        Execute one step of longitudinal control to reach a given target speed.

            :param target_speed: target speed in Km/h
            :param debug: boolean for debugging
            :return: throttle control
        """
        return self._pid_control(target_speed, current_speed)

    def _pid_control(self, target_speed, current_speed):
        """
        Estimate the throttle/brake of the vehicle based on the PID equations
            :param target_speed:  target speed in Km/h
            :param current_speed: current speed of the vehicle in Km/h
            :return: throttle/brake control
        """
        error = target_speed - current_speed
        self._error_buffer.append(error)

        if len(self._error_buffer) >= 2:
            _de = (self._error_buffer[-1] - self._error_buffer[-2]) / self._dt
            _ie = sum(self._error_buffer) * self._dt
        else:
            _de = 0.0
            _ie = 0.0

        return np.clip((self._k_p * error) + (self._k_d * _de) + (self._k_i * _ie), -1.0, 0.99)

class PIDLateralController():
    """
    PIDLateralController implements lateral control using a PID.
    """
    def __init__(self, K_P=1.0, K_D=0.0, K_I=0.0, dt=0.03):
        """
        Constructor method.
            :param K_P: Proportional term
            :param K_D: Differential term
            :param K_I: Integral term
            :param dt: time differential in seconds
        """
        self._k_p = K_P
        self._k_d = K_D
        self._k_i = K_I
        self._dt = dt
        self._e_buffer = deque(maxlen=10)

    def run_step(self, waypoint,cur_pos,cur_headind):
        """
        Execute one step of lateral control to steer
        the vehicle towards a certain waypoin.
            :param waypoint: target waypoint
            :return: steering control in the range [-1, 1] where:
            -1 maximum steering to left
            +1 maximum steering to right
        """
        # return self._pid_control(waypoint, self._vehicle.get_transform())
        return self._pid_control(waypoint, cur_pos, cur_headind)

    def _pid_control(self, waypoint, cur_pos,cur_heading):
        """
        Estimate the steering angle of the vehicle based on the PID equations
            :param waypoint: target waypoint
            :param vehicle_transform: current transform of the vehicle
            :return: steering control in the range [-1, 1]
        """
        # v_begin = cur_pos[0:2]
        # v_end = v_begin[0:2] + get_heading(math.radians(cur_pos[2]))
        # v_end = v_begin + carla.Location(x=math.cos(math.radians(vehicle_transform.rotation.yaw)),
        #                                  y=math.sin(math.radians(vehicle_transform.rotation.yaw)))

        # v_vec = np.array([cur_heading[0][0], cur_heading[0][1], 0.0])
        # v_vec = v_end - v_begin
        v_vec = np.append(cur_heading,0.0) # get_heading(math.radians(cur_pos[2]))
        w_vec = np.append(waypoint[0:2] -  cur_pos[0:2],0.0) #v_begin 
        # np.array([waypoint.transform.location.x -
        #                   v_begin.x, waypoint.transform.location.y -
        #                   v_begin.y, 0.0])
        # w_vec = np.array(w_vec + [0.0])
        _dot = math.acos(np.clip(np.dot(w_vec, v_vec) /
                                 (np.linalg.norm(w_vec) * np.linalg.norm(v_vec)), -1.0, 1.0))

        _cross = np.cross(v_vec, w_vec)

        if _cross[2] < 0:
            _dot *= -1.0

        self._e_buffer.append(_dot)
        if len(self._e_buffer) >= 2:
            _de = (self._e_buffer[-1] - self._e_buffer[-2]) / self._dt
            _ie = sum(self._e_buffer) * self._dt
        else:
            _de = 0.0
            _ie = 0.0

        return np.clip((self._k_p * _dot) + (self._k_d * _de) + (self._k_i * _ie), -1.0, 0.99)

class IDM:
    def __init__(self,FPS):
        self.s0 = 0.5 # 拥挤距离
        self.v0 = 20 # m/s 期望速度
        self.zeta = 4 # 加速度系数
        self.a = 10  # 最大加速度
        self.b = 2.0 # 设计减速度
        self.T = 1 # 安全时距
        self.FPS = FPS
        self.args_longitudinal = init_controller(FPS,is_use_long=True)
        self.long_controller = PIDLongitudinalController(**self.args_longitudinal)
        
    def s_star(self,v_t,delta_v):
        return self.s0 + v_t * self.T + v_t * delta_v / (2 * math.sqrt(self.a * self.b))

     # np.inf if state_info["P5"][4] == 0 else  state_info["P5"][4]

    def acc_IDM(self,v_t=0.0, delta_v=0.0, delta_s=20.0):
        s_star = self.s_star(v_t, delta_v)
        acc_ = self.a * (1 - math.pow(v_t / self.v0, self.zeta) - math.pow(s_star / (delta_s+1e-5), 2))
        return acc_
    
    def cal_target_speed(self, v_t = 0.0, delta_v=0.0, delta_s=20.0):
        acc_ = self.acc_IDM(v_t, delta_v, delta_s)
        # print("cal acc: ",acc_)
        target_v = v_t + acc_ / self.FPS
        if target_v > 8.0:
            target_v = 8.0
        target_acc = self.long_controller.run_step(target_v,v_t)
        return target_acc


class Latcontroller:
    def __init__(self,FPS):
        self.FPS = FPS
        self.args_lateral = init_controller(FPS,is_use_long=False)
        self.lat_controller = PIDLateralController(**self.args_lateral)
        self.max_steer = 0.5
        self.past_steering = 0.0
    def get_lat_control(self,target_points,ego_pos,ego_head):
        ego_heading = get_heading(math.radians(ego_head))
        current_steering = self.lat_controller.run_step(target_points, ego_pos,ego_heading)
        current_steering = np.clip(current_steering, self.past_steering - 0.1, self.past_steering + 0.1)
        current_steering = np.clip(current_steering, -self.max_steer, self.max_steer)
        self.past_steering = current_steering
        return current_steering
    

class RuleController:
    def __init__(self):
        FPS = 20
        self.idm = IDM(FPS)
        self.lat = Latcontroller(FPS)
    
    def update(self,env):
        self.ego_pos,self.ego_v,self.ego_head, \
            self.waypoints, self.wp_num, self.pos_tag,\
                self.P_actors,self.actor_dist=  env.get_msgs()

    def cal_ego_taget_point(self,delta_len):
        for i in range(self.wp_num,len(self.waypoints)):
            target_point = self.waypoints[i]
            delta_x = target_point[0] - self.ego_pos[0]
            delta_y = target_point[1] - self.ego_pos[1]
            head = [math.cos(self.ego_pos[2]*np.pi/180),math.sin(self.ego_pos[2]*np.pi/180)]
            delta_theta = delta_x*head[0] + delta_y*head[1]
            delta_dis = math.sqrt(delta_x**2 + delta_y**2)
            if delta_theta > 0 and delta_dis > delta_len:
                return target_point,i
        return self.waypoints[-1],len(self.waypoints)-1

    def get_delta(self):
        if self.pos_tag == "insert":
            idxs = [5,6,1,0]
        elif self.pos_tag == "insert_road":
            idxs = [5,6,8,7]
        else:
            idxs = [5,6]
        for idx in idxs:
            if self.P_actors[idx] != None:
                v_t = self.P_actors[idx].get_velocity()
                ego_head = get_heading(math.radians(self.ego_pos[2]))
                delta_dis = self.actor_dist[idx]
                delta_v = vec_decompose(location_to_xy(v_t), ego_head)-self.ego_v
                return delta_dis,delta_v[0]
        return 20, -self.ego_v[0]

    def get_control(self,env):
        self.update(env)
        target_point,_ = self.cal_ego_taget_point(6.0)
        delta_s,delta_v = self.get_delta()
        target_acc = self.idm.cal_target_speed(self.ego_v[0],delta_v,delta_s)
        target_steer = self.lat.get_lat_control(target_point,self.ego_pos,self.ego_pos[2])
        return [target_acc,target_steer]

class PIDController:
    def __init__(self,FPS=10):
        self.FPS = FPS
        self.args_longitudinal = init_controller(FPS,is_use_long=True)
        self.args_lateral = init_controller(FPS,is_use_long=False)
        self.long_controller = PIDLongitudinalController(**self.args_longitudinal)
        self.lat_controller = PIDLateralController(**self.args_lateral)
        self.max_steer = 0.5
        self.past_steering = 0.0
        self.target_speed = 8.0

    def get_control(self, env):
        return self.get_control_from_info(env.get_pid_info())

    def get_control_from_info(self, pid_info):
        '''PID/IDM control for one env, from its `get_pid_info()` dict.

        Keeping this separate from `get_control(env)` is what lets one process
        drive several envs (the infos can be fetched in parallel, the control
        computation stays local).
        '''
        ev_speed = pid_info['forward_speed']
        ev_pos = pid_info['ev_pos']
        ev_head = pid_info['ev_heading']
        waypoint = pid_info['waypoint']
        target_acc = self.long_controller.run_step(self.target_speed, ev_speed)
        target_steer = self.lat_controller.run_step(waypoint, ev_pos, ev_head)
        return [target_acc, target_steer]

    def reset(self):
        '''Clear PID memory for one env (called when that env resets).'''
        self.long_controller._error_buffer.clear()
        self.lat_controller._e_buffer.clear()
        self.past_steering = 0.0
    

class RuleAgent:
    def __init__(self, env, acts=None, config=None, agent = None):
        self.rule = PIDController()
        self._agent = agent
        self.env = env
        self.random_actor = torchd.independent.Independent(
            torchd.uniform.Uniform(
                torch.Tensor([-1,-1]).repeat(1, 1),
                torch.Tensor([1,1]).repeat(1, 1),
            ),
            1,
        )

    def agent(self,o=None, d=None, s=None, training=None):
        if self._agent is not None:
            self._agent.update_step()
        action = torch.tensor(self.rule.get_control(self.env), dtype=torch.float32).reshape(1, -1)
        logprob = self.random_actor.log_prob(action)
        # action[0][1] *= 2
        return {"action": action, "logprob": logprob}, None
from stable_baselines3.common.vec_env import VecEnv

class RuleAgentv2:
    def __init__(self, env, discrete: bool = False):
        self.env = env
        self.discrete = discrete

        self.is_vec_env = isinstance(env, VecEnv)
        self.num_envs = env.num_envs if self.is_vec_env else 1

        self.rules = [PIDController() for _ in range(self.num_envs)]

        # batch_shape 为空，event_shape=(2,)
        # 输入 (N, 2) 时，log_prob 输出 (N,)
        self.random_actor = torchd.Independent(
            torchd.Uniform(
                low=torch.tensor([-1.0, -1.0], dtype=torch.float32),
                high=torch.tensor([1.0, 1.0], dtype=torch.float32),),1,)
        self.discrete_steer = np.array([-0.2, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2],dtype=np.float32,)
        self.discrete_acc = np.array([-1.0, -0.5, 0.0, 0.5, 1.0], dtype=np.float32,)

        self.n_steer = len(self.discrete_steer)
        self.n_acc = len(self.discrete_acc)

    def _normalize_control(self, control) -> np.ndarray:
        control = np.asarray(control, dtype=np.float32).reshape(-1)
        return control

    def _get_continuous_actions(self) -> np.ndarray:
        if not self.is_vec_env:
            control = self.rules[0].get_control(self.env)
            return self._normalize_control(control)[None, :]

        # DummyVecEnv 可以直接访问内部 env
        if hasattr(self.env, "envs"):
            controls = [self._normalize_control(self.rules[i].get_control(self.env.envs[i])) for i in range(self.num_envs)]
            return np.stack(controls, axis=0)

        if hasattr(self.env, "env_method"):
            controls = self.env.env_method("get_rule_control")
            controls = [self._normalize_control(control) for control in controls]
            return np.stack(controls, axis=0)

        raise TypeError(
            f"不支持的向量环境类型：{type(self.env).__name__}。"
            "该环境既没有 envs，也没有 env_method。"
        )

    @torch.no_grad()
    def agent(self,):
        continuous_actions = self._get_continuous_actions()
        action_tensor = torch.as_tensor(continuous_actions,dtype=torch.float32,)
        logprobs = (self.random_actor.log_prob(action_tensor).cpu().numpy().astype(np.float32))
        if self.discrete:
            actions = np.asarray([self.continuous_to_discrete(action) for action in continuous_actions],dtype=np.int64,)
        else:
            actions = continuous_actions

        # VecEnv 必须保留批次维度
        if self.is_vec_env:
            return actions, logprobs

        # 普通环境去掉最外层 env 维度
        if self.discrete:
            single_action = int(actions[0])
        else:
            single_action = actions[0]

        single_logprob = float(logprobs[0])

        return single_action, single_logprob
    
    def continuous_to_discrete(self, continuous_act):
        """
        将连续动作 [acc, steer] 转换为离散索引。
        原理：寻找列表中与当前值差距最小的那个值的索引。
        """
        # 确保输入是 numpy 数组
        if isinstance(continuous_act, torch.Tensor):
            continuous_act = continuous_act.cpu().detach().numpy().flatten()
        
        acc_val = continuous_act[0]
        steer_val = continuous_act[1]

        # 1. 找到 acc 在 discrete_acc 中最近的索引
        # np.abs(array - value).argmin() 返回差值绝对值最小的索引
        acc_idx = (np.abs(self.discrete_acc - acc_val)).argmin()

        # 2. 找到 steer 在 discrete_steer 中最近的索引
        steer_idx = (np.abs(self.discrete_steer - steer_val)).argmin()

        # 3. 组合索引 (逆向公式: index = acc_idx * n_steer + steer_idx)
        action_index = acc_idx * self.n_steer + steer_idx
        
        return int(action_index)
    


class RuleAgentMulti:
    """Rule (PID) agent driving N environments at once.

    `envs` is a list of either full env objects (dreamer's `Damy`) or
    `utils.parallel.Parallel` proxies.  Each env keeps its own PID controller,
    which is what the single-env `RuleAgent` cannot do: it always commands the
    same action to every env and only ever reads one `get_pid_info()`.

    The returned dict matches what `utils/tools.py:simulate()` expects from an
    agent: {"action": (N, 2) tensor, "logprob": (N,) tensor}, state None.
    """

    def __init__(self, envs, target_speed=7.0, fps=None, discrete=False):
        self.envs = envs if isinstance(envs, list) else list(envs)
        self.num_envs = len(self.envs)
        self.discrete = discrete
        if fps is None:
            try:
                from envs.carla_gym.utils.constants import CARLA_FPS as fps
            except Exception:
                fps = 25
        self.fps = fps
        self.rules = [PIDController(FPS=self.fps) for _ in range(self.num_envs)]
        for rule in self.rules:
            rule.target_speed = float(target_speed)
        self.random_actor = torchd.independent.Independent(
            torchd.uniform.Uniform(
                torch.Tensor([-1, -1]).repeat(1, 1),
                torch.Tensor([1, 1]).repeat(1, 1),
            ),
            1,
        )

    def _pid_infos(self):
        # dispatch first, collect after: with Parallel envs this overlaps the
        # RPC round-trips of all simulators instead of serialising them
        pending = [env.get_pid_info() for env in self.envs]
        return [p() if callable(p) else p for p in pending]

    def reset_env(self, idx):
        if 0 <= idx < self.num_envs:
            self.rules[idx].reset()

    @torch.no_grad()
    def agent(self, obs=None, done=None, state=None, training=None):
        if done is not None:
            done_arr = np.asarray(done).reshape(-1)
            for i, flag in enumerate(done_arr[: self.num_envs]):
                if bool(flag):
                    self.rules[i].reset()
        infos = self._pid_infos()
        actions = np.stack(
            [np.asarray(rule.get_control_from_info(info), dtype=np.float32)
             for rule, info in zip(self.rules, infos)],
            axis=0,
        )
        action = torch.as_tensor(actions, dtype=torch.float32)
        logprob = self.random_actor.log_prob(action)
        return {"action": action, "logprob": logprob}, None
