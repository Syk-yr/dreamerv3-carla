from ast import Dict
import atexit
import os
import time as _time
from functools import partial
from utils.parallel import Parallel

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
import math
import torch

def env_configs_from_cfg(cfg):
    """Per-simulator configs (env_id / port / gpu / env_configs) for cfg.train_envs.

    Ports are assigned exactly as the vectorised path did: cfg.port, +5, +10, ...
    """
    manager = server_utils.CarlaServerManager(
        cfg.carla_sh_path, port=cfg.port, configs=cfg.train_envs
    )
    return manager.env_configs


def _wait_carla_ready(port, timeout=180.0, interval=2.0, no_rendering=False, check_running=None):
    """Block until the simulator behind `port` answers RPC.

    CarlaServerManager.start() only sleeps a fixed 5s; a cold start can take
    longer, and a server that failed to come up would otherwise surface as a
    60s client timeout deep inside gym.make().
    """
    deadline = _time.time() + timeout
    waited = 0.0
    while _time.time() < deadline:
        if check_running is not None:
            check_running(port)
        try:
            # A client created before the RPC listener is ready may remain
            # disconnected even after the next server has finished loading.
            client = carla.Client("localhost", int(port))
            client.set_timeout(5.0)
            client.get_server_version()
            if no_rendering:
                world = client.get_world()
                settings = world.get_settings()
                settings.no_rendering_mode = True
                # Suspend this idle world while the other servers start.
                settings.synchronous_mode = True
                world.apply_settings(settings)
            print(f"[carla] port {port} RPC ready after {waited:.0f}s (no_rendering={no_rendering})", flush=True)
            return
        except RuntimeError:
            _time.sleep(interval)
            waited += interval
    raise RuntimeError(f"CARLA on port {port} not ready after {timeout:.0f}s")


def _no_rendering_from_cfg(cfg, obs_configs):
    no_rendering = cfg.get('no_rendering', False)
    if not isinstance(no_rendering, bool):
        raise ValueError('no_rendering must be true or false')
    if no_rendering and any(obs['module'].startswith('camera.') for actor_obs in obs_configs.values() for obs in actor_obs.values()):
        raise ValueError('Camera observations require no_rendering=false')
    return no_rendering


class CarlaTrainingEnv:
    """Restart only the failed training server. Never retry an uncertain action."""

    def __init__(self, factory, manager, port):
        self._factory, self._manager, self._port = factory, manager, port
        self._env = self._worker(factory)
        self._restarts = 0

    @staticmethod
    def _worker(factory):
        # Keep gym.make() and Town12 loading inside the monitored future.
        return Parallel(factory, "process", methods=("prepare", "reset", "step"))

    def __getattr__(self, name):
        return getattr(self._env, name)

    def prepare(self, global_step=0):
        return self._submit("prepare", global_step)

    def reset(self, global_step=0):
        return self._submit("reset", global_step)

    def step_train(self, action, global_step):
        """A lost frame returns None so the collector can discard this episode."""
        return self._submit("step", global_step, action)

    def _wait_scene(self, pending):
        # Poll the same request. A dead UE4 process cannot answer load_world,
        # but a live server may legitimately need minutes to load a large map.
        for _ in range(0, 300, 2):
            try:
                return pending(timeout=2)
            except TimeoutError:
                self._manager.check_running(self._port)
        raise TimeoutError(f"CARLA scene on port {self._port} not ready after 300s")

    def _submit(self, method, step, action=None):
        # Dispatch now, wait only when this slot is needed by the collector.
        try:
            if method == "step":
                pending = self._env.step(action)
            else:
                pending = getattr(self._env, method)(global_step=step)
        except Exception as exc:
            return self._recover(method, step, exc)

        def wait():
            try:
                if method != "step":
                    return self._wait_scene(pending)
                # CARLA normally times out in 60s. Also bound a wedged client.
                result = pending(timeout=90)
            except Exception as exc:
                return self._recover(method, step, exc)()
            if result is None:
                raise RuntimeError("CARLA step returned no transition")
            self._restarts = 0
            return result

        return wait

    def _recover(self, method, step, exc):
        # Parallel serializes worker errors as traceback strings. Only inspect
        # the last exception. Never replay a step or hide configuration errors.
        reason = str(exc).strip().split("\n")[-1] or type(exc).__name__
        timed_out = "time-out of" in reason and "waiting for the simulator" in reason
        disconnected = (isinstance(exc, (EOFError, ConnectionError, TimeoutError))
                        or reason == "Lost connection to worker.")
        # A replacement may itself die during load_world or the first reset.
        # Share the budget across calls until the first valid driving frame.
        if not (timed_out or disconnected) or self._restarts >= 2:
            raise exc
        self._restarts += 1
        print(f"[carla] {method} port={self._port} step={step}: {reason.rstrip('.')}. "
              f"Restarting this training server ({self._restarts}/2).", flush=True)
        self._env.close()
        self._manager.restart(self._port, fallback=self._restarts == 2)
        factory = partial(self._factory, seed_offset=step + self._restarts - 1)
        self._env = self._worker(factory)
        if method == "step":
            return lambda: None
        # Guard both dispatch and result collection on the new worker too.
        return self._submit(method, step)


def prepare_carla_envs(envs, global_step=0):
    """Finish each initial scene before allocating the model/checkpoint on GPU."""
    for env in envs:
        ready = env.prepare(global_step=global_step) if global_step else env.prepare()
        if callable(ready):  # Parallel future; Damy returns the result directly.
            ready = ready()
        print(f'[carla] scene ready: {ready}', flush=True)


def start_carla_servers(cfg):
    """Start one CARLA server per entry of cfg.train_envs, once, in the parent.

    Workers only connect to the server assigned to their port.
    """
    agent_name = cfg.actors[cfg.ev_id].agent
    obs_configs = {
        cfg.ev_id: OmegaConf.to_container(cfg.agent[agent_name].obs_configs, resolve=True)
    }
    no_rendering = _no_rendering_from_cfg(cfg, obs_configs)
    config_utils.check_h5_maps(cfg.train_envs, obs_configs, cfg.carla_sh_path)
    extra_args = cfg.get("carla_extra_args", "-RenderOffScreen -nosound -unattended")
    if not os.environ.get("DISPLAY"):
        print("[carla] no DISPLAY -> starting simulators with -RenderOffScreen", flush=True)
    manager = server_utils.CarlaServerManager(
        cfg.carla_sh_path,
        port=cfg.port,
        configs=cfg.train_envs,
        extra_args=extra_args,
        run_user=cfg.get('carla_run_user'),
        quality=cfg.get('carla_quality', 'Low'),
    )
    atexit.register(manager.stop)
    # Disable rendering on each default world before starting the next server.
    def on_ready(env_cfg):
        _wait_carla_ready(int(env_cfg['port']), no_rendering=no_rendering,
                          check_running=manager.check_running)
    manager.start(on_ready=on_ready)
    _owned_server_managers.append(manager)
    return manager


_owned_server_managers = []

def stop_carla_servers(env_configs):
    """Stop only server processes launched by this process."""
    requested = {int(c["port"]) for c in env_configs}
    for manager in list(_owned_server_managers):
        if requested == {int(c["port"]) for c in manager.env_configs}:
            manager.stop()
            _owned_server_managers.remove(manager)


def make_env_fn(cfg, env_cfg, bev_noise_config=None, evaluation=False, collect_b2d=False):
    """Zero-arg factory building ONE single-agent CARLA env on env_cfg['port'].

    The factory is executed inside the Parallel worker process, so everything
    captured here is plain python data (dict / int / str), never a live env or
    a hydra config node.
    """
    agent_name = cfg.actors[cfg.ev_id].agent
    cfg_agent = OmegaConf.to_container(cfg.agent[agent_name], resolve=True)
    obs_configs = {cfg.ev_id: cfg_agent["obs_configs"]}
    if bev_noise_config is not None:
        birdview_config = obs_configs[cfg.ev_id].get("birdview")
        if birdview_config is None:
            raise KeyError("Structured BEV noise requires a birdview observation.")
        birdview_config["bev_noise"] = dict(bev_noise_config)
    reward_configs = {
        cfg.ev_id: OmegaConf.to_container(cfg.actors[cfg.ev_id].reward, resolve=True)
    }
    terminal_configs = {
        cfg.ev_id: OmegaConf.to_container(cfg.actors[cfg.ev_id].terminal, resolve=True)
    }
    wrapper_entry_point = cfg_agent["env_wrapper"]["entry_point"]
    wrapper_kwargs = dict(cfg_agent["env_wrapper"]["kwargs"] or {})
    env_id = str(env_cfg["env_id"])
    port = int(env_cfg["port"])
    seed = int(cfg.seed) + (port - int(cfg.get('port', port))) // 5
    if wrapper_entry_point == "envs.gym_carla_rlbirdview:RlBirdviewWrapper":
        wrapper_kwargs.setdefault("task_seed", seed)
    env_kwargs = dict(env_cfg["env_configs"])
    if env_kwargs.pop('actor_boxes', False):
        obs_configs[cfg.ev_id]['birdview']['actor_boxes'] = True
    no_rendering = _no_rendering_from_cfg(cfg, obs_configs)

    def thunk(seed_offset=0):
        env_wrapper = config_utils.load_entry_point(wrapper_entry_point)
        env = gym.make(
            env_id,
            obs_configs=obs_configs,
            reward_configs=reward_configs,
            terminal_configs=terminal_configs,
            host="localhost",
            port=port,
            seed=seed + seed_offset,
            no_rendering=no_rendering,
            **env_kwargs,
        )
        kwargs = dict(wrapper_kwargs)
        if seed_offset and kwargs.get('task_seed') is not None:
            kwargs['task_seed'] += seed_offset
        env = env_wrapper(env, id_suffix=f"sim{port}", **kwargs)
        env.eval_mode = bool(evaluation)
        env.collect_b2d = collect_b2d
        return env

    return thunk


def create_env(cfg, if_dummy=False, bev_noise_config=None):
    # if cfg.kill_running:
    #     server_utils.kill_carla()
    agent_name = cfg.actors[cfg.ev_id].agent
    # Keep each factory in memory; a shared config_agent.yaml races across workers.
    cfg_agent = cfg.agent[agent_name]
    set_random_seed(cfg.seed, using_cuda=True)

    # start carla servers
    server_manager = server_utils.CarlaServerManager(
        cfg.carla_sh_path, port=cfg.port, configs=cfg.train_envs,
        quality=cfg.get('carla_quality', 'Low'), run_user=cfg.get('carla_run_user'),
        extra_args=cfg.get('carla_extra_args', '-RenderOffScreen -nosound -unattended'))
    obs_configs = {cfg.ev_id: OmegaConf.to_container(cfg_agent.obs_configs)}
    no_rendering = _no_rendering_from_cfg(cfg, obs_configs)
    if bev_noise_config is not None:
        birdview_config = obs_configs[cfg.ev_id].get('birdview')
        if birdview_config is None:
            raise KeyError('Structured BEV noise requires a birdview observation.')
        birdview_config['bev_noise'] = dict(bev_noise_config)
    reward_configs = {cfg.ev_id: OmegaConf.to_container(cfg.actors[cfg.ev_id].reward)}
    terminal_configs = {cfg.ev_id: OmegaConf.to_container(cfg.actors[cfg.ev_id].terminal)}

    # env wrapper
    EnvWrapper = config_utils.load_entry_point(cfg_agent.env_wrapper.entry_point)
    wrapper_kargs = cfg_agent.env_wrapper.kwargs

    config_utils.check_h5_maps(cfg.train_envs, obs_configs, cfg.carla_sh_path)
    atexit.register(server_manager.stop)
    server_manager.start(on_ready=lambda config: _wait_carla_ready(
        int(config['port']), no_rendering=no_rendering, check_running=server_manager.check_running))

    def env_maker(config):
        port = int(config['port'])
        seed = int(cfg.seed) + (port - int(cfg.get('port', port))) // 5
        env = gym.make(config['env_id'], obs_configs=obs_configs, reward_configs=reward_configs,
                       terminal_configs=terminal_configs, host='localhost', port=port,
                       seed=seed, no_rendering=no_rendering, **config['env_configs'])
        kwargs = dict(wrapper_kargs)
        if cfg_agent.env_wrapper.entry_point == 'envs.gym_carla_rlbirdview:RlBirdviewWrapper':
            kwargs.setdefault('task_seed', seed)
            kwargs.setdefault('id_suffix', f'sim{port}')
        env = EnvWrapper(env, **kwargs)
        return env
    
    try:
        if if_dummy:
            if cfg.dummy or len(server_manager.env_configs) == 1:
                env = DummyVecEnv([lambda config=config: env_maker(config) for config in server_manager.env_configs])
            elif len(server_manager.env_configs) > 1:
                env = SubprocVecEnv([lambda config=config: env_maker(config) for config in server_manager.env_configs])
            else:
                raise ValueError('No CARLA environments configured')
            return env
        return env_maker(server_manager.env_configs[0])
    except BaseException:
        server_manager.stop()
        raise

class RlBirdviewWrapper(gym.Wrapper):
    collect_b2d = False

    def __init__(self, env, input_states=[], acc_as_action=False, id_suffix="", diagnostic_interval=0,
                 task_seed=None, timestamp_tolerance=0.001, **kwargs):
        assert len(env.obs_configs) == 1
        self._ev_id = list(env.obs_configs.keys())[0]
        self._fixed_task_index = None
        self._has_birdview = 'birdview' in env.obs_configs[self._ev_id]
        self._raw_observation = None
        self.raw_observation_space = env.observation_space[self._ev_id]
        self._sensor_ids = tuple(name for name, config in env.obs_configs[self._ev_id].items()
                                 if config.get('module', '').startswith(('camera.', 'lidar.')))
        self._timestamp_tolerance = float(timestamp_tolerance)
        if not np.isfinite(self._timestamp_tolerance) or self._timestamp_tolerance < 0:
            raise ValueError("timestamp_tolerance must be finite and nonnegative")
        self._task_rng = np.random.RandomState(task_seed) if task_seed is not None else np.random
        if not self._has_birdview:
            super(RlBirdviewWrapper, self).__init__(env)
            self._id_suffix = f"-{id_suffix}" if id_suffix else ""
            self._prepared_reset = None
            self._acc_as_action = bool(acc_as_action)
            self.observation_space = env.observation_space[self._ev_id]
            low = [-1, -1] if self._acc_as_action else [0, -1, 0]
            high = [1, 1] if self._acc_as_action else [1, 1, 1]
            self.action_space = gym.spaces.Box(low=np.array(low, dtype=np.float32),
                                               high=np.array(high, dtype=np.float32), dtype=np.float32)
            self.eval_mode = False
            return
        self._diagnostic_interval = int(diagnostic_interval)
        self._diagnostic_step = 0
        self._diagnostic = None
        self._prepared_reset = None
        if self._diagnostic_interval:
            from envs.carla_gym.utils.diagnostic_image import DiagnosticImage
            output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                      'outputs', 'carla_diagnostics')
            self._diagnostic = DiagnosticImage(
                self._diagnostic_interval, output_dir, id_suffix or 'sim',
                env.obs_configs[self._ev_id]['birdview'])
        # Two simulators started in the same second would otherwise share the
        # same episode id and corrupt each other's cache entries in simulate().
        self._id_suffix = f"-{id_suffix}" if id_suffix else ""
        # second-resolution timestamps repeat when an episode ends and the next
        # one starts in the same second; without a counter the two episodes
        # share a cache key and get concatenated
        self._episode_count = 0
        self._masks = env.obs_configs[self._ev_id]['birdview']['masks']
        self._input_states = input_states
        self._acc_as_action = acc_as_action
        self._render_dict = {}
        self.pid_info = {}
        self.last_steer = 0

        state_spaces = []
        if 'speed' in self._input_states:
            state_spaces.append(env.observation_space[self._ev_id]['speed']['speed_xy'])
        if 'speed_limit' in self._input_states:
            state_spaces.append(env.observation_space[self._ev_id]['control']['speed_limit'])
        if 'control' in self._input_states:
            state_spaces.append(env.observation_space[self._ev_id]['control']['acc_cmd'])
            state_spaces.append(env.observation_space[self._ev_id]['control']['steer'])
        if 'acc_xy' in self._input_states:
            state_spaces.append(env.observation_space[self._ev_id]['velocity']['acc_xy'])
        if 'vel_xy' in self._input_states:
            state_spaces.append(env.observation_space[self._ev_id]['velocity']['vel_xy'])
        if 'yaw_rate' in self._input_states:
            state_spaces.append(env.observation_space[self._ev_id]['velocity']['yaw_rate'])
        if 'route_heading' in self._input_states:
            state_spaces.append(gym.spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32))

        state_low = np.concatenate([s.low for s in state_spaces])
        state_high = np.concatenate([s.high for s in state_spaces])

        if self._masks:
            raw_mask_space = env.observation_space[self._ev_id]['birdview']['masks']
            # ObsManager emits (C, H, W); Dreamer/MultiEncoder expects channel-last (H, W, C).
            c, h, w = raw_mask_space.shape
            image_obs = gym.spaces.Box(low=0, high=255, shape=(h, w, c), dtype=np.uint8)
        else:
            image_obs = env.observation_space[self._ev_id]['birdview']['rendered']

        env.observation_space = gym.spaces.Dict({
            'state': gym.spaces.Box(low=state_low, high=state_high, dtype=np.float32),
            'image': image_obs,
            # Validation-only context variables. They are saved with each episode
            # but are ignored by the Dreamer encoder and do not affect the policy.
            'actor_count_15m': gym.spaces.Box(
                low=np.float32(0.0), high=np.float32(10.0), shape=(), dtype=np.float32
            ),
            'nearest_vehicle_distance': gym.spaces.Box(
                low=np.float32(0.0), high=np.float32(100.0), shape=(), dtype=np.float32
            ),
            'inv_ttc': gym.spaces.Box(
                low=np.float32(0.0), high=np.float32(np.inf), shape=(), dtype=np.float32
            ),
            'min_ttc': gym.spaces.Box(
                low=np.float32(0.0), high=np.float32(99.0), shape=(), dtype=np.float32
            ),
            'interaction_flag': gym.spaces.Box(
                low=np.float32(0.0), high=np.float32(1.0), shape=(), dtype=np.float32
            ),
        })# env.observation_space[self._ev_id]['birdview']['masks']})

        if self._acc_as_action:
            # act: acc(throttle/brake), steer
            env.action_space = gym.spaces.Box(low=np.array([-1, -1]), high=np.array([1, 1]), dtype=np.float32)
        else:
            # act: throttle, steer, brake
            env.action_space = gym.spaces.Box(low=np.array([0, -1, 0]), high=np.array([1, 1, 1]), dtype=np.float32)
        timestamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        self.id = f"{timestamp}{self._id_suffix}"
        super(RlBirdviewWrapper, self).__init__(env)

        self.eval_mode = False
        

    def prepare(self, global_step=0):
        """Warm route, actors and the initial BEV once; retain its reset result."""
        if self._prepared_reset is None:
            self._prepared_reset = self.reset(global_step=global_step)
        return {'sim': self._id_suffix, 'town': self.env.unwrapped.carla_map}

    def reset(self, global_step=0):
        if self._prepared_reset is not None:
            obs, self._prepared_reset = self._prepared_reset, None
            return obs
        self._raw_observation = None
        if not self._has_birdview:
            obs = self._sensor_observation(self.env.reset())
            return obs
        self._drift_latest = None
        base_env = self.env.unwrapped
        task_idx = self._fixed_task_index
        if task_idx is None and base_env.name == 'Bench2DriveEnv':
            extra = base_env.bench2drive_config.extra
            if self.eval_mode and extra.get('sequential', False):
                task_idx = self._episode_count % base_env.num_tasks
            else:
                warmup = not self.eval_mode and global_step < extra.get('warmup_steps', 0)
                task_idx = base_env.sample_task(self._task_rng, warmup)
        if task_idx is None:
            task_idx = self._task_rng.choice(self.env.num_tasks)
        self.env.set_task_idx(task_idx)
        self.last_steer = 0
        if self.eval_mode:
            base_env = self.env.unwrapped
            if (base_env.name != 'Bench2DriveEnv'
                    and base_env.carla_map in eval_num_zombie_vehicles
                    and base_env.carla_map in eval_num_zombie_walkers):
                vehicle_count = eval_num_zombie_vehicles[base_env.carla_map]
                walker_count = eval_num_zombie_walkers[base_env.carla_map]
                # randint excludes its upper bound.
                base_env._task['num_zombie_vehicles'] = [vehicle_count, vehicle_count + 1]
                base_env._task['num_zombie_walkers'] = [walker_count, walker_count + 1]
            for ev_id in base_env.ev_handler._terminal_configs:
                base_env.ev_handler._terminal_configs[ev_id]['kwargs']['eval_mode'] = True
        else:
            for ev_id in self.env.ev_handler._terminal_configs:
                self.env.ev_handler._terminal_configs[ev_id]['kwargs']['eval_mode'] = False

        obs_ma = self.env.reset()
        action_ma = {self._ev_id: carla.VehicleControl(manual_gear_shift=True, gear=1)}
        obs_ma, _, _, _ = self.env.step(action_ma)
        action_ma = {self._ev_id: carla.VehicleControl(manual_gear_shift=False)}
        obs_ma, _, _, _ = self.env.step(action_ma)
        self._sensor_observation(obs_ma)

        snap_shot = self.env.world.get_snapshot()
        self.env.unwrapped._timestamp = {
            'step': 0,
            'frame': snap_shot.frame,
            'relative_wall_time': 0.0,
            'wall_time': snap_shot.timestamp.platform_timestamp,
            'relative_simulation_time': 0.0,
            'simulation_time': snap_shot.timestamp.elapsed_seconds,
            'start_frame': snap_shot.timestamp.frame,
            'start_wall_time': snap_shot.timestamp.platform_timestamp,
            'start_simulation_time': snap_shot.timestamp.elapsed_seconds
        }
        self.pid_info = self.update_pid_info(obs_ma[self._ev_id])
        obs = self.process_obs(obs_ma[self._ev_id], self._input_states, masks=self._masks)
        obs = self.update_obs(obs, is_first=True, done = False, info = {'step_penalty':0},reward=0)
        obs = self.add_interaction_metrics(obs, ttc_hint=99.0)

        self._render_dict['prev_obs'] = obs
        self._render_dict['prev_im_render'] = obs_ma[self._ev_id]['birdview']['rendered']
        timestamp = datetime.datetime.now().strftime("%Y%m%dT%H%M%S")
        self._episode_count += 1
        self.id = f"{timestamp}{self._id_suffix}-ep{self._episode_count}"
        return obs

    def set_task_idx(self, task_idx):
        """Fix an existing environment task before reset or prepare."""
        if self._prepared_reset is not None:
            raise RuntimeError("Select the task before prepare or reset")
        if isinstance(task_idx, bool) or not isinstance(task_idx, (int, np.integer)):
            raise TypeError("task index must be an integer")
        task_idx = int(task_idx)
        if not 0 <= task_idx < self.env.unwrapped.num_tasks:
            raise ValueError(f"task index {task_idx} is out of range")
        self.env.unwrapped.set_task_idx(task_idx)
        self._fixed_task_index = task_idx

    def planner_control_to_action(self, control):
        if any(bool(getattr(control, k, False) if not isinstance(control, dict) else control.get(k, False))
               for k in ("hand_brake", "reverse", "manual_gear_shift")):
            raise ValueError("unsupported planner control")
        values = [getattr(control, k) if hasattr(control, k) else control[k]
                  for k in ("throttle", "steer", "brake")]
        throttle, steer, brake = np.asarray(values, dtype=np.float64)
        if not np.isfinite(values).all() or not (0 <= throttle <= 1 and -1 <= steer <= 1 and 0 <= brake <= 1):
            raise ValueError("invalid planner control")
        if self._acc_as_action:
            if throttle > 1e-7 and brake > 1e-7:
                raise ValueError("two-dimensional actions cannot represent simultaneous throttle and brake")
            return np.array([throttle - brake, steer], dtype=np.float32)
        return np.array([throttle, steer, brake], dtype=np.float32)

    def step_planner_control(self, control):
        return self.step(self.planner_control_to_action(control))

    def _sensor_observation(self, observations):
        obs = observations[self._ev_id]
        snapshot = self.env.unwrapped.world.get_snapshot()
        for name in self._sensor_ids:
            sensor = obs[name]
            if int(sensor["frame"]) != int(snapshot.frame):
                raise RuntimeError(f"{name}: frame {sensor['frame']} != world {snapshot.frame}")
            if "timestamp" in sensor:
                timestamp = float(sensor["timestamp"])
                if not np.isfinite(timestamp) or abs(timestamp - snapshot.timestamp.elapsed_seconds) > self._timestamp_tolerance:
                    raise RuntimeError(f"{name}: timestamp {timestamp} != world {snapshot.timestamp.elapsed_seconds}")
        self._raw_observation = obs
        return obs

    def get_raw_observation(self):
        """The last same-frame named observations, valid until the next reset or step."""
        if self._raw_observation is None:
            raise RuntimeError("Reset the environment before requesting raw observations")
        return self._raw_observation

    def state(self, reference_offset=0.0):
        base = self.env.unwrapped
        vehicle = base.ev_handler.ego_vehicles[self._ev_id].vehicle
        transform = vehicle.get_transform()
        velocity = vehicle.get_velocity()
        snapshot = base.world.get_snapshot()
        task = base.task
        yaw = math.radians(transform.rotation.yaw)
        offset = float(reference_offset)
        if not math.isfinite(offset):
            raise ValueError("reference_offset must be finite")
        return {"time": float(snapshot.timestamp.elapsed_seconds), "frame": int(snapshot.frame),
                "pose": np.array([transform.location.x + offset * math.cos(yaw),
                                  transform.location.y + offset * math.sin(yaw), yaw], dtype=np.float64),
                "speed": float(math.hypot(velocity.x, velocity.y)), "port": base._port, "vehicle_id": vehicle.id,
                "task": {key: str(task[key]) for key in ('route_id', 'route_file', 'weather') if key in task}}

    def validate_simulation_timing(self, interval):
        settings = self.env.unwrapped.world.get_settings()
        if (not settings.synchronous_mode or settings.fixed_delta_seconds is None or
                not math.isclose(settings.fixed_delta_seconds, float(interval), abs_tol=1e-6)):
            raise ValueError("CARLA must use synchronous mode and the configured control interval")

    def vehicle_control_parameters(self):
        vehicle = self.env.unwrapped.ev_handler.ego_vehicles[self._ev_id].vehicle
        physics = vehicle.get_physics_control()
        wheels = np.asarray([[w.position.x, w.position.y, w.position.z] for w in physics.wheels], dtype=float) / 100.0
        if wheels.shape != (4, 3) or not np.isfinite(wheels).all():
            raise ValueError("Invalid wheel positions")
        points = np.column_stack([wheels, np.ones(4)])
        local = points @ np.linalg.inv(np.asarray(vehicle.get_transform().get_matrix(), dtype=float)).T
        x = np.sort(local[:, 0])
        wheelbase = float(x[2:].mean() - x[:2].mean())
        if not 1.0 <= wheelbase <= 5.0:
            raise ValueError(f"Unreasonable wheelbase {wheelbase} m")
        return {"wheelbase": wheelbase,
                "max_steer_radians": float(np.deg2rad(max(w.max_steer_angle for w in physics.wheels))),
                "steering_curve": [(point.x, point.y) for point in physics.steering_curve]}

    def get_pid_info(self):
        return self.pid_info
    
    def rand_act(self):
        return torch.from_numpy(self.action_space.sample().astype(np.float32))
    
    @staticmethod
    def update_pid_info(obs):
        pid_info = {}
        ev_heading = obs['route']['ev_heading']
        ev_heading = np.array([np.cos(ev_heading),np.sin(ev_heading)],dtype=np.float32)
        pid_info['waypoint'] =  obs['route']['route_points'][-3]
        pid_info['ev_pos'] =  obs['route']['ev_pos']
        pid_info['ev_heading'] = ev_heading
        pid_info['forward_speed'] = obs['speed']['forward_speed'].item()
        return pid_info

    @staticmethod
    def update_obs(obs, is_first, done, info,reward=None):
        obs["is_first"] = is_first
        obs["is_last"] = bool(done)
        # 0/1 for *any* collision type (vehicle / pedestrian / static).  This
        # used to be `info['step_penalty']`, which counts vehicle collisions
        # only, so a risk head trained on it would be blind to the other types.
        obs["collision"] = 1.0 if info.get("collision") is not None else 0.0
        terminal_debug = info.get("terminal_debug") or {}
        obs["is_terminal"] = bool(done and terminal_debug.get(
            "is_terminal", not info.get("timeout", False)
        ))
        obs['reward'] = reward
        return obs

    @staticmethod
    def ttc_from_info(info):
        """Lead-vehicle TTC computed by the reward (99 = no lead in path)."""
        reward_debug = (info or {}).get("reward_debug") or {}
        try:
            return float(reward_debug.get("ttc", 99.0))
        except (TypeError, ValueError):
            return 99.0

    def add_interaction_metrics(self, obs, ttc_hint=None):
        """Attach validation-only traffic-density and collision-risk context.

        `ttc_hint` is the reward's TTC: `get_ttc_1()` uses a 10 degree / 9.2 m
        cone and almost never fires, which used to leave `min_ttc` pinned at 99
        and made the TTC-based risk label inert.
        """
        actor_count = 0.0
        nearest_distance = 99.0
        inv_ttc = 0.0
        try:
            reward_handler = self.env.unwrapped._ev_handler.reward_handlers[
                self._ev_id
            ]
            vehicle_obs = reward_handler.om_vehicle.get_observation()
            mask = np.asarray(vehicle_obs['binary_mask']).astype(bool)
            if mask.any():
                locations = np.asarray(vehicle_obs['location'], dtype=np.float32)[mask]
                distances = np.linalg.norm(locations[:, :2], axis=-1)
                actor_count = float((distances <= 15.0).sum())
                nearest_distance = float(distances.min())
        except (AttributeError, KeyError, TypeError, ValueError):
            pass
        try:
            if ttc_hint is not None and np.isfinite(ttc_hint):
                inv_ttc = 0.0 if ttc_hint >= 99.0 else 1.0 / max(ttc_hint, 1e-3)
            else:
                inv_ttc, _ = self.env.get_ttc_1()
                inv_ttc = max(float(inv_ttc), 0.0)
        except (AttributeError, KeyError, TypeError, ValueError):
            inv_ttc = 0.0

        min_ttc = min(1.0 / inv_ttc, 99.0) if inv_ttc > 1e-8 else 99.0
        interaction = (actor_count >= 3.0) or (min_ttc <= 5.0)
        obs['actor_count_15m'] = np.float32(actor_count)
        obs['nearest_vehicle_distance'] = np.float32(nearest_distance)
        obs['inv_ttc'] = np.float32(inv_ttc)
        obs['min_ttc'] = np.float32(min_ttc)
        obs['interaction_flag'] = np.float32(interaction)
        return obs

    def step(self, action):
        if isinstance(action, dict) and "throttle" in action:
            action = self.planner_control_to_action(action)
        self._prepared_reset = None
        self._raw_observation = None
        if not self._has_birdview:
            action = np.asarray(action, dtype=np.float64)
            if action.shape != self.action_space.shape or not np.isfinite(action).all():
                raise ValueError("control must match the configured action space")
            if np.any(action < self.action_space.low) or np.any(action > self.action_space.high):
                raise ValueError("control is outside CARLA limits")
            if self._acc_as_action:
                control = self.process_act(action, True)
            else:
                throttle, steer, brake = action
                control = carla.VehicleControl(throttle=float(throttle), steer=float(steer), brake=float(brake))
            obs, reward, done, info = self.env.step({self._ev_id: control})
            obs = self._sensor_observation(obs)
            return obs, reward[self._ev_id], done[self._ev_id], info[self._ev_id]
        if isinstance(action, dict):
            action = action['action']
        action_ma = {self._ev_id: self.process_act(action, self._acc_as_action)}

        obs_ma, reward_ma, done_ma, info_ma = self.env.step(action_ma)
        self._sensor_observation(obs_ma)
        self.pid_info = self.update_pid_info(obs_ma[self._ev_id])
        obs = self.process_obs(obs_ma[self._ev_id], self._input_states, masks=self._masks)
        reward = reward_ma[self._ev_id]
        done = done_ma[self._ev_id]
        info = info_ma[self._ev_id]
        obs = self.update_obs(obs, is_first=False, done = done, info = info,reward=reward)
        info["discount"] = np.float32(not obs["is_terminal"])
        info["sim_time"] = self.env.unwrapped.timestamp["relative_simulation_time"]
        if self.collect_b2d:
            from utils.b2d import measure
            info["b2d_raw"] = measure(self.env.unwrapped, info, obs_ma[self._ev_id]["velocity"])
        if done and self.env.unwrapped.name == 'Bench2DriveEnv':
            info.update(self.env.unwrapped.episode_summary())
        obs = self.add_interaction_metrics(obs, ttc_hint=self.ttc_from_info(info))

        if self._diagnostic is not None:
            self._diagnostic_step += 1
            if self._diagnostic_step % self._diagnostic_interval == 0:
                self._diagnostic.maybe_save(
                    self.env.unwrapped, self._ev_id, obs_ma, action_ma[self._ev_id],
                    reward, done, info, self.id, self._diagnostic_step)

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

    def ttc(self,action):
        ttc_1,other_vehicle = self.env.get_ttc_1()
        if ttc_1 > 0.2:
            import math
            alpha = 2.0
            acc_brake = -1.0 + 2.0 / (1 + math.exp(alpha * (min(ttc_1,3) - 0.2)))
            action[0] = min(action[0], acc_brake)
        return action,other_vehicle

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
    def process_obs(obs, input_states, train=True, masks=True):
        state_list = []
        if 'speed' in input_states:
            state_list.append(obs['speed']['speed_xy'])
        if 'speed_limit' in input_states:
            state_list.append(obs['control']['speed_limit'])
        if 'control' in input_states:
            state_list.append(obs['control']['acc_cmd'])
            state_list.append(obs['control']['steer'])
        if 'vel_xy' in input_states:
            state_list.append(obs['velocity']['vel_xy'])
        if 'acc_xy' in input_states:
                    state_list.append(obs['velocity']['acc_xy'])
        if 'yaw_rate' in input_states:
            state_list.append(obs['velocity']['yaw_rate'])
        if 'route_heading' in input_states:# route_locs stores route yaw relative to ego yaw.
            len = np.asarray(obs['route']['route_locs']).reshape(-1, 3).shape[0]
            heading_error = -np.asarray(obs['route']['route_locs']).reshape(-1, 3)[1 if len > 1 else 0, 2]
            state_list.append(np.array([np.sin(heading_error), np.cos(heading_error)], dtype=np.float32))

        state = np.concatenate(state_list)
        if masks:
            birdview = np.transpose(obs['birdview']['masks'], (1, 2, 0))
        else:
            birdview = obs['birdview']['rendered']

        if not train:
            birdview = np.expand_dims(birdview, 0)
            state = np.expand_dims(state, 0)
        obs_dict = {
            'state': state.astype(np.float32),
            'image': birdview,
        }
        return obs_dict

    @staticmethod
    def process_act(action, acc_as_action, train=True):
        if not train:
            action = action[0]
        if acc_as_action:
            acc, steer = action.astype(np.float64)
            if acc >= 0.0:
                throttle = acc
                brake = 0.0
            else:
                throttle = 0.0
                brake = np.abs(acc)
        else:
            throttle, steer, brake = action.astype(np.float64)

        throttle = np.clip(throttle, 0, 1)
        steer = np.clip(steer, -1, 1)
        brake = np.clip(brake, 0, 1)
        control = carla.VehicleControl(throttle=throttle, steer=steer, brake=brake,gear=1)
        return control
