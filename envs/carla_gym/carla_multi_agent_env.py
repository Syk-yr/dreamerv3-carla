"""Adapted from https://github.com/zhejz/carla-roach/ CC-BY-NC 4.0 license."""

import logging
import gym
import os
import numpy as np

import carla
import cv2
from .core.zombie_walker.zombie_walker_handler import ZombieWalkerHandler
from .core.zombie_vehicle.zombie_vehicle_handler import ZombieVehicleHandler
from .core.obs_manager.obs_manager_handler import ObsManagerHandler
from .core.task_actor.ego_vehicle.ego_vehicle_handler import EgoVehicleHandler
from .core.task_actor.scenario_actor.scenario_actor_handler import ScenarioActorHandler
from .utils.traffic_light import TrafficLightHandler
# from .utils.dynamic_weather import WeatherHandler
from envs.carla_gym.utils.constants import CARLA_FPS
from envs.carla_gym.utils.hazard_actor import lbc_hazard_vehicle

logger = logging.getLogger(__name__)


class CarlaMultiAgentEnv(gym.Env):
    def __init__(self, carla_map, host, port, seed, no_rendering,
                 obs_configs, reward_configs, terminal_configs, all_tasks):
        self.carla_fps = CARLA_FPS
        self._all_tasks = all_tasks
        self.obs_configs = obs_configs
        self.carla_map = carla_map
        self._port = port
        self._seed = seed

        self.name = self.__class__.__name__

        self._init_client(carla_map, host, port, seed=seed, no_rendering=no_rendering)

        # define observation spaces exposed to agent
        self._om_handler = ObsManagerHandler(obs_configs)
        # Read static BEV maps after CARLA initialization, before ego creation.
        self._om_handler.preload_map(self._world.get_map().name)
        # this contains all info related to reward, traffic lights violations etc
        self._ev_handler = EgoVehicleHandler(self._client, reward_configs, terminal_configs)
        self._zw_handler = ZombieWalkerHandler(self._client, seed=self._seed)
        self._zv_handler = ZombieVehicleHandler(self._client, tm_port=self._tm.get_port())
        self._sa_handler = ScenarioActorHandler(self._client)
        # self._wt_handler = WeatherHandler(self._world)

        # observation spaces
        self.observation_space = self._om_handler.observation_space
        # define action spaces exposed to agent
        # throttle, steer, brake
        # self.action_space = gym.spaces.Dict({ego_vehicle_id: gym.spaces.Box(
        #     low=np.array([-1.0, -1.0]),
        #     high=np.array([1.0, 1.0]),
        #     dtype=np.float32)
        #     for ego_vehicle_id in obs_configs.keys()})
        self.action_space = gym.spaces.Discrete(15)

        self._task_idx = 0
        self._shuffle_task = True
        self._task = self._all_tasks[self._task_idx].copy()
        self._evaluation = False
        self._spectator = None
        self.discrete = False
        self.discrete_acc = [-2.0, 0.0, 2.0]
        self.discrete_steer = [-0.6, -0.2, 0.0, 0.2, 0.6]
        self.n_steer = len(self.discrete_steer)
        self.last_steer = 0.0
        self.last_acc = 0.0
        self.soft_steer = 0.5
    
    @property
    def ev_handler(self):
        return self._ev_handler
    
    @property
    def world(self):
        return self._world

    def set_task_idx(self, task_idx):
        self._task_idx = task_idx
        self._shuffle_task = False
        self._task = self._all_tasks[self._task_idx].copy()
    
    def set_evaluation(self,evaluation=False):
        self._evaluation = evaluation

    @property
    def num_tasks(self):
        return len(self._all_tasks)
    @property
    def om_handler(self):
        return self._om_handler
    @property
    def ev_handler(self):
        return self._ev_handler

    @property
    def task(self):
        return self._task
    @property
    def world(self):
        return self._world

    def reset(self):
        if self._shuffle_task:
            self._task_idx = np.random.choice(self.num_tasks)
            self._task = self._all_tasks[self._task_idx].copy()
        self.clean()
        self.last_steer = 0.0
        self.last_acc = 0.0
        self.upstep = 0

        # self._wt_handler.reset(self._task['weather'])
        # logger.debug("_wt_handler reset done!!")

        try:
            self._prepare_episode()
            ev_spawn_locations = self._ev_handler.reset(
                self._task['ego_vehicles'],
                route_plans=self._task.get('route_plans'),
                spawn_index=self._task.get('spawn_index'),
                align_spawn_to_road=self._task.get('align_spawn_to_road', False))
            self._sa_handler.reset(self._task['scenario_actors'], self._ev_handler.ego_vehicles)
            self._spawn_scene_actors(ev_spawn_locations)
            zombie_count = self._task['num_zombie_vehicles']
            if len(zombie_count) == 2 and zombie_count[0] == zombie_count[1]:
                zombie_count = [zombie_count[0], zombie_count[1] + 1]
            self._zv_handler.reset(zombie_count, ev_spawn_locations)
            self._zw_handler.reset(self._task.get('num_zombie_walkers', 0),
                                   self._ev_handler.ego_vehicles.values())
            self._om_handler.reset(self._ev_handler.ego_vehicles)
        except Exception as setup_error:
            try:
                self.clean()
            except RuntimeError as cleanup_error:
                # An unresponsive world needs a fresh server, not another
                # spawn attempt. Preserve the failed route and both errors.
                logger.error('Reset failed on port %s, route %s: %s; cleanup: %s',
                             self._port, self._task.get('route_id'), setup_error, cleanup_error)
                raise cleanup_error from setup_error
            raise

        self._world.tick()
        self._spectator = self._world.get_spectator()
        snap_shot = self._world.get_snapshot()
        self._timestamp = {
            'step': 0,
            'frame': snap_shot.timestamp.frame,
            'relative_wall_time': 0.0,
            'wall_time': snap_shot.timestamp.platform_timestamp,
            'relative_simulation_time': 0.0,
            'simulation_time': snap_shot.timestamp.elapsed_seconds,
            'start_frame': snap_shot.timestamp.frame,
            'start_wall_time': snap_shot.timestamp.platform_timestamp,
            'start_simulation_time': snap_shot.timestamp.elapsed_seconds
        }

        _, _, _ = self._ev_handler.tick(self.timestamp)
        # get obeservations
        obs_dict = self._om_handler.get_observation(self.timestamp)
        return obs_dict

    def _prepare_episode(self):
        """Optional suite hook after task selection and before ego spawn."""

    def _spawn_scene_actors(self, ev_spawn_locations):
        """Optional suite hook after ego spawn."""

    def _tick_scene_actors(self):
        """Optional suite hook before the world advances."""
    
    # def process_act(self, action):
    #     acc, steer = action.astype(np.float64)
    #     acc = round(acc * 10) / 10
    #     steer = round(steer * 10) / 10
    #     if acc >= 0.0:
    #         throttle = acc
    #         brake = 0.0
    #         throttle = np.clip(throttle, 0, 1)
    #     else:
    #         throttle = 0.0
    #         brake = np.abs(acc)
    #         brake = np.clip(brake, 0, 1)
    #     steer = np.clip(steer, -0.5, 0.5)
    #     control = carla.VehicleControl(throttle=throttle, steer=steer, brake=brake,gear=1)
    #     return control

    def process_act(self, action):
        """
        Convert actions in the action space to vehicle control in CARLA
        """
        # Calculate acceleration and steering
        if self.discrete:
            acc = self.discrete_acc[action // self.n_steer]
            steer = self.discrete_steer[action % self.n_steer]
        else:
            acc = np.clip(action[0], -1.0, 1.0)
            steer = self.soft_steer * action[1] / 4 + (1 - self.soft_steer) * self.last_steer
            steer = np.clip(steer, -0.25, 0.25)
            # steer = np.clip(action[1] / 100 + self.last_steer, -0.5, 0.5)
        self.last_steer = steer
        self.last_acc = acc
        # Convert acceleration to throttle and brake
        if acc > 0:
            throttle = acc
            brake = 0
        else:
            throttle = 0
            brake = -acc
        return carla.VehicleControl(throttle=float(throttle), steer=float(steer), brake=float(brake),gear=1)

    def get_ttc_1(self):
        obs_vehicle = self._ev_handler.reward_handlers['hero'].om_vehicle.get_observation()
        hazard_vehicle = lbc_hazard_vehicle(obs_vehicle, 
                                            sv_yaw_throshold=20, 
                                            proximity_threshold=9.2,
                                            up_angle_th=10,
                                            if_return_obs=True)
        # hazard_vehicle = lbc_hazard_vehicle(obs_vehicle, 
        #                                     sv_yaw_throshold=30, 
        #                                     proximity_threshold=15,
        #                                     up_angle_th=30,
        #                                     if_return_obs=True)
        # 计算自车前方车辆与自己的ttc（time to collision）
        if hazard_vehicle is not None:
            ev_transform = self._ev_handler.ego_vehicles['hero'].vehicle.get_transform()
            ev_extent = self._ev_handler.ego_vehicles['hero'].vehicle.bounding_box.extent
            ev_yaw = np.deg2rad(ev_transform.rotation.yaw)
            forward_vec = np.array([np.cos(ev_yaw), np.sin(ev_yaw)])
            ev_speed = self._ev_handler.ego_vehicles['hero'].vehicle.get_velocity()
            ev_speed_vec = np.array([ev_speed.x, ev_speed.y])
            ev_speed_long = np.dot(ev_speed_vec, forward_vec)
            
            # 获取危险车辆的位置和速度（世界坐标）
            if isinstance(hazard_vehicle, dict):
                sv_loc = np.array(hazard_vehicle['delta_location'])
                sv_vel = np.array(hazard_vehicle['absolute_velocity'])
                extent = np.array(hazard_vehicle['extent'])
            else:
                sv_loc = np.array(hazard_vehicle)
                idx = np.where(np.all(obs_vehicle['location'] == sv_loc, axis=1))[0][0]
                sv_vel = np.array(obs_vehicle['absolute_velocity'][idx])

            # 只考虑前方直线：将相对位置和相对速度投影到自车前进方向
            ev_speed_proj = max(0,ev_speed_long-sv_vel[0])
            delta_dis = max(0.001,sv_loc[0]-extent[0] - ev_extent.x)
            hazard_vehicle.update({'ev_speed_long':ev_speed_long})
            hazard_vehicle.update({'delta_dis':delta_dis})
            hazard_vehicle.update({'ev_speed_proj':ev_speed_proj})
            hazard_vehicle.update({'sv_vel':sv_vel[0]})
            return ev_speed_proj / delta_dis,hazard_vehicle
        return 0,{}
        
    def save_img(self, obs):
        """Optional BEV dump.  Disabled unless CARLA_GYM_DUMP_BEV is set.

        Training must not write images; this used to point at a fixed
        /home/yk/syk/... path, so any caller would write into another machine's
        tree.  Set CARLA_GYM_DUMP_BEV=/some/dir to enable it explicitly.
        """
        dump_dir = os.environ.get("CARLA_GYM_DUMP_BEV")
        if not dump_dir:
            return
        os.makedirs(dump_dir, exist_ok=True)
        img = obs['hero']['birdview']['rendered']
        cv2.imwrite(os.path.join(dump_dir, f"bev_{self._timestamp['step']:06d}.png"), img)

    def step(self, control_dict):
        self._ev_handler.apply_control(control_dict)
        self._sa_handler.tick()
        self._zw_handler.tick()
        self._tick_scene_actors()
        # tick world
        self._world.tick()

        # update timestamp
        snap_shot = self._world.get_snapshot()
        self._timestamp['step'] = snap_shot.timestamp.frame-self._timestamp['start_frame']
        self._timestamp['frame'] = snap_shot.timestamp.frame
        self._timestamp['wall_time'] = snap_shot.timestamp.platform_timestamp
        self._timestamp['relative_wall_time'] = self._timestamp['wall_time'] - self._timestamp['start_wall_time']
        self._timestamp['simulation_time'] = snap_shot.timestamp.elapsed_seconds
        self._timestamp['relative_simulation_time'] = self._timestamp['simulation_time'] \
            - self._timestamp['start_simulation_time']

        reward_dict, done_dict, info_dict = self._ev_handler.tick(self.timestamp)

        # get observations
        obs_dict = self._om_handler.get_observation(self.timestamp)
        # self.save_img(obs_dict)
        # if self._evaluation:
        # if self.upstep % 10 == 0 :
        #     # 观察者（spectator）放置
        #     if self._spectator is None:
        #         self._spectator = self._world.get_spectator()
        #     transform = self._ev_handler.ego_vehicles['hero'].vehicle.get_transform()
        #     self._spectator.set_transform(carla.Transform(transform.location + carla.Location(z=30),
        #                                                   carla.Rotation(pitch=-90)))
        self.upstep += 1
        # update weather
        # self._wt_handler.tick(snap_shot.timestamp.delta_seconds)

        # num_walkers = len(self._world.get_actors().filter("*walker.pedestrian*"))
        # num_vehicles = len(self._world.get_actors().filter("vehicle*"))
        # logger.debug(f"num_walkers: {num_walkers}, num_vehicles: {num_vehicles}, ")

        return obs_dict, reward_dict, done_dict, info_dict

    def _init_client(self, carla_map, host, port, seed=2021, no_rendering=False):
        client = None
        while client is None:
            try:
                client = carla.Client(host, port, 4)
                client.set_timeout(150.0)
            except RuntimeError as re:
                if "timeout" not in str(re) and "time-out" not in str(re):
                    print("Could not connect to Carla server because:", re)
                client = None

        self._client = client
        # CARLA 0.9.15 can preserve settings while loading a town. Disable
        # rendering before the expensive map load, as well as on the new world.
        if no_rendering:
            current_world = client.get_world()
            settings = current_world.get_settings()
            settings.synchronous_mode = False
            settings.no_rendering_mode = True
            if getattr(getattr(self, '_cfg', None), 'extra', {}).get('tile_stream_distance'):
                settings.spectator_as_ego = False
            current_world.apply_settings(settings)
            self._world = client.load_world(carla_map, reset_settings=False)
        else:
            self._world = client.load_world(carla_map)
        client.set_timeout(60.0)
        self._tm = client.get_trafficmanager(port+6000)

        self.set_sync_mode(True)
        self.set_no_rendering_mode(self._world, no_rendering)

        # self._tm.set_hybrid_physics_mode(True)
        # self._tm.set_hybrid_physics_radius(50.0)

        # self._tm.set_global_distance_to_leading_vehicle(5.0)
        # logger.debug("trafficmanager set_global_distance_to_leading_vehicle")

        # set_random_seed(self._seed, using_cuda=True)
        self._tm.set_random_device_seed(self._seed)

        self._world.tick()

        # register traffic lights
        TrafficLightHandler.reset(self._world)

    def set_sync_mode(self, sync):
        settings = self._world.get_settings()
        settings.synchronous_mode = sync
        settings.fixed_delta_seconds = 1.0 / self.carla_fps
        if self.carla_fps == 10:
            settings.substepping = True
            settings.max_substep_delta_time = 0.01
            settings.max_substeps = 10
        # CARLA resets the streaming radius to 2 km when loading a large town.
        stream = getattr(getattr(self, '_cfg', None), 'extra', {}).get('tile_stream_distance')
        if stream is not None:
            settings.tile_stream_distance = settings.actor_active_distance = float(stream)
            settings.spectator_as_ego = False
        settings.deterministic_ragdolls = True
        self._world.apply_settings(settings)
        self._tm.set_synchronous_mode(sync)

    @staticmethod
    def set_no_rendering_mode(world, no_rendering):
        settings = world.get_settings()
        settings.no_rendering_mode = no_rendering
        world.apply_settings(settings)

    @property
    def timestamp(self):
        return self._timestamp.copy()

    def __exit__(self, exception_type, exception_value, traceback):
        self.close()
        logger.debug("env __exit__!")

    def close(self):
        self.clean()
        self.set_sync_mode(False)
        self._client = None
        self._world = None
        self._tm = None

    def clean(self):
        self._sa_handler.clean()
        self._zw_handler.clean()
        self._zv_handler.clean()
        self._om_handler.clean()
        self._ev_handler.clean()
        # self._wt_handler.clean()
        self._world.tick()
