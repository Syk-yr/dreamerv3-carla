"""Adapted from https://github.com/zhejz/carla-roach/ CC-BY-NC 4.0 license."""

import numpy as np

from gym import spaces

from envs.carla_gym.core.obs_manager.obs_manager import ObsManagerBase


class ObsManager(ObsManagerBase):
    """
    in m/s
    """

    def __init__(self, obs_configs):
        self._parent_actor = None
        super(ObsManager, self).__init__()

    def _define_obs_space(self):
        self.obs_space = spaces.Dict({
            'speed': spaces.Box(low=0.0, high=30.0, shape=(1,), dtype=np.float32),
            'speed_xy': spaces.Box(low=0.0, high=30.0, shape=(1,), dtype=np.float32),
            'forward_speed': spaces.Box(low=-10.0, high=30.0, shape=(1,), dtype=np.float32)
        })

    def attach_ego_vehicle(self, parent_actor):
        self._parent_actor = parent_actor

    def get_observation(self):
        velocity = self._parent_actor.vehicle.get_velocity()
        transform = self._parent_actor.vehicle.get_transform()

        np_vel = np.array([velocity.x, velocity.y, velocity.z])

        pitch = np.deg2rad(transform.rotation.pitch)
        yaw = np.deg2rad(transform.rotation.yaw)
        orientation = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])

        forward_speed = np.dot(np_vel, orientation)   # 标量，直接用
        speed = np.linalg.norm(np_vel)                # 3D 速率
        speed_xy = np.linalg.norm(np_vel[0:2])        # 水平速率

        obs = {
            'speed': np.array([speed], dtype=np.float32),
            'speed_xy': np.array([speed_xy], dtype=np.float32),
            'forward_speed': np.array([forward_speed], dtype=np.float32)
        }
        return obs

    def clean(self):
        self._parent_actor = None
