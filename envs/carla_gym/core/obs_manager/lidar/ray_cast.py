"""CARLA ray-cast LiDAR observation manager. Coordinates are sensor-local FRU."""
import time
import weakref
from queue import Queue, Empty

import carla
import numpy as np
from gym import spaces
from envs.carla_gym.core.obs_manager.obs_manager import ObsManagerBase


class ObsManager(ObsManagerBase):
    def __init__(self, obs_configs):
        self._config = obs_configs
        self._max_points = int(obs_configs['max_points'])
        self._sensor_tick = float(obs_configs['sensor_tick'])
        if self._max_points <= 0 or self._sensor_tick <= 0:
            raise ValueError('max_points and sensor_tick must be positive')
        self._timeout = float(obs_configs.get('queue_timeout', 10.0))
        self._sensor = self._world = self._queue = None
        super().__init__()

    def _define_obs_space(self):
        self.obs_space = spaces.Dict({
            'frame': spaces.Discrete(2**32 - 1),
            'timestamp': spaces.Box(low=0, high=np.inf, shape=(), dtype=np.float64),
            'count': spaces.Discrete(self._max_points + 1),
            'data': spaces.Box(low=-np.inf, high=np.inf, shape=(self._max_points, 4), dtype=np.float32),
        })

    def attach_ego_vehicle(self, parent_actor):
        self._world = parent_actor.vehicle.get_world()
        settings = self._world.get_settings()
        if not settings.synchronous_mode or settings.fixed_delta_seconds is None or abs(self._sensor_tick - settings.fixed_delta_seconds) > 1e-6:
            raise ValueError('LiDAR sensor_tick must equal the synchronous world fixed_delta_seconds')
        loc = self._config['location']
        rot = self._config['rotation']
        transform = carla.Transform(carla.Location(x=float(loc[0]), y=float(loc[1]), z=float(loc[2])),
                                    carla.Rotation(roll=float(rot[0]), pitch=float(rot[1]), yaw=float(rot[2])))
        bp = self._world.get_blueprint_library().find('sensor.lidar.ray_cast')
        for key in ('channels', 'range', 'points_per_second', 'rotation_frequency', 'upper_fov', 'lower_fov', 'sensor_tick'):
            bp.set_attribute(key, str(self._config[key]))
        for key, value in self._config.get('attributes', {}).items():
            if key in ('channels', 'range', 'points_per_second', 'rotation_frequency', 'upper_fov', 'lower_fov', 'sensor_tick'):
                raise ValueError('Use the dedicated LiDAR setting for ' + key)
            if not bp.has_attribute(key):
                raise ValueError('Unknown LiDAR blueprint attribute: ' + key)
            bp.set_attribute(key, str(value))
        self._queue = Queue()
        self._sensor = self._world.spawn_actor(bp, transform, attach_to=parent_actor.vehicle)
        weak_self = weakref.ref(self)
        self._sensor.listen(lambda sample: ObsManager._on_lidar(weak_self, sample))

    @staticmethod
    def _on_lidar(weak_self, sample):
        self = weak_self()
        if self is not None and self._queue is not None:
            points = np.frombuffer(sample.raw_data, dtype=np.float32).reshape(-1, 4)
            self._queue.put((sample.frame, sample.timestamp, points))

    def get_observation(self):
        snapshot = self._world.get_snapshot()
        deadline = time.monotonic() + self._timeout
        while True:
            try:
                frame, timestamp, points = self._queue.get(timeout=max(0, deadline - time.monotonic()))
            except Empty as exc:
                raise RuntimeError(f'LiDAR timed out waiting for frame {snapshot.frame}') from exc
            if frame < snapshot.frame:
                continue
            if frame != snapshot.frame:
                raise RuntimeError(f'LiDAR frame {frame} is ahead of world frame {snapshot.frame}')
            count = len(points)
            if count > self._max_points:
                raise ValueError(f'LiDAR frame {frame} has {count} points, exceeds max_points={self._max_points}')
            data = np.zeros((self._max_points, 4), dtype=np.float32)
            data[:count] = points
            return {'frame': frame, 'timestamp': np.float64(timestamp), 'count': count, 'data': data}

    def clean(self):
        if self._sensor and self._sensor.is_alive:
            self._sensor.stop()
            self._sensor.destroy()
        self._sensor = self._world = self._queue = None
