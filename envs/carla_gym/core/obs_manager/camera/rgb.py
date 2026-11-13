"""Adapted from https://github.com/zhejz/carla-roach/ CC-BY-NC 4.0 license."""

import numpy as np

import weakref
import carla
from queue import Queue, Empty
import time
from gym import spaces

from envs.carla_gym.core.obs_manager.obs_manager import ObsManagerBase
from envs.carla_gym.utils.constants import DISTORT_IMAGES


class ObsManager(ObsManagerBase):
    """
    Template configs:
    obs_configs = {
        "module": "camera.rgb",
        "location": [-5.5, 0, 2.8],
        "rotation": [0, -15, 0],
        "frame_stack": 1,
        "width": 1920,
        "height": 1080
    }
    frame_stack: [Image(t-2), Image(t-1), Image(t)]
    """

    def __init__(self, obs_configs):

        self._sensor_type = 'camera.rgb'

        self._height = obs_configs['height']
        self._width = obs_configs['width']
        self._fov = obs_configs['fov']
        self._channels = 3
        self._include_timestamp = bool(obs_configs.get('include_timestamp', False))
        self._sensor_tick = float(obs_configs.get('sensor_tick', 0.0))
        self._attributes = dict(obs_configs.get('attributes', {}))
        self._distort_images = bool(obs_configs.get('distort_images', DISTORT_IMAGES))

        # Coordinates are forward-right-up https://carla.readthedocs.io/en/latest/ref_sensors/
        location = carla.Location(
            x=float(obs_configs['location'][0]),
            y=float(obs_configs['location'][1]),
            z=float(obs_configs['location'][2]))
        rotation = carla.Rotation(
            roll=float(obs_configs['rotation'][0]),
            pitch=float(obs_configs['rotation'][1]),
            yaw=float(obs_configs['rotation'][2]))

        self._camera_transform = carla.Transform(location, rotation)

        self._sensor = None
        self._queue_timeout = 10.0
        self._image_queue = None

        super(ObsManager, self).__init__()

    def _define_obs_space(self):

        fields = {
            'frame': spaces.Discrete(2**32-1),
            'data': spaces.Box(low=0, high=255,
                               shape=(self._height, self._width, self._channels), dtype=np.uint8),
        }
        if self._include_timestamp:
            fields['timestamp'] = spaces.Box(low=0, high=np.inf, shape=(), dtype=np.float64)
        self.obs_space = spaces.Dict(fields)

    def attach_ego_vehicle(self, parent_actor):
        self._image_queue = Queue()

        self._world = parent_actor.vehicle.get_world()
        settings = self._world.get_settings()
        if self._sensor_tick and (not settings.synchronous_mode or settings.fixed_delta_seconds is None
                                  or abs(self._sensor_tick - settings.fixed_delta_seconds) > 1e-6):
            raise ValueError('RGB sensor_tick must equal the synchronous world fixed_delta_seconds')

        bp = self._world.get_blueprint_library().find("sensor."+self._sensor_type)
        bp.set_attribute('image_size_x', str(self._width))
        bp.set_attribute('image_size_y', str(self._height))
        bp.set_attribute('fov', str(self._fov))
        if self._sensor_tick:
            bp.set_attribute('sensor_tick', str(self._sensor_tick))

        if self._distort_images:
            # set in leaderboard
            # https://github.com/carla-simulator/leaderboard/blob/8956c4e0c53bfa24e2bd0ccb1a5269ce47770a57/leaderboard/autoagents/agent_wrapper.py#L100
            bp.set_attribute('lens_circle_multiplier', str(3.0))
            bp.set_attribute('lens_circle_falloff', str(3.0))
            bp.set_attribute('chromatic_aberration_intensity', str(0.5))
            bp.set_attribute('chromatic_aberration_offset', str(0))

        for key, value in self._attributes.items():
            if key in ('image_size_x', 'image_size_y', 'fov', 'sensor_tick'):
                raise ValueError('Use the dedicated RGB setting for ' + key)
            if not bp.has_attribute(key):
                raise ValueError('Unknown RGB blueprint attribute: ' + key)
            bp.set_attribute(key, str(value))


        self._sensor = self._world.spawn_actor(bp, self._camera_transform, attach_to=parent_actor.vehicle)
        weak_self = weakref.ref(self)
        self._sensor.listen(lambda image: self._parse_image(weak_self, image))

    def get_observation(self):
        snapshot = self._world.get_snapshot()
        deadline = time.monotonic() + self._queue_timeout
        while True:
            try:
                frame, timestamp, data = self._image_queue.get(timeout=max(0, deadline - time.monotonic()))
            except Empty as exc:
                raise RuntimeError(f'RGB sensor timed out waiting for frame {snapshot.frame}') from exc
            if frame < snapshot.frame:
                continue
            if frame != snapshot.frame:
                raise RuntimeError(f'RGB sensor frame {frame} is ahead of world frame {snapshot.frame}')
            obs = {'frame': frame, 'data': data}
            if self._include_timestamp:
                obs['timestamp'] = np.float64(timestamp)
            return obs

    def clean(self):
        if self._sensor and self._sensor.is_alive:
            self._sensor.stop()
            self._sensor.destroy()
        self._sensor = None
        self._world = None

        self._image_queue = None

    @staticmethod
    def _parse_image(weak_self, carla_image):
        self = weak_self()

        if self is None or self._image_queue is None:
            return
        bgra = np.frombuffer(carla_image.raw_data, dtype=np.uint8).reshape(
            carla_image.height, carla_image.width, 4)
        # Copy only RGB, rather than retaining a four-channel image per camera.
        np_img = np.ascontiguousarray(bgra[:, :, 2::-1])

        # np_img = np.moveaxis(np_img, -1, 0)
        # image = cv2.resize(image, (self._res_x, self._res_y), interpolation=cv2.INTER_AREA)
        # image = np.float32
        # image = (image.astype(np.float32) - 128) / 128

        self._image_queue.put((carla_image.frame, carla_image.timestamp, np_img))
