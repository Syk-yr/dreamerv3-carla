import weakref
import collections
import math
import glob
import sys
import numpy as np

import os
from envs.utils.misc import *


import carla

# ==============================================================================
# -- Global functions ----------------------------------------------------------
# ==============================================================================
def get_actor_display_name(actor, truncate=50):
    name = ' '.join(actor.type_id.replace('_', '.').title().split('.')[1:])
    return (name[:truncate - 1] + u'\u2026') if len(name) > truncate else name
# ==============================================================================
# -- LaneInvasionSensor --------------------------------------------------------
# ==============================================================================
class LaneInvasionSensor(object):
    def __init__(self, parent_actor):
        self.sensor = None
        self._parent = parent_actor
        # self.hud = hud
        world = self._parent.get_world()
        bp = world.get_blueprint_library().find('sensor.other.lane_invasion')
        self.sensor = world.spawn_actor(bp, carla.Transform(), attach_to=self._parent)
        # We need to pass the lambda a weak reference to self to avoid circular
        # reference.
        weak_self = weakref.ref(self)
        self.text = []
        self.sensor.listen(lambda event: LaneInvasionSensor._on_invasion(weak_self, event))

    @staticmethod
    def _on_invasion(weak_self, event):
        self = weak_self()
        if not self:
            return
        lane_types = set(x.type for x in event.crossed_lane_markings)
        self.text = [ str(x).split()[-1] for x in lane_types]
        # '%r' %
        # self.hud.notification('Crossed line %s' % ' and '.join(text))

# ==============================================================================
# -- ObstacleSensor ------------------------------------------------------------
# ==============================================================================
class ObstacleSensor(object):
    def __init__(self, parent_actor):
        self.sensor = None
        self._parent = parent_actor
        # self.hud = hud
        world = self._parent.get_world()
        bp = world.get_blueprint_library().find('sensor.other.obstacle')
        bp.set_attribute('distance', '10')
        bp.set_attribute('debug_linetrace', "True")
        bp.set_attribute('only_dynamics',"True")
        self.sensor = world.spawn_actor(bp, carla.Transform(), attach_to=self._parent)
        # We need to pass the lambda a weak reference to self to avoid circular
        # reference.
        weak_self = weakref.ref(self)
        self.other_actor = None
        self.distance = 0.0
        self.sensor.listen(lambda event: ObstacleSensor._on_invasion(weak_self, event))

    def __del__(self):
      if self.sensor is not None and self.sensor.is_alive:
        if self.sensor.is_listening:
          self.sensor.stop()
        self.sensor.destroy()
      self.sensor = None
      self._parent = None
      self.other_actor = None
      self.distance = 0.0

    @staticmethod
    def _on_invasion(weak_self, event):
        self = weak_self()
        if not self:
            return
        if event.distance <= 9:
          self.distance = event.distance
          self.other_actor = event.other_actor
        else:
          self.distance = 0.0
          self.other_actor = None
        # '%r' %
        # self.hud.notification('Crossed line %s' % ' and '.join(text))
# ==============================================================================
# -- CollisionSensor -----------------------------------------------------------
# ==============================================================================
class CollisionSensor(object):
  def __init__(self, parent_actor):
    self.sensor = None
    self.history = []
    self._parent = parent_actor
    world = self._parent.get_world()
    bp = world.get_blueprint_library().find('sensor.other.collision')
    self.sensor = world.spawn_actor(bp, carla.Transform(), attach_to=self._parent)
    # We need to pass the lambda a weak reference to self to avoid circular
    # reference.
    weak_self = weakref.ref(self)
    self.sensor.listen(lambda event: CollisionSensor._on_collision(weak_self, event))

  def get_collision_history(self):
    history = collections.defaultdict(int)
    for frame, intensity in self.history:
      history[frame] += intensity
    return history

  def __del__(self):
    if self.sensor is not None and self.sensor.is_alive:
      if self.sensor.is_listening:
        self.sensor.stop()
      self.sensor.destroy()
    self.sensor = None
    self.history = []
    self._parent = None

  @staticmethod
  def _on_collision(weak_self, event):
    self = weak_self()
    if not self:
      return
    actor_type = get_actor_display_name(event.other_actor)
    # self.hud.notification('Collision with %r' % actor_type)
    impulse = event.normal_impulse
    intensity = math.sqrt(impulse.x**2 + impulse.y**2 + impulse.z**2)
    self.history.append((event.frame, intensity))
    if len(self.history) > 1:
      self.history.pop(0)

# ==============================================================================
# -- Measurements- -----------------------------------------------------------
# ==============================================================================
class Measurements(object):
  def __init__(self, actor, map):
    self.actor = actor
    self.map = map
    self.R = self.actor.bounding_box.extent.x
    self.current_wpt = self.map.get_waypoint(location=self.actor.get_location())
    self.lane_width = self.current_wpt.lane_width

  def get_waypoint_xyz(self):
    """
    Get the (x,y) waypoint of current ego position
      if t != 0 and None, return the wpt of last moment
      if t == 0 and None wpt: return self.starts
    """
    waypoint = self.map.get_waypoint(location=self.actor.get_location())
    if waypoint:
      self.current_wpt = waypoint
      return np.array(
        (waypoint.transform.location.x, waypoint.transform.location.y,
        waypoint.transform.rotation.yaw % 360))
    else:
      return self.current_wpt
  
  def get_waypoint(self):
    return self.map.get_waypoint(location=self.actor.get_location())
  
  def get_ego_xy(self):
    ego_loc = self.actor.get_location()
    return ego_loc.x,ego_loc.y

  
  
  
  



    



        
    
    


   
  # def _create_vehicle_bluepprint(self, actor_filter, color=None, number_of_wheels=[4]):
  #   """Create the blueprint for a specific actor type.
  #   Args:
  #     actor_filter: a string indicating the actor type, e.g, 'vehicle.lincoln*'.
  #   Returns:
  #     bp: the blueprint object of carla.
  #   """
  #   blueprints = self.world.get_blueprint_library().filter(actor_filter)
  #   return random.choice(blueprints)


  # self.collision_hist = [] # The collision history
  # self.collision_hist_l = 1 # collision history length
  # self.collision_bp = self.world.get_blueprint_library().find('sensor.other.collision')

  # self.collision_sensor.listen(lambda event: get_collision_hist(event))
  # def get_collision_hist(event):
  #   impulse = event.normal_impulse
  #   intensity = np.sqrt(impulse.x**2 + impulse.y**2 + impulse.z**2)
  #   self.collision_hist.append(intensity)
  #   if len(self.collision_hist) > self.collision_hist_l:
  #     self.collision_hist.pop(0)
  # self.collision_hist = []
  # self.sensors.append(self.collision_sensor)

    '''
    # Lidar sensor
    self.lidar_data = Queue()
    self.lidar_height = 2.1
    self.lidar_trans = carla.Transform(carla.Location(x=0.0, z=self.lidar_height))
    self.lidar_bp = self.world.get_blueprint_library().find('sensor.lidar.ray_cast')
    self.lidar_bp.set_attribute('channels', '32')
    self.lidar_bp.set_attribute('range', '5000')

    # Camera sensor
    self.camera_img = np.zeros((self.obs_size, self.obs_size, 3), dtype=np.uint8)
    self.camera_trans = carla.Transform(carla.Location(x=0.8, z=1.7))
    self.camera_bp = self.world.get_blueprint_library().find('sensor.camera.rgb')
    # Modify the attributes of the blueprint to set image resolution and field of view.
    self.camera_bp.set_attribute('image_size_x', str(self.obs_size))
    self.camera_bp.set_attribute('image_size_y', str(self.obs_size))
    self.camera_bp.set_attribute('fov', '110')
    # Set the time in seconds between sensor captures
    self.camera_bp.set_attribute('sensor_tick', '0.2')
'''


    '''
    # Add lidar sensor
    self.lidar_sensor = self.world.spawn_actor(self.lidar_bp, self.lidar_trans, attach_to=self.ego)
    # self.lidar_sensor.listen(lambda data: get_lidar_data(data))
    self.lidar_sensor.listen(lambda data: sensor_callback(data))

    # def get_lidar_data(data):
    #   self.lidar_data = data
    def sensor_callback(sensor_data):
      self.lidar_data.put((sensor_data.frame, sensor_data))
   
    # Add camera sensor
    self.camera_sensor = self.world.spawn_actor(self.camera_bp, self.camera_trans, attach_to=self.ego)
    self.camera_sensor.listen(lambda data: get_camera_img(data))
    def get_camera_img(data):
      array = np.frombuffer(data.raw_data, dtype = np.dtype("uint8"))
      array = np.reshape(array, (data.height, data.width, 4))
      array = array[:, :, :3]
      array = array[:, :, ::-1]
      self.camera_img = array
 '''