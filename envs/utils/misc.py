#!/usr/bin/env python

# Copyright (c) 2019: Jianyu Chen (jianyuchen@berkeley.edu).
#
# This file is modified from <https://github.com/carla-simulator/carla>:
# Copyright (c) 2018 Intel Labs.
# authors: German Ros (german.ros@intel.com)
#
# This work is licensed under the terms of the MIT license.
# For a copy, see <https://opensource.org/licenses/MIT>.

import matplotlib.pyplot as plt
import math
import numpy as np

import carla
import pygame
from matplotlib.path import Path
import skimage
from envs.utils.agents.navigation import controller
from envs.utils.coordinates import pos_nearby
# from sympy import *
ANGLE = np.pi / 180
ANGLE_1 = 180 / np.pi
PI = np.pi
def get_speed(vehicle):
  """
  Compute speed of a vehicle in Kmh
  :param vehicle: the vehicle for which speed is calculated
  :return: speed as a float in Kmh
  """
  vel = vehicle.get_velocity()
  return math.sqrt(vel.x ** 2 + vel.y ** 2)

def get_dist(a,b):
  return math.sqrt(a**2 + b ** 2)

def get_delta_yaw(wpt_yaw,ego_yaw):
  """
  calculate the delta yaw between ego and current waypoint
  """
  delta_yaw = (wpt_yaw - ego_yaw) % 360
  if 180 <= delta_yaw and delta_yaw <= 360:
    delta_yaw -= 360
  elif -360 <= delta_yaw and delta_yaw <= -180:
    delta_yaw += 360
  return delta_yaw

def transform_to_xy_yaw(point):
  return np.array([point.location.x, point.location.y, (point.rotation.yaw % 360)])

def get_future_target_angle(target_waypoint,ego_pos):
  angles = np.zeros(3,)
  for i,point in enumerate(target_waypoint):
    if i > 2:
      break
    idx = np.argmin([np.linalg.norm(p[0:2] - ego_pos[0:2]) for p in point])
    angles[i] = get_delta_yaw(point[idx][2],ego_pos[2])
  return angles
  

def get_future_wpt_angle(current_wpt, distances,ego_yaw):
    """
    Get next wpts in distances
    params:
        distances: list of int/float, the dist of wpt which user wants to get
    return:
        future_angles: np.array, <current_wpt, wpt(dist_i)> correspond to the dist in distances
    """
    angles = []
    current_road_heading = current_wpt.transform.rotation.yaw % 360
    for d in distances:
      next_points = current_wpt.next(d)
      if len(next_points) and next_points[0]:
        wpt_yaw = next_points[0].transform.rotation.yaw % 360
        delta_heading = get_delta_yaw(wpt_yaw,  ego_yaw)
        angles.append(delta_heading)
      else:
        angles.append(0.0)
    return np.array(angles, dtype=np.float32)
  
def get_heading(angles):
  return np.array([np.cos(angles), np.sin(angles)])

def get_wpt_xy(wpt):
  return np.array([wpt.transform.location.x,wpt.transform.location.y])
# def intersection_otherlane(current_wpt,wpt_yaw,ego_loc):
#   # 自车(2.45,1.06,0.755)
#   # 道路宽3.5
#   # Get x, y and yaw of the actor
#   dist = Norm(ego_loc - current_wpt)
#   y_w = np.fabs(dist * np.cos(wpt_yaw))
#   return y_w

def wpt_to_xy_yaw(wpt):
  return np.array([wpt.transform.location.x,wpt.transform.location.y, \
    wpt.transform.rotation.yaw % 360])

def cal_curv(point, d):
  point_np = wpt_to_xy_yaw(point)
  next_point = point.next(d)
  prev_point = point.previous(d)
  if len(next_point) > 0 and len(prev_point) > 0 and next_point[0] and prev_point[0]:
    next_waypoint = wpt_to_xy_yaw(next_point[0])
    prev_waypoint = wpt_to_xy_yaw(prev_point[0])
    if len(next_point) > 1:
      next_waypoint = wpt_to_xy_yaw(next_point[1])
    if len(prev_point) > 1:
      prev_waypoint = wpt_to_xy_yaw(prev_point[1])
    return Norm(2 * point_np[0:2] - next_waypoint[0:2] - prev_waypoint[0:2]) / (d**2)
  else:
    return 0.0

def isActorInSide(actor_ploy,points):
  for p in points:
    if isInSide(actor_ploy, p):
      return True
  return False

def isInSide(ploy, point):
  x1,y1 = ploy[0][0],ploy[0][1]
  x2,y2 = ploy[1][0],ploy[1][1]
  x3,y3 = ploy[2][0],ploy[2][1]
  x4,y4 = ploy[3][0],ploy[3][1]
  x,y = point[0],point[1]
  a = GetCross(x1,y1,x2,y2,x,y)
  c = GetCross(x2,y2,x3,y3,x,y)
  b = GetCross(x3,y3,x4,y4,x,y)
  d = GetCross(x4,y4,x1,y1,x,y)
  return (a*b>=0 and c*d>=0)

def GetCross(x1,y1,x2,y2,x,y):
    a=(x2-x1,y2-y1)
    b=(x-x1,y-y1)
    return a[0]*b[1]-a[1]*b[0]

# def delta_angle_between(theta_1, theta_2):
#   """
#   Compute the delta angle between theta_1 & theta_2(both in degree)
#   params:
#       theta: float
#   return:
#       delta_theta: float, in [-pi, pi]
#   """
#   theta_1 = theta_1 % 360
#   theta_2 = theta_2 % 360
#   delta_theta = theta_2 - theta_1
#   if 180 <= delta_theta and delta_theta <= 360:
#       delta_theta -= 360
#   elif -360 <= delta_theta and delta_theta <= -180:
#       delta_theta += 360
#   return delta_theta * ANGLE

def get_info(vehicle):
  """
  Get the full info of a vehicle
  :param vehicle: the vehicle whose info is to get
  :return: a tuple of x, y positon, yaw angle and half length, width of the vehicle
  """
  trans = vehicle.get_transform()
  x = trans.location.x
  y = trans.location.y
  yaw = trans.rotation.yaw
  l = vehicle.bounding_box.extent.x
  w = vehicle.bounding_box.extent.y
  info = np.array([x, y, yaw, l, w])
  return info


def get_local_pose(global_pose, ego_pose):
  """
  Transform vehicle to ego coordinate
  :param global_pose: surrounding vehicle's global pose
  :param ego_pose: ego vehicle pose
  :return: tuple of the pose of the surrounding vehicle in ego coordinate
  """
  x, y, yaw = global_pose
  ego_x, ego_y, ego_yaw = ego_pose
  R = np.array([[np.cos(ego_yaw), np.sin(ego_yaw)],
                [-np.sin(ego_yaw), np.cos(ego_yaw)]])
  vec_local = R.dot(np.array([x - ego_x, y - ego_y]))
  yaw_local = yaw - ego_yaw
  local_pose = (vec_local[0], vec_local[1], yaw_local)
  return local_pose


def get_pixel_info(local_info, d_behind, obs_range, image_size):
  """
  Transform local vehicle info to pixel info, with ego placed at lower center of image.
  Here the ego local coordinate is left-handed, the pixel coordinate is also left-handed,
  with its origin at the left bottom.
  :param local_info: local vehicle info in ego coordinate
  :param d_behind: distance from ego to bottom of FOV
  :param obs_range: length of edge of FOV
  :param image_size: size of edge of image
  :return: tuple of pixel level info, including (x, y, yaw, l, w) all in pixels
  """
  x, y, yaw, l, w = local_info
  x_pixel = (x + d_behind) / obs_range * image_size
  y_pixel = y / obs_range * image_size + image_size / 2
  yaw_pixel = yaw
  l_pixel = l / obs_range * image_size
  w_pixel = w / obs_range * image_size
  pixel_tuple = (x_pixel, y_pixel, yaw_pixel, l_pixel, w_pixel)
  return pixel_tuple


def get_poly_from_info(info):
  """
  Get polygon for info, which is a tuple of (x, y, yaw, l, w) in a certain coordinate
  :param info: tuple of x,y position, yaw angle, and half length and width of vehicle
  :return: a numpy array of size 4x2 of the vehicle rectangle corner points position
  """
  x, y, yaw, l, w = info
  poly_local = np.array([[l, w], [l, -w], [-l, -w], [-l, w]]).transpose()
  R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
  poly = np.matmul(R, poly_local).transpose() + np.repeat([[x, y]], 4, axis=0)
  return poly


def get_pixels_inside_vehicle(pixel_info, pixel_grid):
  """
  Get pixels inside a vehicle, given its pixel level info (x, y, yaw, l, w)
  :param pixel_info: pixel level info of the vehicle
  :param pixel_grid: pixel_grid of the image, a tall numpy array pf x, y pixels
  :return: the pixels that are inside the vehicle
  """
  poly = get_poly_from_info(pixel_info)
  p = Path(poly)  # make a polygon
  grid = p.contains_points(pixel_grid)
  isinPoly = np.where(grid == True)
  pixels = np.take(pixel_grid, isinPoly, axis=0)[0]
  return pixels


def get_lane_dis(waypoints, x, y):
  """
  Calculate distance from (x, y) to waypoints.
  :param waypoints: a list of list storing waypoints like [[x0, y0], [x1, y1], ...]
  :param x: x position of vehicle
  :param y: y position of vehicle
  :return: a tuple of the distance and the closest waypoint orientation
  """
  dis_min = 1000
  waypt = waypoints[0]
  for pt in waypoints:
    d = np.sqrt((x-pt[0])**2 + (y-pt[1])**2)
    if d < dis_min:
      dis_min = d
      waypt=pt
  vec = np.array([x - waypt[0], y - waypt[1]])
  lv = np.linalg.norm(np.array(vec))
  w = np.array([np.cos(waypt[2]/180*np.pi), np.sin(waypt[2]/180*np.pi)])
  cross = np.cross(w, vec/lv)
  dis = - lv * cross
  return dis, w

def get_target_dis(target, x, y):
  """
  Calculate distance from (x, y) to waypoints.
  :param waypoints: a list of list storing waypoints like [[x0, y0], [x1, y1], ...]
  :param x: x position of vehicle
  :param y: y position of vehicle
  :return: a tuple of the distance and the closest waypoint orientation
  """
  d = np.sqrt((x-target[0])**2 + (y-target[1])**2)
  vec = np.array([x - target[0], y - target[1]])
  lv = np.linalg.norm(np.array(vec))
  w = np.array([np.cos(target[2]/180*np.pi), np.sin(target[2]/180*np.pi)])
  cross = np.cross(w, vec/lv)
  dis = - lv * cross
  return dis, w
def vec_decompose(vec_to_be_decomposed, direction):
  """
  Decompose the vector along the direction vec
  params:
      vec_to_be_decomposed: np.array, shape:(2,)
      direction: np.array, shape:(2,); |direc| = 1
  return:
      vec_longitudinal
      vec_lateral
          both with sign
  """
  assert vec_to_be_decomposed.shape[0] == 2, direction.shape[0] == 2
  lon_scalar = np.inner(vec_to_be_decomposed, direction)
  lat_vec = vec_to_be_decomposed - lon_scalar * direction
  lat_scalar = np.linalg.norm(lat_vec) * np.sign(lat_vec[0] * direction[1] -
                                                  lat_vec[1] * direction[0])
  return np.array([lon_scalar, lat_scalar], dtype=np.float32)


def get_preview_lane_dis(waypoints, x, y, idx=2):
  """
  Calculate distance from (x, y) to a certain waypoint
  :param waypoints: a list of list storing waypoints like [[x0, y0], [x1, y1], ...]
  :param x: x position of vehicle
  :param y: y position of vehicle
  :param idx: index of the waypoint to which the distance is calculated
  :return: a tuple of the distance and the waypoint orientation
  """
  if len(waypoints) - 1 < idx:
    return 0,[0,0]
  waypt = waypoints[idx]
  vec = np.array([x - waypt[0], y - waypt[1]])
  lv = np.linalg.norm(np.array(vec))
  w = np.array([np.cos(waypt[2]/180*np.pi), np.sin(waypt[2]/180*np.pi)])
  cross = np.cross(w, vec/lv)
  dis = - lv * cross
  
  return dis, w

def get_change_lane(delta_yaw):
  if np.fabs(delta_yaw)<25:
    return 0
  elif delta_yaw >= 25:
    return -1
  else:
    return 1


def id_(dist,isLeft):
  if isLeft:
    if np.fabs(dist) <= 3:
      return 2
    elif 3 < dist <= 9:
      return 1
    elif dist > 9:
      return 0
    elif -9 < dist < -3:
      return 3
    elif dist < -9:
      return 4
  else:
    if np.fabs(dist) <= 3:
      return 8
    elif 3 < dist <= 9:
      return 7
    elif dist > 9:
      return 6
    elif -9 <= dist < -3:
      return 9
    elif dist < -9:
      return 10

def cal_TH(P_actors, start, end):
  index = 0
  TH = 0
  while start > end:
    if P_actors[start] is not None:
      j = start - 1
      while j >= end and P_actors[j] is None:
        j -= 1
      if j < end:
        break
      else:
        j_act = transform_to_xy_yaw(P_actors[j].get_transform())
        s_act = transform_to_xy_yaw(P_actors[start].get_transform())
        half_l = P_actors[start].bounding_box.extent.x
        half_l_j = P_actors[j].bounding_box.extent.x
        dist = np.fabs(get_dist_sign(s_act,j_act))  - half_l - half_l_j
        TH += dist / (Norm(location_to_xy(P_actors[start].get_velocity())) + 0.01)
        index += 1
        start = j
    else:
        start -= 1
  return TH / index if index != 0 else 0

def cal_P5_TH(ego_v, P5_dists):
  l = len(P5_dists)
  if l == 0:
    return 16.0 / (ego_v + 0.001)
  P5_dists.sort(key = lambda x : x[0]) # 变成里list[()]
  TH = 0
  for i in range(l):
    if i == 0:
      TH += P5_dists[i][0] / (ego_v + 0.001)
    else:
      TH += (P5_dists[i][0] - P5_dists[i - 1][0]) / (P5_dists[i - 1][1] + 0.001) 
  return TH / l

def isLaneCan(waypoint):
  if waypoint is not None:
    if waypoint.lane_width >= 3.2:
      return True
  return False

def delta_vec_decompose(v_t_absolute,ego_yaw):
  ego_heading = np.float32(ego_yaw / 180.0 * np.pi)
  ego_heading_vec = np.array(
        [np.cos(ego_heading),
          np.sin(ego_heading)])
  return vec_decompose(v_t_absolute, ego_heading_vec)



def is_within_distance_ahead(target_location, current_location, orientation, max_distance):
  """
  Check if a target object is within a certain distance in front of a reference object.

  :param target_location: location of the target object
  :param current_location: location of the reference object
  :param orientation: orientation of the reference object
  :param max_distance: maximum allowed distance
  :return: True if target object is within max_distance ahead of the reference object
  """
  target_vector = np.array([target_location.x - current_location.x, target_location.y - current_location.y])
  norm_target = np.linalg.norm(target_vector)
  if norm_target > max_distance:
    return False

  forward_vector = np.array(
    [math.cos(math.radians(orientation)), math.sin(math.radians(orientation))])
  d_angle = math.degrees(math.acos(np.dot(forward_vector, target_vector) / norm_target))

  return d_angle < 90.0


def compute_magnitude_angle(target_location, current_location, orientation):
  """
  Compute relative angle and distance between a target_location and a current_location

  :param target_location: location of the target object
  :param current_location: location of the reference object
  :param orientation: orientation of the reference object
  :return: a tuple composed by the distance to the object and the angle between both objects
  """
  target_vector = np.array([target_location.x - current_location.x, target_location.y - current_location.y])
  norm_target = np.linalg.norm(target_vector)

  forward_vector = np.array([math.cos(math.radians(orientation)), math.sin(math.radians(orientation))])
  d_angle = math.degrees(math.acos(np.dot(forward_vector, target_vector) / norm_target))

  return (norm_target, d_angle)

def set_carla_transform_2(pose):
  """Get a carla transform object given pose.
  Args:
      pose: [x, y, z, pitch, roll, yaw].
  Returns:
      transform: the carla transform object
  """
  transform = carla.Transform()
  transform.location.x = pose[0]
  transform.location.y = pose[1]
  transform.location.z = pose[2]
  transform.rotation.pitch = pose[3]
  transform.rotation.roll = pose[4]
  transform.rotation.yaw = pose[5]
  return transform

def distance_vehicle(waypoint, vehicle_transform):
  loc = vehicle_transform.location
  dx = waypoint.transform.location.x - loc.x
  dy = waypoint.transform.location.y - loc.y
  return math.sqrt(dx * dx + dy * dy)

# def distance_vehicle_2(waypoint, vehicle_transform):
#   loc = vehicle_transform.location
#   dx = waypoint[0] - loc.x
#   dy = waypoint[1] - loc.y
#   return math.sqrt(dx * dx + dy * dy)

  
def set_carla_transform(pose):
  """
  Get a carla transform object given pose.
  :param pose: list if size 3, indicating the wanted [x, y, yaw] of the transform
  :return: a carla transform object
  """
  transform = carla.Transform()
  transform.location.x = pose[0]
  transform.location.y = pose[1]
  transform.location.z = 1.0
  transform.rotation.yaw = pose[2]
  return transform

def set_carla_location(pose):
  """
  Get a carla transform object given pose.
  :param pose: list if size 3, indicating the wanted [x, y, yaw] of the transform
  :return: a carla transform object
  """
  loc = carla.Location()
  loc.x = pose[0]
  loc.y = pose[1]
  loc.z = 0.1
  return loc
def set_carla_rotation(yaw):
  rot = carla.Rotation()
  rot.pitch = 0.0
  rot.roll = 0.0
  rot.yaw = yaw % 360
  return rot

def Norm(pos):
  return np.linalg.norm(pos)

def location_to_xy(point):
  return np.array([point.x,point.y])

def get_dist_sign(P_loc, act_loc):
  delta_loc = act_loc[0:2] - P_loc[0:2]
  road_heading = get_heading(P_loc[2] * ANGLE)
  delta_yaw = np.fabs(get_delta_yaw(act_loc[2],P_loc[2]) * ANGLE)
  dist = Norm(delta_loc)
  if np.inner(delta_loc, road_heading) < 0:
    dist = -dist
  if delta_yaw < 0.174:
     return dist
  else:
    return delta_yaw * (dist  / (2 * np.sin(delta_yaw / 2 + 1e-6))) # theta * R

def display_to_rgb(display, obs_size):
  """
  Transform image grabbed from pygame display to an rgb image uint8 matrix
  :param display: pygame display input
  :param obs_size: rgb image size
  :return: rgb image uint8 matrix
  """
  rgb = np.fliplr(np.rot90(display, 3))  # flip to regular view
  rgb = skimage.transform.resize(rgb, (obs_size, obs_size))  # resize
  rgb = rgb * 255
  return rgb

def rgb_to_display_surface(rgb, display_size):
  """
  Generate pygame surface given an rgb image uint8 matrix
  :param rgb: rgb image uint8 matrix
  :param display_size: display size
  :return: pygame surface
  """
  surface = pygame.Surface((display_size, display_size)).convert()
  display = skimage.transform.resize(rgb, (display_size, display_size))
  display = np.flip(display, axis=1)
  display = np.rot90(display, 1)
  pygame.surfarray.blit_array(surface, display)
  return surface

def setup_PID(vehicle, setting):
  """
  This function creates a PID controller for the vehicle passed to it 
  """
  args_lateral_dict = {
          'K_P': 2,
          'K_D': 0.2,
          'K_I': 0.07,
          'dt': setting.fixed_delta_seconds
          }
  args_long_dict = {
          'K_P': 1,
          'K_D': 0.0,
          'K_I': 0.75,
          'dt': setting.fixed_delta_seconds
          }
  PID = controller.VehiclePIDController(vehicle,args_lateral=args_lateral_dict,args_longitudinal=args_long_dict)
  return PID

def info2normalized_state_vector(state_info):# ,use_state_2
  '''
  params: dict of ego state(velocity_t, accelearation_t, dist, command, delta_yaw_t, dyaw_dt_t)
  type: np.array
  return: array of size[9,], torch.Tensor (v_x, v_y, a_x, a_y
                                            delta_yaw, dyaw, d_lateral, action_last,
                                            future_angles)
  '''
  end_target = state_info["end_target"]
  velocity_t = state_info['velocity_t']
  accel_t = state_info['acceleration_t']
  delta_yaw_t = np.array(state_info['delta_yaw_t']).reshape((1, )) / 2.0
  dyaw_dt_t = np.array(state_info['dyaw_dt_t']).reshape((1, )) /2.0
  lateral_dist_t = state_info['lateral_dist_t'].reshape((1, )) * 3.0
  action_last = state_info['action_t'] * 5.0
  future_angles = state_info['angles_t'] 
  delta_target = state_info['delta_target']
  # if use_state_2:
  #   weight = np.array([4,8])
  # else:
  weight = np.array([3,9])
  ego_state = list(np.concatenate([end_target, velocity_t, accel_t, delta_yaw_t, dyaw_dt_t, \
    lateral_dist_t, future_angles, action_last],axis=0)) * weight[0] # * 2  #* 3
  # print( list(np.concatenate([end_target, velocity_t, accel_t, delta_yaw_t, dyaw_dt_t, \
  #   lateral_dist_t, future_angles, action_last],axis=0)))
  task_state = list(np.concatenate([delta_target,state_info["task"]],axis=0)) * weight[1] #* 9
  # print(list(np.concatenate([delta_target,state_info["task"]],axis=0)))
  env_state = np.concatenate([state_info["P1"],state_info["P0"],state_info["P2"],state_info["P3"],state_info["P4"],state_info["aveP0"],
      state_info["P5"],state_info["aveP1"],
      state_info["P7"],state_info["P6"],state_info["P8"],state_info["P9"],state_info["P10"],state_info["aveP2"],
  ],axis=0)
  # print(np.concatenate([state_info["P1"],state_info["P0"],state_info["P2"],state_info["P3"],state_info["P4"],state_info["aveP0"],
  #     state_info["P5"],state_info["aveP1"],
  #     state_info["P7"],state_info["P6"],state_info["P8"],state_info["P9"],state_info["P10"],state_info["aveP2"],
  # ],axis=0))
  # print(len(env_state))
  # print("velocity_t  ", velocity_t)
  # print("accel_t  ",accel_t)
  # print("delta_yaw_t  ",delta_yaw_t)
  # print("dyaw_dt_t  ",dyaw_dt_t)
  # print("lateral_dist_t  ",lateral_dist_t)
  # print("action_last  ",action_last)
  # print("future_angles  ",future_angles)
  # print("P0  ",state_info["P0"])
  # print("P1  ",state_info["P1"])
  # print("P2  ",state_info["P2"])
  # print("P3  ",state_info["P3"])
  # print("P4  ",state_info["P4"])
  # print("P5  ",state_info["P5"])
  # print("P6  ",state_info["P6"])
  # print("P7  ",state_info["P7"])
  # print("P8  ",state_info["P8"])
  # print("P9  ",state_info["P9"])
  # print("P10  ",state_info["P10"])
  # print("aveP0  ",state_info["aveP0"])
  # print("aveP1  ",state_info["aveP1"])
  # print("aveP2  ",state_info["aveP2"])
  # print("task  ",state_info["task"])
  info_vec = np.concatenate([ego_state,task_state,env_state],axis=0)
  info_vec = info_vec.squeeze()
  # print(info_vec)
  # print(len(info_vec))
  return info_vec

# def info2state_vector(state_info):# 174
#   '''
#   params: dict of ego state(velocity_t, accelearation_t, dist, command, delta_yaw_t, dyaw_dt_t)
#   type: np.array
#   return: array of size[9,], torch.Tensor (v_x, v_y, a_x, a_y
#                                             delta_yaw, dyaw, d_lateral, action_last,
#                                             future_angles)
#   '''
#   # 17
#   end_target = state_info["end_target"] # 2
#   velocity_t = state_info['velocity_t'] # 2
#   accel_t = state_info['acceleration_t'] # 2 
#   ego_head = state_info['ego_heading'] # 朝向 2
#   delta_yaw_t = np.array(state_info['delta_yaw_t']).reshape((1, )) / 2# 1
#   dyaw_dt_t = np.array(state_info['dyaw_dt_t']).reshape((1, ))  / 2# 1
#   lateral_dist_t = np.array(state_info['lateral_dist_t']).reshape((1, )) * 3  # 1
#   action_last = state_info['action_t'] * 5.0 # 3
#   future_angles = state_info['angles_t'] # 3
  
#   task_state = state_info['task'] # 2
#   delta_target = state_info['delta_target'] # 2
#   weight = np.array([3,9])
#   actor_info,line_info = state_info["actor_info"],state_info["line_info"]
#   ego_state = list(np.concatenate([end_target, velocity_t, accel_t, ego_head,delta_yaw_t, dyaw_dt_t, \
#     lateral_dist_t, future_angles, action_last],axis=0)) * weight[0] # 17
#   task_state = list(np.concatenate([delta_target,state_info["task"]],axis=0)) * weight[1] # 4
#   actor_info = list(np.concatenate(actor_info,axis=0)) # 72
#   line_info = list(np.concatenate(line_info,axis=0)) # 3*5
#   actor_info = np.concatenate([actor_info[:30],line_info[:5],actor_info[30:42],line_info[5:10],actor_info[42:],line_info[10:]])
#   info_vec = np.concatenate([ego_state,task_state,actor_info],axis=0)
#   info_vec = info_vec.squeeze()
#   state_avg,state_std = state_avg_std()
#   info_vec = (info_vec -  state_avg) / (state_std + 1e-5)
#   # print(info_vec)
#   # print(len(actor_info))
#   return info_vec


def info2state_vector(state_info):# 78 20221023 # 85 20230318 # 79 20230405
  '''
  params: dict of ego state(velocity_t, accelearation_t, dist, command, delta_yaw_t, dyaw_dt_t)
  type: np.array
  return: array of size[9,], torch.Tensor (v_x, v_y, a_x, a_y
                                            delta_yaw, dyaw, d_lateral, action_last,
                                            future_angles)
  '''
  # 17
  end_target = state_info["end_target"] # 2
  velocity_t = state_info['velocity_t'] # 2
  accel_t = state_info['acceleration_t'] # 2 
  ego_head = state_info['ego_heading'] # 朝向 2
  delta_yaw_t = np.array(state_info['delta_yaw_t']).reshape((1, )) / 2# 1
  dyaw_dt_t = np.array(state_info['dyaw_dt_t']).reshape((1, ))  / 2# 1
  lateral_dist_t = np.array(state_info['lateral_dist_t']).reshape((1, )) * 3  # 1
  action_last = state_info['action_t'] * 5.0 # 3
  future_angles = state_info['angles_t'] # 3

  lane_type = np.array(state_info['lane_type']).reshape((1, ))
  # ego_target_pos = np.array(state_info['ego_target_pos']).reshape((1, ))

  # task_state = state_info['task'] # 2
  delta_target = state_info['delta_target'] # 2
  weight = np.array([1,3])
  act_info = state_info["actor_info_7"]
#   line_info = state_info["line_info"]
  ego_state = list(np.concatenate([end_target, delta_target, delta_target,velocity_t, accel_t, \
                                   ego_head, delta_yaw_t, dyaw_dt_t, lateral_dist_t, future_angles,\
                                     action_last, lane_type],axis=0)) * weight[0] # 17+4
  # task_state = list(np.concatenate([delta_target,state_info['task']],axis=0)) * weight[1] # 4
  actor_info = act_info.copy()
  actor_info[:,2] = 10 / actor_info[:,2]
  for i in range(7):
     if actor_info[i,2] <= 0.1:
        actor_info[i] = np.zeros(7,)
  actor_info = list(np.concatenate(actor_info,axis=0)) # 72
#   line_info = list(np.concatenate(line_info,axis=0)) # 3*5
  # actor_info = np.concatenate([actor_info[6:24],line_info[:5],actor_info[30:36],line_info[5:10],actor_info[48:66],line_info[10:]]) # 18 + 6 +18 +5 +5 +5=57
  # actor_info = np.concatenate([actor_info[0:18],line_info[:5],actor_info[18:24],line_info[5:10],actor_info[24:],line_info[10:]]) # 18 + 6 +18 +5 +5 +5=57
  # actor_info = np.concatenate([actor_info[0:21],line_info[:5],actor_info[21:28],line_info[5:10],actor_info[28:],line_info[10:]])
  # actor_info[2::7] = 1/(np.array(actor_info[2::7])+1e-6)
  actor_info = np.concatenate([actor_info])#,line_info[7:10],line_info[2:5],line_info[12:]])
  info_vec = np.concatenate([ego_state,actor_info],axis=0)
  info_vec = info_vec.squeeze()
  
  # state_avg,state_std = state_avg_std_78()
  # info_vec = (info_vec -  state_avg) / (state_std + 1e-5)
  # print(info_vec)
  # print(len(actor_info))
  return info_vec


def info2state_vector_APF(state_info):# 78 20221023 # 85 20230318 # 79 20230405
  '''
  params: dict of ego state(velocity_t, accelearation_t, dist, command, delta_yaw_t, dyaw_dt_t)
  type: np.array
  return: array of size[9,], torch.Tensor (v_x, v_y, a_x, a_y
                                            delta_yaw, dyaw, d_lateral, action_last,
                                            future_angles)
  '''
  # 17
  end_target = state_info["end_target"] # 2
  velocity_t = state_info['velocity_t'] # 2
  accel_t = state_info['acceleration_t'] # 2 
  ego_head = state_info['ego_heading'] # 朝向 2
  delta_yaw_t = np.array(state_info['delta_yaw_t']).reshape((1, )) / 2# 1
  dyaw_dt_t = np.array(state_info['dyaw_dt_t']).reshape((1, ))  / 2# 1
  lateral_dist_t = np.array(state_info['lateral_dist_t']).reshape((1, )) * 3  # 1
  action_last = state_info['action_t'] * 5.0 # 3
  future_angles = state_info['angles_t'] # 3
  ego_body = state_info['ego_body']
  
  # task_state = state_info['task'] # 2
  delta_target = state_info['delta_target'] # 2
  weight = np.array([2,3])
  actor_info,line_info = state_info["actor_info_7_APF"],state_info["line_info_APF"]
  ego_state = list(np.concatenate([end_target, delta_target,end_target, delta_target,ego_body,velocity_t, accel_t, ego_head,delta_yaw_t, dyaw_dt_t, \
    lateral_dist_t, future_angles, action_last],axis=0)) * weight[0] # 17+4
  # task_state = list(np.concatenate([delta_target,state_info['task']],axis=0)) * weight[1] # 4
  actor_info = list(np.concatenate(actor_info,axis=0)) # 72
  line_info = list(np.concatenate(line_info,axis=0)) # 3*5
  actor_info = np.concatenate([actor_info[0:27],line_info[2:5],actor_info[27:36],line_info[7:10],actor_info[36:],line_info[12:]])
  info_vec = np.concatenate([ego_state,actor_info],axis=0)
  info_vec = info_vec.squeeze()
  
  # state_avg,state_std = state_avg_std_78()
  # info_vec = (info_vec -  state_avg) / (state_std + 1e-5)
  # print(info_vec)
  # print(len(actor_info))
  return info_vec

def info2state_vector_3(state_info):# 78 20221023
  '''
  params: dict of ego state(velocity_t, accelearation_t, dist, command, delta_yaw_t, dyaw_dt_t)
  type: np.array
  return: array of size[9,], torch.Tensor (v_x, v_y, a_x, a_y
                                            delta_yaw, dyaw, d_lateral, action_last,
                                            future_angles)
  '''
  # 17
  end_target = state_info["end_target"] # 2
  velocity_t = state_info['velocity_t'] # 2
  accel_t = state_info['acceleration_t'] # 2 
  ego_head = state_info['ego_heading'] # 朝向 2
  delta_yaw_t = np.array(state_info['delta_yaw_t']).reshape((1, )) / 2# 1
  dyaw_dt_t = np.array(state_info['dyaw_dt_t']).reshape((1, ))  / 2# 1
  lateral_dist_t = np.array(state_info['lateral_dist_t']).reshape((1, )) * 3  # 1
  action_last = state_info['action_t'] * 5.0 # 3
  future_angles = state_info['angles_t'] # 3
  delta_target = state_info['delta_target'] # 2
  actor_info = state_info["actors_state"]
  ego_state = list(np.concatenate([end_target, delta_target,velocity_t, accel_t, ego_head,delta_yaw_t, dyaw_dt_t, \
    lateral_dist_t, future_angles, action_last],axis=0))
  actor_info = list(np.concatenate(actor_info,axis=0)) # 25
  info_vec = np.concatenate([ego_state,actor_info],axis=0)
  info_vec = info_vec.squeeze()
  return info_vec


# Quintic G2-splines for trajectory planning of autonomous vehicles
def get_weight(PA,PB,weight):
  x0 = PA[0]
  x1 = weight[1]*np.cos(PA[2])
  x2 = 0.5 * (weight[3]*np.cos(PA[2]) - weight[1]**2* PA[3] * np.sin(PA[2]))
  x3 = 10 * (PB[0]-PA[0]) - (6 * weight[1] + 1.5 * weight[3])*np.cos(PA[2]) \
                                                - (4*weight[2] - 0.5 * weight[4])*np.cos(PB[2]) \
                                                + 1.5 * weight[1]**2*PA[3]*np.sin(PA[2]) \
                                                - 0.5 * weight[2]**2*PB[3]*np.sin(PB[2])
  x4 = -15 * (PB[0]-PA[0]) + (8*weight[1]+1.5*weight[3])*np.cos(PA[2]) +(7*weight[2]-weight[4])*np.cos(PB[2])-1.5 * weight[1]**2*PA[3]*np.sin(PA[2]) + weight[2]**2*PB[3]*np.sin(PB[2])
  x5 = 6 * (PB[0]-PA[0]) - (3*weight[1]+0.5*weight[3])*np.cos(PA[2]) -(3*weight[2]- 0.5 * weight[4])*np.cos(PB[2])+ 0.5 * weight[1]**2*PA[3]*np.sin(PA[2]) - 0.5 * weight[2]**2*PB[3]*np.sin(PB[2])
  y0 = PA[1]
  y1 = weight[1]*np.sin(PA[2])
  y2 = 0.5 * (weight[3]*np.sin(PA[2]) + weight[1]**2*PA[3] * np.cos(PA[2]))
  y3 = 10 * (PB[1]-PA[1]) - (6 * weight[1] + 1.5 * weight[3])*np.sin(PA[2]) - (4*weight[2] - 0.5 * weight[4])*np.sin(PB[2]) - 1.5 * weight[1]**2*PA[3]*np.cos(PA[2]) + 0.5 * weight[2]**2*PB[3]*np.cos(PB[2])
  y4 = -15 * (PB[1]-PA[1]) + (8*weight[1]+1.5*weight[3])*np.sin(PA[2]) +(7*weight[2]-weight[4])*np.sin(PB[2]) + 1.5 * weight[1]**2*PA[3]*np.cos(PA[2]) - weight[2]**2*PB[3]*np.cos(PB[2])
  y5 = 6 * (PB[1]-PA[1]) - (3*weight[1]+0.5*weight[3])*np.sin(PA[2]) -(3*weight[2]- 0.5 * weight[4])*np.sin(PB[2]) - 0.5 * weight[1]**2*PA[3]*np.cos(PA[2]) + 0.5 * weight[2]**2*PB[3]*np.cos(PB[2])
  # print([x0,x1,x2,x3,x4,x5])
  # print([y0,y1,y2,y3,y4,y5])
  return np.array([x0,x1,x2,x3,x4,x5]),np.array([y0,y1,y2,y3,y4,y5])

def get_mid(point1,point2,delta_angle):
  mid_point = (point1+point2) / 2
  dis = Norm(point1[0:2]-point2[0:2])
  R = dis / (np.sin(delta_angle) * 2)
  dis = R  * (1 - np.cos(delta_angle))
  mid_point[0] -= dis * np.sin(mid_point[2] * ANGLE)
  mid_point[1] += dis * np.cos(mid_point[2]*ANGLE)
  return mid_point

def get_mid_point(point1,point2,n):
  delta_theta = get_delta_yaw(point2[2],point1[2])
  delta_point = (point2- point1)/ n
  if np.abs(delta_theta) < 3:
    return [delta_point*i+point1 for i in range(1,n)]
  else:
    delta_angle = np.fabs(delta_theta / n)*ANGLE
    mid = get_mid(point1,point2,delta_angle)
    if n == 2:
      return [mid]
    elif n == 4:
      return [get_mid(point1,mid,delta_angle),mid,get_mid(mid,point2,delta_angle)]
    else:
      mmid1 = get_mid(point1,mid,delta_angle)
      mmid2 = get_mid(mid,point2,delta_angle)
      return [get_mid(point1,mmid1,delta_angle),mmid1,get_mid(mmid1,mid,delta_angle),mid,get_mid(mid,mmid2,delta_angle),mmid2,get_mid(mmid2,point2,delta_angle)]

def get_points(point1,point2,dist):
  num = 2
  if  4 <= dist < 8:
    num = 2
  elif 8<= dist < 16:
    num = 4
  else:
    num = 8
  return get_mid_point(point1,point2,num),num-1

def check_lane(waypoints,end_length = 150, end_id = 100):
  new_waypoints = [waypoints[0],waypoints[1]]
  ego_to_end = Norm(waypoints[0][0:2] - waypoints[1][0:2])
  k = 2
  nums = len(waypoints)
  while ego_to_end < 0.01:
    new_waypoints.pop()
    new_waypoints.append(waypoints[k])
    k += 1
    if k >= nums:
      break
    ego_to_end = Norm(new_waypoints[0][0:2] - new_waypoints[1][0:2])
  index = 1
  # mmid = []
  for i in range(k,len(waypoints)):
    p0p1 = new_waypoints[index][0:2] - new_waypoints[index-1][0:2]
    p1p2 = waypoints[i][0:2] - new_waypoints[index][0:2]
    if np.dot(p0p1,p1p2) > 0:
      dist = Norm(p1p2)
      if dist >= 4:
        # mmid.append(new_waypoints[index])
        mid_points,num_mid = get_points(new_waypoints[index],waypoints[i],dist)
        # mmid+= mid_points
        new_waypoints += mid_points
        index += num_mid
        # mmid.append(waypoints[i+1])
      elif dist < 0.8:
        continue
      new_waypoints.append(waypoints[i])
      index += 1
      ego_to_end += dist
      if ego_to_end >= end_length or index >= end_id:
        # waypoints = np.array(new_waypoints)
        break
  return new_waypoints,ego_to_end

def get_waypoints_lens(waypoints):
  sum = 0
  for i in range(1,len(waypoints)):
    dist = Norm(waypoints[i][0:2] - waypoints[i-1][0:2])
    sum += dist
  return dist

def get_road_state(map,actor,is_wpt=False,is_wpt_np=False,is_road_head=False):
    wpt = map.get_waypoint(actor.get_location())
    if is_wpt:
      return wpt
    wpt_np =  wpt_to_xy_yaw(wpt)
    if is_wpt_np:
      return wpt_np
    if is_road_head:
      return get_heading(math.radians(wpt_np[2]))

def get_action_state(actor, is_pos=False, is_speed=False,is_head=False,is_acc=False):
  actor_pos = transform_to_xy_yaw(actor.get_transform())
  if is_pos:
    return actor_pos
  actor_heading = get_heading(math.radians(actor_pos[2]))
  if is_head:
    return actor_heading
  if is_speed:
    velocity = actor.get_velocity()
    velocity = location_to_xy(velocity)
    velocity = vec_decompose(velocity, actor_heading)
    return velocity
  if is_acc:
    acc = actor.get_acceleration()
    acc = location_to_xy(acc)
    acc = vec_decompose(acc, actor_heading)
    return acc
  
def cal_min_dist(ego_center,act_center,ego2actor_R):
  dist = 256
  for i in ego_center:
    for j in act_center:
      d = np.sum((i-j)**2)
      dist = d if dist > d else dist
  return np.sqrt(dist) - ego2actor_R#if dist > 2*R else 0

def get_actor_ploy(actor):
    # Get x, y and yaw of the actor
    trans=actor.get_transform()
    x=trans.location.x
    y=trans.location.y
    yaw=math.radians(trans.rotation.yaw % 360)
    # Get length and width
    l=actor.bounding_box.extent.x
    w=actor.bounding_box.extent.y
    # Get bounding box polygon in the actor's local coordinate
    # 获取角色局部坐标中的边界框多边形
    poly_local=np.array([[l,w],[l,-w],[-l,-w],[-l,w]]).transpose()
    # Get rotation matrix to transform to global coordinate
    R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    # Get global bounding box polygon
    poly=np.matmul(R,poly_local).transpose()+np.repeat([[x,y]],4,axis=0)
    poly = list(poly)
    poly.append((poly[0]+poly[1]) / 2)
    poly.append((poly[1]+poly[2]) / 2)
    poly.append((poly[2]+poly[3]) / 2)
    poly.append((poly[3]+poly[0]) / 2)

    return np.array(poly)

def get_cir_actor(pos,yaw,actor):
  center = np.zeros((5,2))
  delta_l = actor.bounding_box.extent.x * 2 / 6
  half_w = actor.bounding_box.extent.y
  vector = np.array([np.cos(yaw),np.sin(yaw)]) * delta_l
  Radiu = math.sqrt(delta_l**2+half_w**2)
  center[0] = pos + vector * 2
  center[1] = pos + vector
  center[2] = pos 
  center[3] = pos - vector
  center[4] = pos - vector * 2
  # theta = np.linspace(0, 2*np.pi, 100)
  # pp = pos+ vector*4
  # for i in center:
  #   a = Radiu*np.cos(theta)+i[0]
  #   b = Radiu*np.sin(theta)+i[1]
  #   plt.plot(a,b,c='red')
  # plt.scatter(center[:,0],center[:,1])
  # plt.scatter(pp[0],pp[1])
  # print(Radiu-delta_l)
  # plt.show()
  return center,Radiu
# def get_cir_actor(pos,yaw,actor):
#   center = np.zeros((5,2))
#   delta_l = actor.bounding_box.extent.x / 5
#   half_w = actor.bounding_box.extent.y
#   vector = np.array([np.cos(yaw),np.sin(yaw)]) * delta_l
#   Radiu = math.sqrt(delta_l**2+half_w**2)
#   center[0] = pos + vector * 4
#   center[1] = pos + vector * 2
#   center[2] = pos
#   center[3] = pos - vector * 2
#   center[4] = pos - vector * 4
  # theta = np.linspace(0, 2*np.pi, 100)
  # pp = pos+ np.array([np.cos(yaw),np.sin(yaw)])*5*delta_l
  # for i in center:
  #   a = Radiu*np.cos(theta)+i[0]
  #   b = Radiu*np.sin(theta)+i[1]
  #   plt.plot(a,b,c='red')
  # plt.scatter(center[:,0],center[:,1])
  # plt.scatter(pp[0],pp[1])
  # print(Radiu-(np.linalg.norm(pp-center[0])))
  # delta_l = delta_l * 5 * 2 / 6
  # Radiu = math.sqrt(delta_l**2+half_w**2)
  # vector = np.array([np.cos(yaw),np.sin(yaw)]) * delta_l
  # center[0] = pos + vector * 2
  # print(Radiu-(np.linalg.norm(pp-center[0])))
  # plt.show()
  return center,Radiu

def get_lat_dist(road_head,center,wpt_np):
  return np.cross(road_head, center - wpt_np[0:2])



def create_box(world,ego_pos,ego_head,ego_wpt_np,draw_box =False):
    actor_box = [None] * 12
    box_center_pos = np.zeros((12,2))
    dist = Norm(ego_pos[0:2])
    theta = np.arctan2(ego_pos[1],ego_pos[0])*180/PI
    
    d = np.dot(ego_head, ego_pos[0:2]) # 驶入环岛的时候
    target_pos = "other"
    tar_yaw = "other_yaw"
    ego_pos = 'other'
    
    if  -32.5 < d < -10:#25.25< dist < 33.25 and
        # target_pos = "insert"
        # tar_yaw = "insert_yaw"
        ego_pos='insert'
    elif dist <= 21.75 :# and curv >= 0.0460:
        target_pos = "roundabout2"
        tar_yaw = "roundabout2_yaw"
        ego_pos='roundabout_small'
    elif dist <= 26.5 :#and curv >= 0.0396:
        target_pos = "roundabout1"
        tar_yaw = "roundabout1_yaw"
        ego_pos='roundabout2_big'
    
    pos = pos_nearby(target_pos)
    delta_yaw = pos_nearby(tar_yaw)
    box_center_yaw = np.zeros(12,)
    ll = [3,1.75]
    for i in range(12):
        delta_len = pos[i][0]
        yaw = (math.radians(ego_wpt_np[2]) + pos[i][1]) ## ego_pos
        delta_v = np.array([np.cos(yaw),np.sin(yaw)])
        box_center_pos[i] = (delta_v * delta_len) + ego_wpt_np[0:2]
        # # 获取角色局部坐标中的边界框多边形
        # 逆时针
        if i >= 5:
            poly_local=np.array([[3,1.75],[3,-1.75],[-3,-1.75],[-3,1.75]]).transpose()
            ll = [3,1.75]
        else:
            poly_local=np.array([[3,1.75],[3,-9.25],[-3,-9.25],[-3,1.75]]).transpose()
            ll = [3,5.5]
        if d > -10 and dist <= 26.5 and i < 5:
            poly_local=np.array([[3,1.75],[3,-5.25],[-3,-5.25],[-3,1.75]]).transpose()
            ll = [3,3.5]
        if d > -10 and dist <= 25.5 and (6 < i < 10): # 环岛行使
            if 70 < theta < 103 or 164 < theta < 180 or -30 < theta < 7.5 or -115 < theta < -80 or -180<theta<-164:
                poly_local=np.array([[3,7.25],[3,-1.75],[-3,-1.75],[-3,7.25]]).transpose()
                ll = [3,4.5]
                ego_pos = 'insert_road'
        # # Get rotation matrix to transform to global coordinate
        yaw = delta_yaw[i] + math.radians(ego_wpt_np[2])# ego_pos
        box_center_yaw[i] = math.degrees(yaw)
        R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
        # # Get global bounding box polygon
        actor_box[i]=np.matmul(R,poly_local).transpose()+np.repeat([box_center_pos[i]],4,axis=0)
        # # if dist <= 21.25 and (i == 0 or i == 6):
        # #     # plt.scatter(box_center_pos[i,0],box_center_pos[i,0])
        # #     plt.plot(actor_box[i][:,0],actor_box[i][:,1],c='r')

        # box_center = np.mean(actor_box[i],axis=0)
        # world.debug.draw_box(carla.BoundingBox(set_carla_location(box_center), \
        #                                        carla.Vector3D(ll[0],ll[1],0.05)), \
        #                                         set_carla_rotation(box_center_yaw[i]), \
        #                                         0.1, carla.Color(255,0,0,0),0.1)
        
    # if draw_box:
    #     for i in range(12):
    #         if target_pos == "insert" and (i < 2 or 4 < i < 9):
    #             world.debug.draw_box(carla.BoundingBox(set_carla_location(box_center_pos[i]), carla.Vector3D(1.75,3,0.05)), set_carla_rotation(box_center_yaw[i]), 0.1, carla.Color(255,0,0,0),0.1)
    #         elif dist< 24 and (6 < i < 10):
    #             if 70< theta < 103 or 164 < theta < 180 or -30 < theta < 7.5 or -115 < theta < -80 or -180<theta<-164:
    #                 box_center_pos[i] = np.mean(actor_box[i],axis=0)
    #                 world.debug.draw_box(carla.BoundingBox(set_carla_location(box_center_pos[i]), carla.Vector3D(3,3,0.05)), set_carla_rotation(box_center_yaw[i]), 0.1, carla.Color(255,0,0,0),0.1)
    #             else:
    #                 world.debug.draw_box(carla.BoundingBox(set_carla_location(box_center_pos[i]), carla.Vector3D(3,1.75,0.05)), set_carla_rotation(box_center_yaw[i]), 0.1, carla.Color(255,0,0,0),0.1)
    #         else:
    #             world.debug.draw_box(carla.BoundingBox(set_carla_location(box_center_pos[i]), carla.Vector3D(3,1.75,0.05)), set_carla_rotation(box_center_yaw[i]), 0.1, carla.Color(255,0,0,0),0.1)
    return actor_box,ego_pos

def change_actor_info_12to7(actor_info,P_actors):
    # [是否可行车道，与本车道偏移，相对距离，相对速度，加速度，换道意图]
    # 0=0-1,1=2,2=3-4,3=5-6,4=7-8,5=9,6=10-11
    n = actor_info.shape[1]
    act_info = np.zeros((7,n))
    nums_near = [1,2,3,5,8,9,10]
    nums_far = [0,2,4,6,7,9,11]
    nums_nears = [1,2,3,5,8,9,10]
    # for i in range(len(act_info)):
    #     act_info[i] = actor_info[nums[i]]
    #     if nums_next[i] == -1:
    #         continue
    #     if P_actors[nums[i]] is None and P_actors[nums_next[i]] is not None:
    #         act_info[i] = actor_info[nums_next[i]]
    # return act_info
    for i in range(len(act_info)):
        if P_actors[nums_near[i]] is not None:
          act_info[i] = actor_info[nums_near[i]]
        else:
          nums_nears[i] = nums_far[i]
          act_info[i] = actor_info[nums_far[i]]
    return act_info,nums_nears

def change_actor_dist_12to7(actor_dist):
    # [是否可行车道，与本车道偏移，相对距离，相对速度，加速度，换道意图]
    # 0=0-1,1=2,2=3-4,3=5-6,4=7-8,5=9,6=10-11
    act_dist = np.zeros((7,))
    tag = [1,2,3,5,8,9,10]
    tag_2 = [0,2,4,6,7,9,11]
    for i in range(len(act_dist)):
      act_dist[i] = np.min([actor_dist[tag[i]],actor_dist[tag_2[i]]])
    return act_dist

def get_APF_actor_7(P_actors):
    actors = [None]*7
    nums = [1,2,3,5,8,9,10]
    nums_next = [0,-1,4,6,7,-1,11]
    for i in range(7):
        actors[i] = P_actors[nums[i]]
        if nums_next[i] == -1:
            continue
        if P_actors[nums[i]] is None and P_actors[nums_next[i]] is not None:
            actors[i] = P_actors[nums_next[i]]
    return actors

def get_APF_tag(tag, pos,delta_v):
    is_tag = False
    k = 1
    if tag == 'insert' and pos in [0,1,3]:
        is_tag = True
        delta_v[0] = max(0,-delta_v[0])
        delta_v[1] = max(0,-delta_v[1])
        k = delta_v.dot(delta_v)**0.5
    elif tag == 'insert_road' and pos in [3,4,5]:
        is_tag = True
        delta_v[0] = max(0,-delta_v[0])
        delta_v[1] = max(0,-delta_v[1])
        k = delta_v.dot(delta_v)**0.5
    else:
        if pos in [0,1]:
            k = max(0,delta_v[1])
        elif pos in [4,5]:
            k = max(0, -delta_v[1])
        elif pos == 3:
            k = max(0,delta_v[0])
    return k, is_tag



def get_pos(tag,actor_info,P_actors,ego_pos):
    pos = -1
    need = []
    dist = []
    if tag == 'insert':
        need_pos = [0,1,2,5,6]
        for k in need_pos:
            if P_actors[k] == None:
                continue
            delta_yaw = get_delta_yaw(P_actors[k].get_transform().rotation.yaw % 360, ego_pos[2])
            if np.fabs(delta_yaw) >= 10 and actor_info[pos,2] <= 8:
                need.append(k)
                dist.append(actor_info[k,2])
        if len(need) == 0:
            return -1
        pos = np.argmin(dist)
        pos = need[pos]
    elif tag == 'insert_road':
        need_pos = [5,6,7,8,9]
        for k in need_pos:
            if P_actors[k] == None:
                continue
            delta_yaw = get_delta_yaw(P_actors[k].get_transform().rotation.yaw % 360, ego_pos[2])
            if np.fabs(delta_yaw) >= 10 and actor_info[pos,2] <= 8:
                need.append(k)
                dist.append(actor_info[k,2])
        if len(need) == 0:
            return -1
        pos = np.argmin(dist)
        pos = need[pos]
    return pos
def get_pos_2(tag,actor_dist,P_actors,ego_pos):
    pos = -1
    need = []
    dist = []
    if tag == 'insert':
        need_pos = [0,1,2,5,6]
        for k in need_pos:
            if P_actors[k] == None:
                continue
            delta_yaw = get_delta_yaw(P_actors[k].get_transform().rotation.yaw % 360, ego_pos[2])
            if np.fabs(delta_yaw) >= 20 or actor_dist[pos] <= 8:
                need.append(k)
                dist.append(actor_dist[k])
        if len(need) == 0:
            return -1
        pos = np.argmin(dist)
        pos = need[pos]
    elif tag == 'insert_road':
        need_pos = [5,6,7,8,9]
        for k in need_pos:
            if P_actors[k] == None:
                continue
            delta_yaw = get_delta_yaw(P_actors[k].get_transform().rotation.yaw % 360, ego_pos[2])
            if np.fabs(delta_yaw) >= 20 or actor_dist[pos] <= 8:
                need.append(k)
                dist.append(actor_dist[k])
        if len(need) == 0:
            return -1
        pos = np.argmin(dist)
        pos = need[pos]
    return pos
import math
def dist_between_points(p1, p2):
    """平面2点距离"""
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

def solve(P1,P2):
  """求直线A、B、C参数"""
  if math.isclose(P1[1], P2[1]):
    A,B,C = 0,1,-P1[1]
  elif math.isclose(P1[0], P2[0]):
    A,B,C = 1,0,-P1[0]
  else:
    A = (P2[1] - P1[1]) / (P1[0] - P2[0])
    B = 1
    C = -A * P1[0] - P1[1]
  return [A, B, C]

def dist_to_point(p, line, P1, P2) -> tuple:
  """点到线段距离"""
  # 点到直线距离
  dist = abs(line[0] * p[0] + line[1] * p[1] + line[2]) / math.sqrt(line[0] ** 2 + line[1] ** 2)

  # 垂足坐标
  X = (line[1] ** 2 * p[0] - line[0] * line[1] * p[1] - line[0] * line[2]) / (line[0] ** 2 + line[1] ** 2)
  Y = (line[0] ** 2 * p[1] - line[0] * line[1] * p[0] - line[1] * line[2]) / (line[0] ** 2 + line[1] ** 2)
  P = [X, Y]

  if contains(P, line, P1, P2):
    # 垂足在线段内
    return dist
  else:
      # 同理，return float('inf')
      return float('inf')

def contains(item, line, P1, P2):
    """判断直线上的点是否在线段内"""
    if line[0] == 0:
      # x轴平行
      return min(P1[0], P2[0]) <= item[0] <= max(P1[0], P2[0]) and math.isclose(item[1], P1[1])
    elif line[1] == 0:
      # y轴平行
      return min(P1[1], P2[1]) <= item[1] <= max(P1[1], P2[1]) and math.isclose(item[0], P1[0])
    else:
      return min(P1[0], P2[0]) <= item[0] <= max(P1[0], P2[0]) and min(
          P1[1], P2[1]) <= item[1] <= max(P1[1], P2[1])

def get_ont_polygon(actor):
  # Get x, y and yaw of the actor
  (x, y, yaw, l, w) = get_info(actor)
  # Get bounding box polygon in the actor's local coordinate
  # 获取角色局部坐标中的边界框多边形
  yaw = yaw % 360 * ANGLE
  l = l * 1.1
  w = w * 1.1
  poly_local=np.array([[l,w],[l,-w],[-l,-w],[-l,w]]).transpose()
  # Get rotation matrix to transform to global coordinate
  R=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
  # Get global bounding box polygon
  poly=np.matmul(R,poly_local).transpose()+np.repeat([[x,y]],4,axis=0)
  return poly

def Point_is_in_polygon(p,poly):
  # 判断点是否在矩形内
  d1 = ((poly[1]-poly[0]) @ (p-poly[0])) * ((poly[3]-poly[2]) @ (p-poly[2]))
  d2 = ((poly[2]-poly[1]) @ (p-poly[1])) * ((poly[0]-poly[3]) @ (p-poly[3]))
  if d1 >= 0 and d2 >= 0:
    return True
  return False


def get_ploys_is_collision(ego_ploys,actor_ploys):
  for P in ego_ploys:
    if Point_is_in_polygon(P,actor_ploys):
      return True
  for P in actor_ploys:
    if Point_is_in_polygon(P,ego_ploys):
      return True
  return False

def get_min_dist(ego_ploys,actor_ploys):
  lst = []
  if get_ploys_is_collision(ego_ploys,actor_ploys):
    return 0.001
  
  for P1 in ego_ploys: # 顶点距离
    for P2 in actor_ploys:
      lst.append(dist_between_points(P1, P2))
          
  ind = [[0,1],[1,2],[2,3],[3,0]]
  line_ego = []
  line_actor = []
  for i in ind:
    line_ego.append(solve(ego_ploys[i[0]],ego_ploys[i[1]]))
    line_actor.append(solve(actor_ploys[i[0]],actor_ploys[i[1]]))
  for i,L in enumerate(line_ego): # 顶点到边的距离
    for P in actor_ploys:
      lst.append(dist_to_point(P,L,ego_ploys[ind[i][0]],ego_ploys[ind[i][1]]))
  for i,L in enumerate(line_actor):
    for P in ego_ploys:
      lst.append(dist_to_point(P,L,actor_ploys[ind[i][0]],actor_ploys[ind[i][1]]))
  return min(lst)
    

# 已知车辆的位置速度和加速度，以恒定加速度和横白角速度求下一时刻的位置，速度和加速度
# array([ -6.45535564, -41.10935974,  -0.08250525,   0.99659063,4.54118156,   0.06044006,   1.21370482,   1.95169663,-2.76379275])
# array([ -6.47551632, -40.8817749 ,  -0.08320882,   0.99653213, 4.59568787,  -0.05404007,   1.09100485,  -2.353724  , 2.57260513])
def CTRA(x, y, v, a, yaw, yaw_rate, dt):
  if True:
    x = x + v[0] / yaw_rate * (math.sin(yaw + yaw_rate * dt) - math.sin(yaw)) \
      + a[0] / yaw_rate ** 2 * (yaw_rate * dt + math.cos(yaw + yaw_rate * dt) - math.cos(yaw))
    y = y + v[1] / yaw_rate * (-math.cos(yaw + yaw_rate * dt) + math.cos(yaw)) \
      + a[1] / yaw_rate ** 2 * (yaw_rate * dt + math.sin(yaw + yaw_rate * dt) - math.sin(yaw))
    v = v + a * dt
    yaw = yaw + yaw_rate * dt
  else:
    x = x + v * math.cos(yaw) * dt + 0.5 * a * math.cos(yaw) * dt ** 2
    y = y + v * math.sin(yaw) * dt + 0.5 * a * math.sin(yaw) * dt ** 2
    v = v + a * dt
    yaw = yaw + yaw_rate * dt
  return np.array(x, y, v[0],v[1], a[0],a[1], yaw, yaw_rate)


def path_bounding(map,routeplanner,starts,dests,end_id):
    for i in range(7):
        start = np.array(starts[i])
        ego_loc = set_carla_location(start) # Location(x=127.077606, y=-3.082350, z=0.074458)
        for j in range(7):
            end_point = np.array(dests[j])
            waypoints, _ = routeplanner.run_step(ego_loc, end_point, end_id, True) #, _, self.vehicle_front
            waypoints = np.array(waypoints)[:end_id]
            path = []
            for point in waypoints:
                loc = set_carla_location(point)
                wpt = map.get_waypoint(loc)
                if wpt.left_lane_marking.type == carla.LaneMarkingType.Solid or \
                    wpt.left_lane_marking.type == carla.LaneMarkingType.SolidSolid:
                    left_wpt = np.array([0,0,0])
                else:
                    left_wpt = wpt.get_left_lane()
                    if left_wpt is not None and left_wpt.lane_width >= 3:
                        left_wpt = transform_to_xy_yaw(left_wpt.transform)
                    else:
                        left_wpt = np.array([0,0,0])
                if wpt.right_lane_marking.type == carla.LaneMarkingType.Solid or \
                    wpt.right_lane_marking.type == carla.LaneMarkingType.SolidSolid:
                    right_wpt = np.array([0,0,0])
                else:
                    right_wpt = wpt.get_right_lane()
                    if right_wpt is not None and right_wpt.lane_width >= 3:
                        right_wpt = transform_to_xy_yaw(right_wpt.transform)
                    else:
                        right_wpt = np.array([0,0,0])
                path.append([left_wpt,point,right_wpt])
            path = np.array(path)
            plt.scatter(path[:,1,0],path[:,1,1],c='r')
            plt.scatter(path[:,0,0],path[:,0,1],c='b')
            plt.scatter(path[:,2,0],path[:,2,1],c='c')
            plt.savefig('gym_carla/envs/path_pic/'+str(i)+'_'+str(j)+'.png')
            plt.show()
            plt.close()
    return path


def cal_ego_taget(ego_point,waypoint,cur,delta_len):
    for i in range(cur,len(waypoint)):
      target_point = waypoint[i]
      delta_x = target_point[0] - ego_point[0]
      delta_y = target_point[1] - ego_point[1]
      head = [math.cos(ego_point[2]*np.pi/180),math.sin(ego_point[2]*np.pi/180)]
      delta_theta = delta_x*head[0] + delta_y*head[1]
      delta_dis = math.sqrt(delta_x**2 + delta_y**2)
      if delta_theta > 0 and delta_dis > delta_len:
          return target_point,i
    return waypoint[cur],cur
    
