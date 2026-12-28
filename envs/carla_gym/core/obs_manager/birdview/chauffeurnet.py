"""Adapted from https://github.com/zhejz/carla-roach/ CC-BY-NC 4.0 license."""

import numpy as np

import carla
from gym import spaces
import cv2 as cv
from collections import deque
from pathlib import Path

from envs.carla_gym.core.obs_manager.obs_manager import ObsManagerBase
from envs.carla_gym.utils.traffic_light import TrafficLightHandler
from envs.carla_gym.utils.obstacles import obstacle_boxes
from envs.carla_gym.core.obs_manager.birdview.warp_utils import warp_map_mask

from envs.carla_gym.core.obs_manager.birdview.map_cache import load_map_data

COLOR_BLACK = (0, 0, 0)
COLOR_RED = (255, 0, 0)
COLOR_GREEN = (0, 255, 0)
COLOR_BLUE = (0, 0, 255)
COLOR_CYAN = (0, 255, 255)
COLOR_MAGENTA = (255, 0, 255)
COLOR_MAGENTA_2 = (255, 140, 255)
COLOR_YELLOW = (255, 255, 0)
COLOR_YELLOW_2 = (160, 160, 0)
COLOR_WHITE = (255, 255, 255)
COLOR_ALUMINIUM_0 = (238, 238, 236)
COLOR_ALUMINIUM_2 = (180, 180, 180)
COLOR_ALUMINIUM_3 = (136, 138, 133)
COLOR_ALUMINIUM_5 = (46, 52, 54)


def tint(color, factor):
    r, g, b = color
    r = int(r + (255-r) * factor)
    g = int(g + (255-g) * factor)
    b = int(b + (255-b) * factor)
    r = min(r, 255)
    g = min(g, 255)
    b = min(b, 255)
    return (r, g, b)


class ObsManager(ObsManagerBase):
    def __init__(self, obs_configs):
        self._width = int(obs_configs['width_in_pixels'])
        self._actor_boxes = bool(obs_configs.get('actor_boxes', False))
        self._pixels_ev_to_bottom = obs_configs['pixels_ev_to_bottom']
        self._pixels_per_meter = obs_configs['pixels_per_meter']
        self._history_idx = obs_configs['history_idx']
        self._scale_bbox = obs_configs.get('scale_bbox', True)
        self._scale_mask_col = obs_configs.get('scale_mask_col', 1.1)
        self._semantic_v2 = bool(obs_configs.get('semantic_v2', False))
        self._route_plan_steps = int(
            obs_configs.get('route_plan_steps', 180 if self._pixels_per_meter < 4.0 else 80)
        )

        bev_noise = obs_configs.get('bev_noise', {})
        self._bev_noise_enabled = bool(bev_noise.get('enabled', False))
        self._bev_noise_position_std_px = float(
            bev_noise.get('position_std_px', 1.0)
        )
        self._bev_noise_position_clip_px = float(
            bev_noise.get('position_clip_px', 2.0)
        )
        self._bev_noise_vehicle_dropout_prob = float(
            bev_noise.get('vehicle_dropout_prob', 0.05)
        )
        self._bev_noise_latency_prob = float(
            bev_noise.get('latency_prob', 0.10)
        )
        self._validate_bev_noise_config()
        self._bev_noise_rng = np.random.default_rng(
            int(bev_noise.get('seed', 0))
        )
        self._previous_clean_dynamic = None

        self._history_queue = deque(maxlen=20)

        self._image_channels = 3
        self._masks_channels = (
            10 + 2 * len(self._history_idx)
            if self._semantic_v2
            else 3 + 3 * len(self._history_idx)
        )
        self._map_ppm = float(self._pixels_per_meter)
        self._dilate_kernel = np.ones((3, 3), dtype=np.uint8)
        self._parent_actor = None
        self._world = None

        self._map_dir = Path(__file__).resolve().parent / 'maps'
        
        # 地图数据缓存
        self._map_data = None
        self._road = None
        self._lane_marking_all = None
        self._lane_marking_white_broken = None
        self._world_offset = None
        self._distance_threshold = None
        self._current_map_name = None

        super(ObsManager, self).__init__()

    def _validate_bev_noise_config(self):
        if self._bev_noise_position_std_px < 0.0:
            raise ValueError('BEV position noise standard deviation must be >= 0.')
        if self._bev_noise_position_clip_px < 0.0:
            raise ValueError('BEV position noise clip must be >= 0.')
        for name, value in (
            ('vehicle_dropout_prob', self._bev_noise_vehicle_dropout_prob),
            ('latency_prob', self._bev_noise_latency_prob),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f'BEV noise {name} must be in [0, 1].')

    def _perturb_vehicle_instances(self, vehicles, ev_rot):
        """Apply independent dropout and ego-frame position noise per vehicle."""
        noisy_vehicles = []
        yaw = np.deg2rad(ev_rot.yaw)
        forward = np.array([np.cos(yaw), np.sin(yaw)], dtype=np.float32)
        right = np.array([-np.sin(yaw), np.cos(yaw)], dtype=np.float32)

        for transform, bb_loc, bb_ext in vehicles:
            if self._bev_noise_rng.random() < self._bev_noise_vehicle_dropout_prob:
                continue

            longitudinal_px, lateral_px = self._bev_noise_rng.normal(
                loc=0.0, scale=self._bev_noise_position_std_px, size=2
            )
            clip = self._bev_noise_position_clip_px
            longitudinal_px = np.clip(longitudinal_px, -clip, clip)
            lateral_px = np.clip(lateral_px, -clip, clip)
            offset_m = (
                longitudinal_px * forward + lateral_px * right
            ) / self._pixels_per_meter

            location = transform.location
            noisy_location = carla.Location(
                x=location.x + float(offset_m[0]),
                y=location.y + float(offset_m[1]),
                z=location.z,
            )
            noisy_transform = carla.Transform(noisy_location, transform.rotation)
            noisy_vehicles.append((noisy_transform, bb_loc, bb_ext))

        return noisy_vehicles

    def _apply_structured_bev_noise(
            self, vehicles, tl_green, tl_yellow, tl_red, ev_rot):
        """Perturb oracle dynamics before they are rasterized into BEV masks."""
        current_clean_dynamic = (
            list(vehicles), list(tl_green), list(tl_yellow), list(tl_red)
        )
        delayed = (
            self._previous_clean_dynamic is not None
            and self._bev_noise_rng.random() < self._bev_noise_latency_prob
        )
        if delayed:
            vehicles, tl_green, tl_yellow, tl_red = self._previous_clean_dynamic

        self._previous_clean_dynamic = current_clean_dynamic
        vehicles = self._perturb_vehicle_instances(vehicles, ev_rot)
        return vehicles, tl_green, tl_yellow, tl_red

    def _define_obs_space(self):
        self.obs_space = spaces.Dict(
            {'rendered': spaces.Box(
                low=0, high=255, shape=(self._width, self._width, self._image_channels),
                dtype=np.uint8),
             'masks': spaces.Box(
                low=0, high=255, shape=(self._masks_channels, self._width, self._width),
                dtype=np.uint8)})

    def attach_ego_vehicle(self, parent_actor):
        # 绑定自车actor
        self._parent_actor = parent_actor
        # 获取CARLA世界对象
        self._world = self._parent_actor.vehicle.get_world()
        self._previous_clean_dynamic = None
        # Recheck the actor's actual town even when another map was preloaded.
        self.preload_map(self._world.get_map().name)

    def preload_map(self, map_name):
        """Load static BEV data without an ego actor; reuse the process cache."""
        # 从完整路径中提取地图名称，例如从 "Carla/Maps/Town03" 提取 "Town03"
        map_name = map_name.split('/')[-1]
        
        # 检查是否需要加载新的地图数据
        if self._current_map_name != map_name:
            self._load_map_data(map_name)
            self._current_map_name = map_name

    def _load_map_data(self, map_name):
        data = load_map_data(self._map_dir / (map_name + '.h5'), self._pixels_per_meter)
        self._map_data = data
        self._road = data['road']
        self._lane_marking_all = data['lane_marking_all']
        self._lane_marking_white_broken = data['lane_marking_white_broken']
        self._world_offset = data['world_offset']
        self._map_ppm = float(data['pixels_per_meter'])
        base_thresh = float(np.ceil(self._width / self._pixels_per_meter))
        self._distance_threshold = max(base_thresh, 56.0) if self._pixels_per_meter < 4.0 else base_thresh

    @staticmethod
    def _get_stops(criteria_stop):
        stop_sign = criteria_stop._target_stop_sign
        stops = []
        if (stop_sign is not None) and (not criteria_stop._stop_completed):
            bb_loc = carla.Location(stop_sign.trigger_volume.location)
            bb_ext = carla.Vector3D(stop_sign.trigger_volume.extent)
            bb_ext.x = max(bb_ext.x, bb_ext.y)
            bb_ext.y = max(bb_ext.x, bb_ext.y)
            trans = stop_sign.get_transform()
            stops = [(carla.Transform(trans.location, trans.rotation), bb_loc, bb_ext)]
        return stops

    def get_observation(self):
        ev_transform = self._parent_actor.vehicle.get_transform()
        ev_loc = ev_transform.location
        ev_rot = ev_transform.rotation
        ev_bbox = self._parent_actor.vehicle.bounding_box
        obstacles = obstacle_boxes(self._parent_actor)

        def is_within_distance(w):
            c_distance = abs(ev_loc.x - w.location.x) < self._distance_threshold \
                and abs(ev_loc.y - w.location.y) < self._distance_threshold \
                and abs(ev_loc.z - w.location.z) < 8.0
            c_ev = abs(ev_loc.x - w.location.x) < 1.0 and abs(ev_loc.y - w.location.y) < 1.0
            return c_distance and (not c_ev)
        def ego_is_within_distance(w):
            c_ev = abs(ev_loc.x - w.location.x) < 1.0 and abs(ev_loc.y - w.location.y) < 1.0
            return c_ev
        if self._actor_boxes:
            vehicle_bbox_list = [b for k, b, _ in obstacles if k in ('vehicle', 'ego')]
            walker_bbox_list = [b for k, b, _ in obstacles if k == 'walker']
        else:
            vehicle_bbox_list = []
            for label in (carla.CityObjectLabel.Car, carla.CityObjectLabel.Bus, carla.CityObjectLabel.Truck,
                          carla.CityObjectLabel.Motorcycle, carla.CityObjectLabel.Bicycle):
                vehicle_bbox_list += self._world.get_level_bbs(label)
            walker_bbox_list = self._world.get_level_bbs(carla.CityObjectLabel.Pedestrians)
        if self._scale_bbox:
            vehicles = self._get_surrounding_actors(vehicle_bbox_list, is_within_distance, 1.0)
            egos = self._get_surrounding_actors(vehicle_bbox_list, ego_is_within_distance, 1.0)
            walkers = self._get_surrounding_actors(
                walker_bbox_list, is_within_distance, 2.0,
                min_extent=0.55 if self._semantic_v2 else 0.8,
            )
        else:
            vehicles = self._get_surrounding_actors(
                vehicle_bbox_list, is_within_distance,
                min_extent=0.55 if self._semantic_v2 else None,
            )
            egos = self._get_surrounding_actors(vehicle_bbox_list, ego_is_within_distance)
            walkers = self._get_surrounding_actors(
                walker_bbox_list, is_within_distance,
                min_extent=0.55 if self._semantic_v2 else None,
            )

        tl_dist = max(50.0, float(self._distance_threshold))
        tl_green = TrafficLightHandler.get_stopline_vtx(ev_loc, 0, dist_threshold=tl_dist)
        tl_yellow = TrafficLightHandler.get_stopline_vtx(ev_loc, 1, dist_threshold=tl_dist)
        tl_red = TrafficLightHandler.get_stopline_vtx(ev_loc, 2, dist_threshold=tl_dist)
        stops = self._get_stops(self._parent_actor.criteria_stop)

        if self._bev_noise_enabled:
            vehicles, tl_green, tl_yellow, tl_red = \
                self._apply_structured_bev_noise(
                    vehicles, tl_green, tl_yellow, tl_red, ev_rot
                )

        static_actors = self._get_surrounding_actors(
            (b for k, b, _ in obstacles if k == 'static'),
            is_within_distance,
            min_extent=0.45 if self._semantic_v2 else None,
        )
        if not self._semantic_v2:
            # Keep the original RGB / mask layout. Fixed obstacles use the vehicle
            # occupancy colour, with the true footprint rather than vehicle padding.
            vehicles.extend(static_actors)
        self._history_queue.append((egos, vehicles, walkers, tl_green, tl_yellow, tl_red, stops))

        M_warp = self._get_warp_transform(ev_loc, ev_rot)
        map_scale = self._map_ppm / float(self._pixels_per_meter)
        if np.isclose(map_scale, 1.0):
            M_map_warp = M_warp
        else:
            M_map_warp = M_warp.copy()
            M_map_warp[:, :2] /= map_scale

        # objects with history
        ego_masks, vehicle_masks, walker_masks, tl_green_masks, tl_yellow_masks, tl_red_masks, stop_masks \
            = self._get_history_masks(M_warp)

        static_mask = None
        if self._semantic_v2:
            static_mask = self._get_mask_from_actor_list(static_actors, M_warp)
            if np.any(static_mask):
                static_mask = cv.dilate(static_mask.astype(np.uint8), self._dilate_kernel, iterations=1).astype(bool)
            walker_masks = [
                cv.dilate(m.astype(np.uint8), self._dilate_kernel, iterations=1).astype(bool)
                if np.any(m) else m
                for m in walker_masks
            ]

        # road_mask, lane_mask
        road_mask = warp_map_mask(self._road, M_map_warp, self._width)
        lane_mask_all = warp_map_mask(self._lane_marking_all, M_map_warp, self._width)
        lane_mask_broken = warp_map_mask(self._lane_marking_white_broken, M_map_warp, self._width)

        # route_mask
        route_mask = np.zeros([self._width, self._width], dtype=np.uint8)
        route_in_pixel = np.array([[self._world_to_pixel(wp.transform.location)]
                                   for wp, _ in self._parent_actor.route_plan[0:self._route_plan_steps]])
        if len(route_in_pixel) > 0:
            route_warped = cv.transform(route_in_pixel, M_warp)
            if self._pixels_per_meter == 8.0:
                route_thick = 20
            elif np.isclose(self._pixels_per_meter, 5.0):
                route_thick = 16
            else:
                route_thick = max(4, int(round(16 * self._pixels_per_meter / 5.0)))
            cv.polylines(route_mask, [np.round(route_warped).astype(np.int32)], False, 1, thickness=route_thick)
        route_mask = route_mask.astype(bool)

        # ev_mask
        ev_mask = self._get_mask_from_actor_list([(ev_transform, ev_bbox.location, ev_bbox.extent)], M_warp)
        ev_mask_col = self._get_mask_from_actor_list([(ev_transform, ev_bbox.location,
                                                       ev_bbox.extent*self._scale_mask_col)], M_warp)

        # render
        image = np.zeros([self._width, self._width, 3], dtype=np.uint8)
        image[road_mask] = COLOR_ALUMINIUM_5
        image[route_mask] = COLOR_ALUMINIUM_3
        image[lane_mask_all] = COLOR_MAGENTA
        image[lane_mask_broken] = COLOR_MAGENTA_2

        h_len = len(self._history_idx)-1
        for i, mask in enumerate(stop_masks):
            image[mask] = tint(COLOR_YELLOW_2, (h_len-i)*0.2)
        for i, mask in enumerate(tl_green_masks):
            image[mask] = tint(COLOR_GREEN, (h_len-i)*0.2)
        for i, mask in enumerate(tl_yellow_masks):
            image[mask] = tint(COLOR_YELLOW, (h_len-i)*0.2)
        for i, mask in enumerate(tl_red_masks):
            image[mask] = tint(COLOR_RED, (h_len-i)*0.2)

        for i, mask in enumerate(vehicle_masks):
            image[mask] = tint(COLOR_BLUE, (h_len-i)*0.2)
        for i, mask in enumerate(walker_masks):
            image[mask] = tint(COLOR_CYAN, (h_len-i)*0.2)
        
        for i, mask in enumerate(ego_masks):
            image[mask] = tint(COLOR_ALUMINIUM_2, (i)*0.2)

        if static_mask is not None:
            image[static_mask] = COLOR_YELLOW_2
        image[ev_mask] = COLOR_WHITE
        # image[obstacle_mask] = COLOR_BLUE

        # masks
        c_road = road_mask.astype(np.uint8) * 255
        c_route = route_mask.astype(np.uint8) * 255
        c_vehicle_history = [m.astype(np.uint8) * 255 for m in vehicle_masks]
        c_walker_history = [m.astype(np.uint8) * 255 for m in walker_masks]

        if self._semantic_v2:
            c_lane_solid = (lane_mask_all & (~lane_mask_broken)).astype(np.uint8) * 255
            c_lane_broken = lane_mask_broken.astype(np.uint8) * 255
            c_static = static_mask.astype(np.uint8) * 255
            c_tl_red = tl_red_masks[-1].astype(np.uint8) * 255
            c_tl_yellow = tl_yellow_masks[-1].astype(np.uint8) * 255
            c_tl_green = tl_green_masks[-1].astype(np.uint8) * 255
            c_stop = stop_masks[-1].astype(np.uint8) * 255
            c_ego = ev_mask.astype(np.uint8) * 255
            masks = np.stack(
                (
                    c_road, c_route, c_lane_solid, c_lane_broken, c_static,
                    c_tl_red, c_tl_yellow, c_tl_green, c_stop, c_ego,
                    *c_vehicle_history, *c_walker_history,
                ),
                axis=0,
            )
        else:
            c_lane = lane_mask_all.astype(np.uint8) * 255
            c_lane[lane_mask_broken] = 120

            # masks with history
            c_tl_history = []
            for i in range(len(self._history_idx)):
                c_tl = np.zeros([self._width, self._width], dtype=np.uint8)
                c_tl[tl_green_masks[i]] = 80
                c_tl[tl_yellow_masks[i]] = 170
                c_tl[tl_red_masks[i]] = 255
                c_tl[stop_masks[i]] = 255
                c_tl_history.append(c_tl)

            masks = np.stack((c_road, c_route, c_lane, *c_vehicle_history, *c_walker_history, *c_tl_history), axis=2)
            masks = np.transpose(masks, [2, 0, 1])

        obs_dict = {'rendered': image, 'masks': masks}

        self._parent_actor.collision_px = np.any(ev_mask_col & walker_masks[-1])

        return obs_dict

    def _get_history_masks(self, M_warp):
        qsize = len(self._history_queue)
        ego_masks, vehicle_masks, walker_masks, tl_green_masks, tl_yellow_masks, tl_red_masks, stop_masks = [], [], [], [], [], [], []
        for idx in self._history_idx:
            idx = max(idx, -1 * qsize)

            egos, vehicles, walkers, tl_green, tl_yellow, tl_red, stops = self._history_queue[idx]

            vehicle_masks.append(self._get_mask_from_actor_list(vehicles, M_warp))
            ego_masks.append(self._get_mask_from_actor_list(egos, M_warp))
            walker_masks.append(self._get_mask_from_actor_list(walkers, M_warp))
            tl_green_masks.append(self._get_mask_from_stopline_vtx(tl_green, M_warp))
            tl_yellow_masks.append(self._get_mask_from_stopline_vtx(tl_yellow, M_warp))
            tl_red_masks.append(self._get_mask_from_stopline_vtx(tl_red, M_warp))
            stop_masks.append(self._get_mask_from_actor_list(stops, M_warp))

        return ego_masks, vehicle_masks, walker_masks, tl_green_masks, tl_yellow_masks, tl_red_masks, stop_masks

    def _get_mask_from_stopline_vtx(self, stopline_vtx, M_warp):
        mask = np.zeros([self._width, self._width], dtype=np.uint8)
        for sp_locs in stopline_vtx:
            stopline_in_pixel = np.array([[self._world_to_pixel(x)] for x in sp_locs])
            stopline_warped = cv.transform(stopline_in_pixel, M_warp)
            # cv.line(mask, tuple(stopline_warped[0, 0]), tuple(stopline_warped[1, 0]),
            #         color=1, thickness=6)
            pt1 = tuple(map(int, stopline_warped[0, 0]))
            pt2 = tuple(map(int, stopline_warped[1, 0]))
            if self._pixels_per_meter == 8.0:
                tl_thick = 6
            elif np.isclose(self._pixels_per_meter, 5.0):
                tl_thick = 10
            else:
                tl_thick = max(3, int(round(10 * self._pixels_per_meter / 5.0)))
            cv.line(mask, pt1, pt2, color=1, thickness=tl_thick)
        return mask.astype(bool)

    def _get_mask_from_actor_list(self, actor_list, M_warp):
        mask = np.zeros([self._width, self._width], dtype=np.uint8)
        for actor_transform, bb_loc, bb_ext in actor_list:

            corners = [carla.Location(x=-bb_ext.x, y=-bb_ext.y),
                       carla.Location(x=bb_ext.x, y=-bb_ext.y),
                       carla.Location(x=bb_ext.x, y=0),
                       carla.Location(x=bb_ext.x, y=bb_ext.y),
                       carla.Location(x=-bb_ext.x, y=bb_ext.y)]
            corners = [bb_loc + corner for corner in corners]

            corners = [actor_transform.transform(corner) for corner in corners]
            corners_in_pixel = np.array([[self._world_to_pixel(corner)] for corner in corners])
            corners_warped = cv.transform(corners_in_pixel, M_warp)

            cv.fillConvexPoly(mask, np.round(corners_warped).astype(np.int32), 1)
        return mask.astype(bool)

    @staticmethod
    def _get_surrounding_actors(bbox_list, criterium, scale=None, min_extent=None):
        actors = []
        for bbox in bbox_list:
            is_within_distance = criterium(bbox)
            if is_within_distance:
                bb_loc = carla.Location()
                bb_ext = carla.Vector3D(bbox.extent)
                if scale is not None:
                    bb_ext = bb_ext * scale
                    floor = 0.8 if min_extent is None else float(min_extent)
                    bb_ext.x = max(bb_ext.x, floor)
                    bb_ext.y = max(bb_ext.y, floor)
                elif min_extent is not None:
                    floor = float(min_extent)
                    bb_ext.x = max(bb_ext.x, floor)
                    bb_ext.y = max(bb_ext.y, floor)

                actors.append((carla.Transform(bbox.location, bbox.rotation), bb_loc, bb_ext))
        return actors

    def _get_warp_transform(self, ev_loc, ev_rot):
        ev_loc_in_px = self._world_to_pixel(ev_loc)
        yaw = np.deg2rad(ev_rot.yaw)

        forward_vec = np.array([np.cos(yaw), np.sin(yaw)])
        right_vec = np.array([np.cos(yaw + 0.5*np.pi), np.sin(yaw + 0.5*np.pi)])

        bottom_left = ev_loc_in_px - self._pixels_ev_to_bottom * forward_vec - (0.5*self._width) * right_vec
        top_left = ev_loc_in_px + (self._width-self._pixels_ev_to_bottom) * forward_vec - (0.5*self._width) * right_vec
        top_right = ev_loc_in_px + (self._width-self._pixels_ev_to_bottom) * forward_vec + (0.5*self._width) * right_vec

        src_pts = np.stack((bottom_left, top_left, top_right), axis=0).astype(np.float32)
        dst_pts = np.array([[0, self._width-1],
                            [0, 0],
                            [self._width-1, 0]], dtype=np.float32)
        return cv.getAffineTransform(src_pts, dst_pts)

    def _world_to_pixel(self, location, projective=False):
        """Converts the world coordinates to pixel coordinates"""
        x = self._pixels_per_meter * (location.x - self._world_offset[0])
        y = self._pixels_per_meter * (location.y - self._world_offset[1])

        if projective:
            p = np.array([x, y, 1], dtype=np.float32)
        else:
            p = np.array([x, y], dtype=np.float32)
        return p

    def _world_to_pixel_width(self, width):
        """Converts the world units to pixel units"""
        return self._pixels_per_meter * width

    def clean(self):
        self._parent_actor = None
        self._previous_clean_dynamic = None
        self._world = None
        self._history_queue.clear()
