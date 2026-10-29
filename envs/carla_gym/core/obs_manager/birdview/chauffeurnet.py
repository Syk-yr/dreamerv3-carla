"""Adapted from https://github.com/zhejz/carla-roach/ CC-BY-NC 4.0 license."""

import numpy as np

import carla
from gym import spaces
import cv2 as cv
from collections import deque
from pathlib import Path
import h5py

from envs.carla_gym.core.obs_manager.obs_manager import ObsManagerBase
from envs.carla_gym.utils.traffic_light import TrafficLightHandler
from envs.carla_gym.core.obs_manager.birdview.warp_utils import warp_map_mask

# 全局地图缓存，避免重复加载
_map_cache = {}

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
        self._pixels_ev_to_bottom = obs_configs['pixels_ev_to_bottom']
        self._pixels_per_meter = obs_configs['pixels_per_meter']
        self._history_idx = obs_configs['history_idx']
        self._scale_bbox = obs_configs.get('scale_bbox', True)
        self._scale_mask_col = obs_configs.get('scale_mask_col', 1.1)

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
        self._masks_channels = 3 + 3*len(self._history_idx)
        self._parent_actor = None
        self._world = None

        self._map_dir = Path(__file__).resolve().parent / 'maps'
        
        # 地图数据缓存
        self._road = None
        self._lane_marking_all = None
        self._lane_marking_white_broken = None
        self._world_offset = None
        self._distance_threshold = None
        self._current_map_name = None
        self._small_map = False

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
        """加载地图数据，使用缓存避免重复加载"""
        global _map_cache
        if "03" in map_name:
            self._small_map = False
        elif "15" in map_name:
            self._small_map = True
        
        if map_name in _map_cache:
            # 从缓存中获取地图数据
            cached_data = _map_cache[map_name]
            self._road = cached_data['road']
            self._lane_marking_all = cached_data['lane_marking_all']
            self._lane_marking_white_broken = cached_data['lane_marking_white_broken']
            self._world_offset = cached_data['world_offset']
            # print(f"Map data loaded from cache for: {map_name}")
        else:
            # 从文件加载地图数据并缓存
            print(f"Loading map data from file for: {map_name}")
            maps_h5_path = self._map_dir / (map_name + '.h5')
            
            with h5py.File(maps_h5_path, 'r', libver='latest', swmr=True) as hf:
                # 读取道路mask
                self._road = np.array(hf['road'], dtype=np.uint8)
                # 读取所有车道线mask
                self._lane_marking_all = np.array(hf['lane_marking_all'], dtype=np.uint8)
                # 读取白色虚线mask
                self._lane_marking_white_broken = np.array(hf['lane_marking_white_broken'], dtype=np.uint8)
                # 以下注释掉的内容可根据需要打开，分别为路肩、停车区、人行道、黄色虚线、黄色实线、白色实线等mask
                # self._shoulder = np.array(hf['shoulder'], dtype=np.uint8)
                # self._parking = np.array(hf['parking'], dtype=np.uint8)
                # self._sidewalk = np.array(hf['sidewalk'], dtype=np.uint8)
                # self._lane_marking_yellow_broken = np.array(hf['lane_marking_yellow_broken'], dtype=np.uint8)
                # self._lane_marking_yellow_solid = np.array(hf['lane_marking_yellow_solid'], dtype=np.uint8)
                # self._lane_marking_white_solid = np.array(hf['lane_marking_white_solid'], dtype=np.uint8)

                # 读取世界坐标系偏移量
                self._world_offset = np.array(hf.attrs['world_offset_in_meters'], dtype=np.float32)
                # 检查像素与米的比例是否一致
                assert np.isclose(self._pixels_per_meter, float(hf.attrs['pixels_per_meter']))

            # 缓存地图数据
            _map_cache[map_name] = {
                'road': self._road,
                'lane_marking_all': self._lane_marking_all,
                'lane_marking_white_broken': self._lane_marking_white_broken,
                'world_offset': self._world_offset
            }
            print(f"Map data cached for: {map_name}")

        # 计算感兴趣区域的距离阈值（单位：米），用于筛选周围物体
        self._distance_threshold = np.ceil(self._width / self._pixels_per_meter)
        # 可选：对道路mask进行膨胀操作，lbc绘制道路多边形时有10px边界
        # kernel = np.ones((11, 11), np.uint8)
        # self._road = cv.dilate(self._road, kernel, iterations=1)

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

    
    def warp_affine_large_blocks(self, data_source, M, target_size, block_size=None):
        """
        优化后的处理函数：
        使用逆变换计算感兴趣区域(ROI)，只裁剪和处理必要的部分，
        避免了对超大图像或大量分块的无效计算。
        """
        # 1. 如果传入的是之前缓存的列表（旧逻辑遗留），这在当前方案不需要，
        #    但为了兼容接口，如果是列表我们假设它是错误的，直接返回全黑，
        #    实际上你应该保证传入的是原始 numpy 数组。
        if isinstance(data_source, list):
            # 如果进入这里，说明 self._road 已经被之前的代码污染成了 list
            # 建议在外部重置 self._road 或者确保不要传入 list
            print("Error: data_source is a list, expected numpy array.")
            return np.zeros((target_size, target_size), dtype=bool), data_source

        height, width = data_source.shape[:2]

        # 2. 计算逆变换矩阵，将目标视图坐标映射回大地图坐标
        # M 是 2x3 矩阵，扩充为 3x3 进行求逆
        try:
            M_inv = np.linalg.inv(np.vstack([M, [0, 0, 1]]))[:2]
        except np.linalg.LinAlgError:
            return np.zeros((target_size, target_size), dtype=bool), data_source

        # 3. 定义目标视图的四个角点 (0,0), (w,0), (w,h), (0,h)
        corners_dst = np.array([
            [0, 0],
            [target_size, 0],
            [target_size, target_size],
            [0, target_size]
        ], dtype=np.float32)

        # 4. 将角点变换回大地图坐标
        # cv.transform 需要输入维度为 (N, 1, 2)
        corners_src = cv.transform(corners_dst.reshape(-1, 1, 2), M_inv).squeeze()

        # 5. 计算大地图上的包围盒 (Bounding Box)
        min_x = int(np.floor(corners_src[:, 0].min()))
        max_x = int(np.ceil(corners_src[:, 0].max()))
        min_y = int(np.floor(corners_src[:, 1].min()))
        max_y = int(np.ceil(corners_src[:, 1].max()))

        # 6. 增加一点 padding 防止边缘插值黑边
        pad = 5
        min_x -= pad
        min_y -= pad
        max_x += pad
        max_y += pad

        # 7. 边界截断，防止越界
        min_x = max(0, min_x)
        min_y = max(0, min_y)
        max_x = min(width, max_x)
        max_y = min(height, max_y)

        # 如果视野完全在地图外
        if max_x <= min_x or max_y <= min_y:
            return np.zeros((target_size, target_size), dtype=bool), data_source

        # 8. 裁剪 ROI (Numpy 切片操作非常快，内存开销小)
        roi = data_source[min_y:max_y, min_x:max_x]

        # 9. 修正变换矩阵
        # 原理：Dst = M * Global
        #      Dst = M * (ROI_Local + Offset)
        #      Dst = M * ROI_Local + (M * Offset)
        #      New_Trans = Old_Trans + M_rot * [min_x, min_y]
        M_roi = M.copy()
        offset_x, offset_y = min_x, min_y
        
        # 更新平移分量 (tx, ty)
        M_roi[0, 2] += (M[0, 0] * offset_x + M[0, 1] * offset_y)
        M_roi[1, 2] += (M[1, 0] * offset_x + M[1, 1] * offset_y)

        # 10. 执行仿射变换
        # 使用 INTER_NEAREST 保证 mask 依然是 0 或 1 (二值化)
        warped_roi = cv.warpAffine(
            roi, M_roi, (target_size, target_size),
            flags=cv.INTER_NEAREST,
            borderMode=cv.BORDER_CONSTANT,
            borderValue=0
        )

        # 返回结果 (转为 bool) 和 原始数据源 (保持不变，传回去方便下次调用)
        return warped_roi.astype(bool), data_source


    def get_observation(self):
        ev_transform = self._parent_actor.vehicle.get_transform()
        ev_loc = ev_transform.location
        ev_rot = ev_transform.rotation
        ev_bbox = self._parent_actor.vehicle.bounding_box
        snap_shot = self._world.get_snapshot()

        def is_within_distance(w):
            c_distance = abs(ev_loc.x - w.location.x) < self._distance_threshold \
                and abs(ev_loc.y - w.location.y) < self._distance_threshold \
                and abs(ev_loc.z - w.location.z) < 8.0
            c_ev = abs(ev_loc.x - w.location.x) < 1.0 and abs(ev_loc.y - w.location.y) < 1.0
            return c_distance and (not c_ev)
        def ego_is_within_distance(w):
            c_ev = abs(ev_loc.x - w.location.x) < 1.0 and abs(ev_loc.y - w.location.y) < 1.0
            return c_ev
        vehicle_bbox_list = []
        for label in [carla.CityObjectLabel.Car,carla.CityObjectLabel.Bus,carla.CityObjectLabel.Truck,\
                      carla.CityObjectLabel.Motorcycle,carla.CityObjectLabel.Bicycle]:
            vehicle_bbox_list += self._world.get_level_bbs(label)
        # vehicle_bbox_list = self._world.get_level_bbs(carla.CityObjectLabel.Vehicles)
        walker_bbox_list = self._world.get_level_bbs(carla.CityObjectLabel.Pedestrians)
        if self._scale_bbox:
            vehicles = self._get_surrounding_actors(vehicle_bbox_list, is_within_distance, 1.0)
            egos = self._get_surrounding_actors(vehicle_bbox_list, ego_is_within_distance, 1.0)
            walkers = self._get_surrounding_actors(walker_bbox_list, is_within_distance, 2.0)
        else:
            vehicles = self._get_surrounding_actors(vehicle_bbox_list, is_within_distance)
            walkers = self._get_surrounding_actors(walker_bbox_list, is_within_distance)

        tl_green = TrafficLightHandler.get_stopline_vtx(ev_loc, 0)
        tl_yellow = TrafficLightHandler.get_stopline_vtx(ev_loc, 1)
        tl_red = TrafficLightHandler.get_stopline_vtx(ev_loc, 2)
        stops = self._get_stops(self._parent_actor.criteria_stop)

        if self._bev_noise_enabled:
            vehicles, tl_green, tl_yellow, tl_red = \
                self._apply_structured_bev_noise(
                    vehicles, tl_green, tl_yellow, tl_red, ev_rot
                )

        self._history_queue.append((egos, vehicles, walkers, tl_green, tl_yellow, tl_red, stops))

        M_warp = self._get_warp_transform(ev_loc, ev_rot)

        # objects with history
        ego_masks, vehicle_masks, walker_masks, tl_green_masks, tl_yellow_masks, tl_red_masks, stop_masks \
            = self._get_history_masks(M_warp)
        if not self._small_map:
            # road_mask, lane_mask
            road_mask = warp_map_mask(self._road, M_warp, self._width)
            lane_mask_all = warp_map_mask(self._lane_marking_all, M_warp, self._width)
            lane_mask_broken = warp_map_mask(self._lane_marking_white_broken, M_warp, self._width)
        else:
            road_mask, self._road = self.warp_affine_large_blocks(self._road, M_warp, self._width)
            lane_mask_all, self._lane_marking_all = self.warp_affine_large_blocks(
                self._lane_marking_all, M_warp, self._width)
            lane_mask_broken, self._lane_marking_white_broken = self.warp_affine_large_blocks(
                self._lane_marking_white_broken, M_warp, self._width)

        # route_mask
        route_mask = np.zeros([self._width, self._width], dtype=np.uint8)
        route_in_pixel = np.array([[self._world_to_pixel(wp.transform.location)]
                                   for wp, _ in self._parent_actor.route_plan[0:80]])
        route_warped = cv.transform(route_in_pixel, M_warp)
        if self._pixels_per_meter == 8.0:
            cv.polylines(route_mask, [np.round(route_warped).astype(np.int32)], False, 1, thickness=20)
        else:
            cv.polylines(route_mask, [np.round(route_warped).astype(np.int32)], False, 1, thickness=16)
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

        image[ev_mask] = COLOR_WHITE
        # image[obstacle_mask] = COLOR_BLUE

        # masks
        c_road = road_mask * 255
        c_route = route_mask * 255
        c_lane = lane_mask_all * 255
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

        c_vehicle_history = [m*255 for m in vehicle_masks]
        c_walker_history = [m*255 for m in walker_masks]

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
                cv.line(mask, pt1, pt2, color=1, thickness=6)
            else:
                cv.line(mask, pt1, pt2, color=1, thickness=10)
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
    def _get_surrounding_actors(bbox_list, criterium, scale=None):
        actors = []
        for bbox in bbox_list:
            is_within_distance = criterium(bbox)
            if is_within_distance:
                bb_loc = carla.Location()
                bb_ext = carla.Vector3D(bbox.extent)
                if scale is not None:
                    bb_ext = bb_ext * scale
                    bb_ext.x = max(bb_ext.x, 0.8)
                    bb_ext.y = max(bb_ext.y, 0.8)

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
