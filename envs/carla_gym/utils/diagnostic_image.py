"""Low-frequency training snapshots, using the existing birdview and route."""
import logging
import math
import os
from pathlib import Path
import re
import uuid

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class DiagnosticImage:
    def __init__(self, interval, output_dir, port, birdview_config):
        self.interval = int(interval)
        self.output_dir = Path(output_dir) / ('{}-pid{}-{}'.format(port, os.getpid(), uuid.uuid4().hex[:8]))
        self.birdview_config = birdview_config
        self._warned = False

    def maybe_save(self, base_env, ego_id, obs_ma, action, reward, done, info, episode_id, step):
        """Save on every interval-th policy step; never affect training on failure."""
        if self.interval <= 0 or step <= 0 or step % self.interval:
            return None
        try:
            return self._save(base_env, ego_id, obs_ma, action, reward, done, info, episode_id, step)
        except Exception:
            if not self._warned:
                logger.warning('Could not save CARLA diagnostic image', exc_info=True)
                self._warned = True
            return None

    def _save(self, env, ego_id, obs_ma, action, reward, done, info, episode_id, step):
        obs = obs_ma[ego_id]
        bev = np.asarray(obs['birdview']['rendered'], dtype=np.uint8)
        if bev.ndim != 3 or bev.shape[2] != 3 or bev.shape[0] != bev.shape[1]:
            raise ValueError('expected square RGB birdview image')
        width = bev.shape[0]
        scale = 4
        # The birdview renderer stores RGB; OpenCV writes BGR.
        image = cv2.resize(cv2.cvtColor(bev, cv2.COLOR_RGB2BGR), (width * scale, width * scale),
                           interpolation=cv2.INTER_NEAREST)
        ppm = float(self.birdview_config['pixels_per_meter'])
        bottom = float(self.birdview_config['pixels_ev_to_bottom'])
        px_scale = (width - 1.0) / width

        def pixel(forward, right):
            x = (width / 2.0 + right * ppm) * px_scale
            y = (width - bottom - forward * ppm) * px_scale
            return int(round(x * scale)), int(round(y * scale))

        vehicle = env.ev_handler.ego_vehicles[ego_id]
        actor = vehicle.vehicle
        transform = actor.get_transform()
        velocity = actor.get_velocity()
        yaw = math.radians(transform.rotation.yaw)
        cosine, sine = math.cos(yaw), math.sin(yaw)
        route_points = []
        for waypoint, _ in vehicle.route_plan[:80]:
            loc = waypoint.transform.location
            dx, dy = loc.x - transform.location.x, loc.y - transform.location.y
            route_points.append(pixel(dx * cosine + dy * sine, -dx * sine + dy * cosine))
        if len(route_points) >= 2:
            cv2.polylines(image, [np.asarray(route_points, dtype=np.int32)], False, (0, 255, 255), 2)
        cv2.circle(image, pixel(0, 0), 5, (0, 0, 255), -1)

        detection_text = 'Detection: n/a'
        positions, velocities = [], []
        try:
            finder = env.ev_handler.reward_handlers[ego_id].om_vehicle
            detected = finder.get_observation()
            valid = np.asarray(detected['binary_mask']).astype(bool)
            positions = np.asarray(detected['location'])[valid]
            velocities = np.asarray(detected['absolute_velocity'])[valid]
            detection_text = 'Detection: {} / {} within {}m'.format(
                len(positions), finder._max_detection_number, finder._distance_threshold)
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
            pass
        vehicles = []
        for i, (pos, vel) in enumerate(zip(positions, velocities), 1):
            dist = float(np.linalg.norm(pos[:2]))
            speed = float(np.linalg.norm(vel[:2]))
            vehicles.append('V{} d={:.1f}m v={:.1f}m/s'.format(i, dist, speed))
            point = pixel(float(pos[0]), float(pos[1]))
            if 0 <= point[0] < image.shape[1] and 0 <= point[1] < image.shape[0]:
                cv2.circle(image, point, 6, (255, 255, 0), 2)
                cv2.putText(image, str(i), (point[0] + 5, point[1] - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 0), 1, cv2.LINE_AA)

        task = env.task
        speed = math.sqrt(velocity.x ** 2 + velocity.y ** 2 + velocity.z ** 2)
        pos = transform.location
        route_total = float(vehicle.route_length)
        route_done = float(vehicle.route_completed)
        lane = float(np.asarray(obs.get('route', {}).get('lateral_dist', [0])).flat[0])
        scenario = task.get('scenario_type', 'roundabout/route')
        command = vehicle.route_plan[0][1] if vehicle.route_plan else None
        command = getattr(command, 'name', command)
        debug = info.get('reward_debug') or {}
        cfg = getattr(env, 'bench2drive_config', None)
        weather_text = 'Weather: n/a'
        try:
            weather = env.world.get_weather()
            weather_text = 'Weather: cloud {:.0f} rain {:.0f} sun {:.0f}deg'.format(
                weather.cloudiness, weather.precipitation, weather.sun_altitude_angle)
        except (AttributeError, RuntimeError):
            pass
        lines = [
            'Town: {}  env: {}'.format(env.carla_map, env.name),
            'Route: {}  scenario: {}'.format(task.get('route_id', '-'), scenario),
            'Scenario name: {}'.format(task.get('scenario_name', '-')),
            'Route file: {}'.format(task.get('route_file', '-')),
            'Background vehicles config: {}'.format(task.get('num_zombie_vehicles', '-')),
            weather_text,
            'Scene actors: mode {} spawned {}'.format(
                getattr(cfg, 'scenario_actors', 'n/a'), getattr(env, '_spawned_scene_actors', 'n/a')),
            'Spawn mode: {} approach: {}m'.format(
                getattr(cfg, 'spawn_mode', 'n/a'), getattr(cfg, 'approach_distance', 'n/a')),
            'Policy step: {}  episode step: {}'.format(step, env.timestamp.get('step', '-')),
            'Position: ({:.1f}, {:.1f}, {:.1f})'.format(pos.x, pos.y, pos.z),
            'Yaw: {:.1f} deg  speed: {:.2f} m/s'.format(transform.rotation.yaw, speed),
            'Throttle {:.2f}  steer {:.2f}  brake {:.2f}'.format(action.throttle, action.steer, action.brake),
            'Reward: {:.2f}  done: {}'.format(float(reward), bool(done)),
            'Collision: {}  timeout: {}'.format(bool(info.get('collision')), bool(info.get('timeout'))),
            'Route: {:.1f}/{:.1f} m  lateral: {:.2f} m'.format(route_done, route_total, lane),
            'Navigation command: {}'.format(command if command is not None else 'n/a'),
            'Desired speed: {} m/s  TTC: {} s'.format(debug.get('v_des', 'n/a'), debug.get('ttc', 'n/a')),
            'Yellow: HR route; red: ego; cyan: detected vehicles',
            detection_text,
        ]
        if vehicles:
            lines.extend(vehicles[:10])
        elif detection_text != 'Detection: n/a':
            lines.append('No vehicles detected in range')
        panel_width = 500
        height = max(image.shape[0], 25 * (len(lines) + 1))
        canvas = np.zeros((height, image.shape[1] + panel_width, 3), dtype=np.uint8)
        canvas[:image.shape[0], :image.shape[1]] = image
        for i, line in enumerate(lines):
            cv2.putText(canvas, str(line)[:72], (image.shape[1] + 12, 23 * (i + 1)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 235, 235), 1, cv2.LINE_AA)
        episode = re.sub(r'[^A-Za-z0-9_.-]', '_', str(episode_id))
        directory = self.output_dir / episode
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / ('step_{:09d}.png'.format(int(step)))
        if not cv2.imwrite(str(path), canvas):
            raise OSError('cv2.imwrite failed for {}'.format(path))
        return path
