"""Adapted from https://github.com/zhejz/carla-roach/ CC-BY-NC 4.0 license."""

from envs.carla_gym.core.task_actor.common.task_vehicle import TaskVehicle
import carla
import numpy as np

from importlib import import_module

PENALTY_COLLISION_PEDESTRIAN = 0.50
PENALTY_COLLISION_VEHICLE = 1.0
PENALTY_COLLISION_STATIC = 0.65
PENALTY_TRAFFIC_LIGHT = 0.70
PENALTY_STOP = 0.80
PENALTY_OUTSIDE_LANE = 0.60
PENALTY_WRONG_LANE = 0.65


class EgoVehicleSpawnError(RuntimeError):
    """CARLA rejected an ego spawn at an otherwise valid route position."""


class EgoVehicleHandler(object):
    def __init__(self, client, reward_configs, terminal_configs):
        self.ego_vehicles = {}
        self.info_buffers = {}
        self.reward_buffers = {}
        self.reward_handlers = {}
        self.terminal_handlers = {}

        self._reward_configs = reward_configs
        self._terminal_configs = terminal_configs

        self._world = client.get_world()
        self._map = self._world.get_map()
        self._spawn_transforms = self._get_spawn_points(self._map)

    def reset(self, task_config, route_plans=None, spawn_index=None, align_spawn_to_road=False):
        actor_config = task_config['actors']
        route_config = task_config['routes']
        endless_config = task_config.get('endless')

        ev_spawn_locations = []
        for ev_id in actor_config:
            route_plan = None if route_plans is None else route_plans.get(ev_id)
            if route_plan is not None and len(route_plan) < 2:
                raise ValueError('Route plan for {} must contain at least two waypoints'.format(ev_id))
            bp_filter = actor_config[ev_id]['model']
            blueprint = np.random.choice(self._world.get_blueprint_library().filter(bp_filter))
            blueprint.set_attribute('role_name', ev_id)

            idx = 0
            if spawn_index is not None:
                idx = int(spawn_index)
                if idx < 0 or idx >= len(route_config[ev_id]) - 1:
                    raise ValueError('Invalid spawn index {} for {}'.format(idx, ev_id))
                if route_plan is not None and idx >= len(route_plan) - 1:
                    raise ValueError('Spawn index exceeds route plan for {}'.format(ev_id))
                spawn_transform = route_config[ev_id][idx]
            elif len(route_config[ev_id]) == 0:
                spawn_transform = np.random.choice([x[1] for x in self._spawn_transforms])
            elif len(route_config[ev_id]) < 10:
                idx = 0
                spawn_transform = route_config[ev_id][0]
            else:
                nums = max(len(route_config[ev_id])-50,1)
                idx = np.random.choice(nums)
                spawn_transform = route_config[ev_id][idx]
                # spawn_transform = route_config[ev_id][0]

            if align_spawn_to_road:
                # Do not mutate cached route transforms when adjusting spawn height.
                loc, rot = spawn_transform.location, spawn_transform.rotation
                spawn_transform = carla.Transform(carla.Location(x=loc.x, y=loc.y, z=loc.z),
                                                  carla.Rotation(pitch=rot.pitch, yaw=rot.yaw, roll=rot.roll))
            wp = self._map.get_waypoint(spawn_transform.location)
            if wp is None:
                raise RuntimeError('Cannot find a road waypoint for ego {}'.format(ev_id))
            offset = float(np.hypot(wp.transform.location.x - spawn_transform.location.x,
                                    wp.transform.location.y - spawn_transform.location.y))
            if offset > 5.0:
                raise RuntimeError(
                    'Ego {} spawn point (x={:.2f}, y={:.2f}, z={:.2f}) is {:.1f} m '
                    'from the nearest driving lane; the route record is off the '
                    'drivable network'.format(ev_id, spawn_transform.location.x,
                                              spawn_transform.location.y,
                                              spawn_transform.location.z, offset))
            spawn_transform.location.z = wp.transform.location.z + 1.321

            carla_vehicle = self._world.try_spawn_actor(blueprint, spawn_transform)
            if carla_vehicle is None:
                raise EgoVehicleSpawnError('Failed to spawn ego {} at {}'.format(ev_id, spawn_transform))
            # Until registration succeeds, clean() cannot see this actor.
            try:
                self._world.tick()
                self.ego_vehicles[ev_id] = TaskVehicle(
                    carla_vehicle, route_config[ev_id][idx+1:], self._spawn_transforms,
                    False if endless_config is None else endless_config[ev_id],
                    route_plan=None if route_plan is None else route_plan[idx:])
            except Exception:
                try:
                    carla_vehicle.destroy()
                except RuntimeError:
                    pass  # The simulator may already be unreachable.
                raise

            self.reward_handlers[ev_id] = self._build_instance(
                self._reward_configs[ev_id], self.ego_vehicles[ev_id])
            self.terminal_handlers[ev_id] = self._build_instance(
                self._terminal_configs[ev_id], self.ego_vehicles[ev_id])

            self.reward_buffers[ev_id] = []
            self.info_buffers[ev_id] = {
                'collisions_layout': [],
                'collisions_vehicle': [],
                'collisions_pedestrian': [],
                'collisions_others': [],
                'red_light': [],
                'encounter_light': [],
                'stop_infraction': [],
                'encounter_stop': [],
                'route_dev': [],
                'vehicle_blocked': [],
                'outside_lane': [],
                'wrong_lane': []
            }

            ev_spawn_locations.append(carla_vehicle.get_location())
        return ev_spawn_locations

    @staticmethod
    def _build_instance(config, ego_vehicle):
        module_str, class_str = config['entry_point'].split(':')
        _Class = getattr(import_module('envs.carla_gym.core.task_actor.ego_vehicle.'+module_str), class_str)
        return _Class(ego_vehicle, **config.get('kwargs', {}))

    def apply_control(self, control_dict):
        for ev_id, control in control_dict.items():
            self.ego_vehicles[ev_id].vehicle.apply_control(control)
    def compute_step_penalty(self, info):
        # score_penalty_step = 1.0 * (PENALTY_OUTSIDE_LANE ** info['outside_lane'])\
        #             * (PENALTY_WRONG_LANE ** info['wrong_lane']) \
        #             * (PENALTY_COLLISION_VEHICLE ** info['collisions_vehicle'])
                    # * (PENALTY_COLLISION_STATIC ** info['collisions_layout']) \
                    # * (PENALTY_COLLISION_PEDESTRIAN ** info['collisions_pedestrian']) \
                    # * (PENALTY_TRAFFIC_LIGHT ** info['run_red_light']) \
                    # * (PENALTY_STOP ** info['run_stop_sign'])
        score_penalty_step = info['collisions_vehicle']
        return score_penalty_step
    def tick(self, timestamp):
        reward_dict, done_dict, info_dict = {}, {}, {}

        for ev_id, ev in self.ego_vehicles.items():
            info_criteria = ev.tick(timestamp)
            info = info_criteria.copy()
            done, timeout, terminal_reward, terminal_debug = self.terminal_handlers[ev_id].get(timestamp)
            reward, reward_debug = self.reward_handlers[ev_id].get(terminal_reward)

            reward_dict[ev_id] = reward
            done_dict[ev_id] = done
            info_dict[ev_id] = info
            info_dict[ev_id]['timeout'] = timeout
            info_dict[ev_id]['reward_debug'] = reward_debug
            info_dict[ev_id]['terminal_debug'] = terminal_debug

            # accumulate into buffers
            self.reward_buffers[ev_id].append(reward)
            penalty_step={'collisions_pedestrian':0,'collisions_layout':0,\
                          'collisions_vehicle':0.0,
                          'run_red_light':0,'encounter_light':0, \
                          'route_deviation':0, 'wrong_lane':0,'blocked':0,\
                            'run_stop_sign':0,'outside_lane':0}
            if info['collision']:
                if info['collision']['collision_type'] == 0:
                    penalty_step['collisions_layout'] = 1
                    self.info_buffers[ev_id]['collisions_layout'].append(info['collision'])
                elif info['collision']['collision_type'] == 1:
                    penalty_step['collisions_vehicle'] = 1.0
                    self.info_buffers[ev_id]['collisions_vehicle'].append(info['collision'])
                elif info['collision']['collision_type'] == 2:
                    penalty_step['collisions_pedestrian'] = 1
                    self.info_buffers[ev_id]['collisions_pedestrian'].append(info['collision'])
                else:
                    self.info_buffers[ev_id]['collisions_others'].append(info['collision'])
            if info['run_red_light']:
                penalty_step['run_red_light'] = 1
                self.info_buffers[ev_id]['red_light'].append(info['run_red_light'])
            if info['encounter_light']:
                penalty_step['encounter_light'] = 1
                self.info_buffers[ev_id]['encounter_light'].append(info['encounter_light'])
            if info['run_stop_sign']:
                if info['run_stop_sign']['event'] == 'encounter':
                    penalty_step['run_stop_sign'] = 1
                    self.info_buffers[ev_id]['encounter_stop'].append(info['run_stop_sign'])
                elif info['run_stop_sign']['event'] == 'run':
                    penalty_step['run_stop_sign'] = 1
                    self.info_buffers[ev_id]['stop_infraction'].append(info['run_stop_sign'])
            if info['route_deviation']:
                penalty_step['route_deviation'] = 1
                self.info_buffers[ev_id]['route_dev'].append(info['route_deviation'])
            if info['blocked']:
                penalty_step['blocked'] = 1
                self.info_buffers[ev_id]['vehicle_blocked'].append(info['blocked'])
            if info['outside_route_lane']:
                if info['outside_route_lane']['outside_lane']:
                    penalty_step['outside_lane'] = 1
                    self.info_buffers[ev_id]['outside_lane'].append(info['outside_route_lane'])
                if info['outside_route_lane']['wrong_lane']:
                    penalty_step['wrong_lane'] = 1
                    self.info_buffers[ev_id]['wrong_lane'].append(info['outside_route_lane'])
            info_dict[ev_id]['step_penalty'] = self.compute_step_penalty(penalty_step)
            # save episode summary
            if done:
                info_dict[ev_id]['episode_event'] = self.info_buffers[ev_id]
                info_dict[ev_id]['episode_event']['timeout'] = info['timeout']
                info_dict[ev_id]['episode_event']['route_completion'] = info['route_completion']
                info_dict[ev_id]['success'] = terminal_debug['success']

                total_length = float(info['route_completion']['route_length_in_m']) / 1000
                completed_length = float(info['route_completion']['route_completed_in_m']) / 1000
                total_length = max(total_length, 0.001)
                completed_length = max(completed_length, 0.001)

                outside_lane_length = np.sum([x['distance_traveled']
                                              for x in self.info_buffers[ev_id]['outside_lane']]) / 1000
                wrong_lane_length = np.sum([x['distance_traveled']
                                            for x in self.info_buffers[ev_id]['wrong_lane']]) / 1000

                if ev._endless:
                    score_route = completed_length
                else:
                    if info['route_completion']['is_route_completed']:
                        score_route = 1.0
                    else:
                        score_route = completed_length / total_length

                n_collisions_layout = int(len(self.info_buffers[ev_id]['collisions_layout']))
                n_collisions_vehicle = int(len(self.info_buffers[ev_id]['collisions_vehicle']))
                n_collisions_pedestrian = int(len(self.info_buffers[ev_id]['collisions_pedestrian']))
                n_collisions_others = int(len(self.info_buffers[ev_id]['collisions_others']))
                n_red_light = int(len(self.info_buffers[ev_id]['red_light']))
                n_encounter_light = int(len(self.info_buffers[ev_id]['encounter_light']))
                n_stop_infraction = int(len(self.info_buffers[ev_id]['stop_infraction']))
                n_encounter_stop = int(len(self.info_buffers[ev_id]['encounter_stop']))
                n_collisions = n_collisions_layout + n_collisions_vehicle + n_collisions_pedestrian + n_collisions_others

                score_penalty = 1.0 * (1 - (outside_lane_length+wrong_lane_length)/completed_length) \
                    * (PENALTY_COLLISION_STATIC ** n_collisions_layout) \
                    * (PENALTY_COLLISION_VEHICLE ** n_collisions_vehicle) \
                    * (PENALTY_COLLISION_PEDESTRIAN ** n_collisions_pedestrian) \
                    * (PENALTY_TRAFFIC_LIGHT ** n_red_light) \
                    * (PENALTY_STOP ** n_stop_infraction) \

                if info['route_completion']['is_route_completed'] and n_collisions == 0:
                    is_route_completed_nocrash = 1.0
                else:
                    is_route_completed_nocrash = 0.0

                info_dict[ev_id]['episode_stat'] = {
                    'score_route': score_route,
                    'score_penalty': score_penalty,
                    'score_composed': max(score_route*score_penalty, 0.0),
                    'length': len(self.reward_buffers[ev_id]),
                    'reward': np.sum(self.reward_buffers[ev_id]),
                    'timeout': float(info['timeout']),
                    'is_route_completed': float(info['route_completion']['is_route_completed']),
                    'is_route_completed_nocrash': is_route_completed_nocrash,
                    'route_completed_in_km': completed_length,
                    'route_length_in_km': total_length,
                    'percentage_outside_lane': outside_lane_length / completed_length,
                    'percentage_wrong_lane': wrong_lane_length / completed_length,
                    'collisions_layout': n_collisions_layout / completed_length,
                    'collisions_vehicle': n_collisions_vehicle / completed_length,
                    'collisions_pedestrian': n_collisions_pedestrian / completed_length,
                    'collisions_others': n_collisions_others / completed_length,
                    'red_light': n_red_light / completed_length,
                    'light_passed': n_encounter_light-n_red_light,
                    'encounter_light': n_encounter_light,
                    'stop_infraction': n_stop_infraction / completed_length,
                    'stop_passed': n_encounter_stop-n_stop_infraction,
                    'encounter_stop': n_encounter_stop,
                    'route_dev': len(self.info_buffers[ev_id]['route_dev']) / completed_length,
                    'vehicle_blocked': len(self.info_buffers[ev_id]['vehicle_blocked']) / completed_length,
                    'success':float(terminal_debug['success']),
                }

        done_dict['__all__'] = all(done for obs_id, done in done_dict.items())
        return reward_dict, done_dict, info_dict

    def clean(self):
        for ev_id, ev in self.ego_vehicles.items():
            ev.clean()
        self.ego_vehicles = {}
        self.reward_handlers = {}
        self.terminal_handlers = {}
        self.info_buffers = {}
        self.reward_buffers = {}

    @staticmethod
    def _get_spawn_points(c_map):
        all_spawn_points = c_map.get_spawn_points()

        spawn_transforms = []
        for trans in all_spawn_points:
            wp = c_map.get_waypoint(trans.location)

            if wp.is_junction:
                wp_prev = wp
                # wp_next = wp
                while wp_prev.is_junction:
                    previous = wp_prev.previous(1.0)
                    if not previous:
                        break
                    wp_prev = previous[0]
                spawn_transforms.append([wp_prev.road_id, wp_prev.transform])
                if c_map.name == 'Town03' and (wp_prev.road_id == 44):
                    for _ in range(100):
                        spawn_transforms.append([wp_prev.road_id, wp_prev.transform])
                # while wp_next.is_junction:
                #     wp_next = wp_next.next(1.0)[0]

                # spawn_transforms.append([wp_next.road_id, wp_next.transform])
                # if c_map.name == 'Town03' and (wp_next.road_id == 44 or wp_next.road_id == 58):
                #     for _ in range(100):
                #         spawn_transforms.append([wp_next.road_id, wp_next.transform])

            else:
                spawn_transforms.append([wp.road_id, wp.transform])
                if c_map.name == 'Town03' and (wp.road_id == 44):
                    for _ in range(100):
                        spawn_transforms.append([wp.road_id, wp.transform])

        return spawn_transforms
