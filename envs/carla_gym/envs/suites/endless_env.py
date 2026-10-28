"""Adapted from https://github.com/zhejz/carla-roach/ CC-BY-NC 4.0 license."""

from envs.carla_gym.carla_multi_agent_env import CarlaMultiAgentEnv
from envs.carla_gym import CARLA_GYM_ROOT_DIR
from envs.carla_gym.utils import config_utils
import json
class EndlessEnv(CarlaMultiAgentEnv):
    def __init__(self, carla_map, host, port, seed, no_rendering, obs_configs, reward_configs, terminal_configs,
                 num_zombie_vehicles, num_zombie_walkers, weather_group):
        all_tasks = self.build_all_tasks(carla_map, num_zombie_vehicles, num_zombie_walkers, weather_group)
        super().__init__(carla_map, host, port, seed, no_rendering,
                         obs_configs, reward_configs, terminal_configs, all_tasks)

    @staticmethod
    def build_all_tasks(carla_map, num_zombie_vehicles, num_zombie_walkers, weather_group):
        if weather_group == 'new':
            weathers = ['SoftRainSunset', 'WetSunset']
        elif weather_group == 'train':
            weathers = ['ClearNoon', 'WetNoon', 'HardRainNoon', 'ClearSunset']
        elif weather_group == 'all':
            weathers = ['Default', 'ClearNoon', 'CloudyNoon', 'WetNoon', 'WetCloudyNoon', 'SoftRainNoon',
                        'MidRainyNoon', 'HardRainNoon', 'ClearSunset', 'CloudySunset', 'WetSunset', 'WetCloudySunset',
                        'SoftRainSunset', 'MidRainSunset', 'HardRainSunset']
        else:
            weathers = [weather_group]
        all_tasks = []
        endless_dict = {
                'ego_vehicles': {
                    'hero': True
                }
            }
        if carla_map == 'Town03' or carla_map == 'Town15' or carla_map == 'Town04':
            description_folder = CARLA_GYM_ROOT_DIR / 'envs/roundabout' / carla_map
            actor_configs_dict = json.load(open(description_folder / 'actors.json'))
            # Town15 has no single-point routes for its roundabouts; the 91
            # generated arm-to-arm traversals live in routes_2.xml (Town03 keeps
            # the original routes.xml to avoid changing existing training).
            routes_name = 'routes_2.xml' if carla_map == 'Town15' else 'routes.xml'
            routes_path = description_folder / routes_name
            if not routes_path.exists():
                routes_path = description_folder / 'routes.xml'
            route_descriptions_dict = config_utils.parse_routes_file(routes_path)
            for weather in weathers:
                for route_id, route_description in route_descriptions_dict.items():
                    task = {
                        'weather': weather,
                        'description_folder': 'None',
                        'route_id': route_id,
                        'num_zombie_vehicles': num_zombie_vehicles,
                        'num_zombie_walkers': num_zombie_walkers,
                        'ego_vehicles': {
                            'routes': route_description['ego_vehicles'],
                            'actors': actor_configs_dict['ego_vehicles'],
                            # finite episodes for the roundabout maps: the route is
                            # the generated ring traversal, not an endless extension
                            'endless': {'hero': False}
                        },
                        'scenario_actors': {},
                    }
                    all_tasks.append(task)
        else:
            actor_configs_dict = {
                'ego_vehicles': {
                    'hero': {'model': 'vehicle.lincoln.mkz_2020'}
                }
            }
            route_descriptions_dict = {
                'ego_vehicles': {
                    'hero': []
                }
            }
            for weather in weathers:
                task = {
                    'weather': weather,
                    'description_folder': 'None',
                    'route_id': 0,
                    'num_zombie_vehicles': num_zombie_vehicles,
                    'num_zombie_walkers': num_zombie_walkers,
                    'ego_vehicles': {
                        'routes': route_descriptions_dict['ego_vehicles'],
                        'actors': actor_configs_dict['ego_vehicles'],
                        'endless': endless_dict['ego_vehicles']
                    },
                    'scenario_actors': {},
                }
                all_tasks.append(task)
        
        

        return all_tasks
