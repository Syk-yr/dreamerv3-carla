"""Adapted from https://github.com/zhejz/carla-roach/ CC-BY-NC 4.0 license."""

from envs.carla_gym.carla_multi_agent_env import CarlaMultiAgentEnv
from envs.carla_gym import CARLA_GYM_ROOT_DIR
from envs.carla_gym.utils import config_utils
from pathlib import Path
import json
class EndlessEnv(CarlaMultiAgentEnv):
    def __init__(self, carla_map, host, port, seed, no_rendering, obs_configs, reward_configs, terminal_configs,
                 num_zombie_vehicles, num_zombie_walkers, weather_group, route_file=None, full_route=False):
        all_tasks = self.build_all_tasks(carla_map, num_zombie_vehicles, num_zombie_walkers, weather_group, route_file, full_route)
        super().__init__(carla_map, host, port, seed, no_rendering,
                         obs_configs, reward_configs, terminal_configs, all_tasks)
        self._dense_xml_routes = {}

    def _prepare_episode(self):
        # Only full-route dense XML tasks opt in; sparse XML keeps HR routing.
        if self._task.get('spawn_index') != 0 or not self._task.get('route_file'):
            return
        transforms = self._task['ego_vehicles']['routes']['hero']
        if len(transforms) < 2 or len(transforms) > 512:
            return
        gaps = [a.location.distance(b.location) for a, b in zip(transforms, transforms[1:])]
        if not all(0.1 <= gap <= 6.0 for gap in gaps):
            return
        key = (self._task['route_file'], self._task['route_id'])
        if key not in self._dense_xml_routes:
            from envs.carla_gym.envs.roundabout.dense_route import DenseRouteNoMatch, project_dense_route
            try:
                self._dense_xml_routes[key] = project_dense_route(self._world.get_map(), transforms)
            except DenseRouteNoMatch:
                if self.carla_map != 'Town03':
                    raise
                # Some Town03 XML paths change lanes; let TaskVehicle project their ordered points.
                self._dense_xml_routes[key] = None
        self._task['route_plans'] = {'hero': self._dense_xml_routes[key]}

    @staticmethod
    def build_all_tasks(carla_map, num_zombie_vehicles, num_zombie_walkers, weather_group, route_file=None, full_route=False):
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
            routes_name = 'routes.xml'
            routes_path = Path(route_file).expanduser() if route_file else description_folder / routes_name
            if route_file and not routes_path.is_absolute():
                routes_path = description_folder / routes_path
            if not routes_path.exists() and route_file is None:
                routes_path = description_folder / 'routes.xml'
            if not routes_path.is_file():
                raise FileNotFoundError('Roundabout route XML not found: {}'.format(routes_path))
            route_descriptions_dict = config_utils.parse_routes_file(routes_path)
            for weather in weathers:
                for route_id, route_description in route_descriptions_dict.items():
                    task = {
                        'weather': weather,
                        'description_folder': 'None',
                        'route_id': route_id,
                        'route_file': str(routes_path),
                        'num_zombie_vehicles': num_zombie_vehicles,
                        'num_zombie_walkers': num_zombie_walkers,
                        'ego_vehicles': {
                            'routes': route_description['ego_vehicles'],
                            'actors': actor_configs_dict['ego_vehicles'],
                            # finite episodes for the roundabout maps: the route is
                            # the generated ring traversal, not an endless extension
                            # Single-waypoint XML records a spawn, not a finite route.
                            'endless': {'hero': len(route_description['ego_vehicles']['hero']) == 1}
                        },
                        'scenario_actors': {},
                    }
                    if full_route and len(route_description['ego_vehicles']['hero']) > 1:
                        task['spawn_index'] = 0
                        task['align_spawn_to_road'] = True
                    all_tasks.append(task)
        else:
            if route_file is not None:
                raise ValueError('No roundabout route directory for {}'.format(carla_map))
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
