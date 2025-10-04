from envs.carla_gym.agents.navigation.global_route_planner import GlobalRoutePlanner
import carla
import numpy as np

import matplotlib.pyplot as plt
import random
class World(object):
    """ Class representing the surrounding environment """

    def __init__(self):
        """Constructor method"""
        town = 'Town15'
        ego_filter = 'vehicle.lincoln.mkz_2020'
        self.client = carla.Client('localhost', 2000)
        self.client.set_timeout(10.0)
        
        self.world = self.client.load_world(town)
        self.world = self.client.get_world()
        self.map = self.world.get_map()
        self._planner = GlobalRoutePlanner(self.map, resolution=1.0)
        self.ego_bp = self.world.get_blueprint_library().find(ego_filter)
        self.ego_bp.set_attribute('role_name','hero')
    def spawn_ego(self, start):
        self.ego = self.world.try_spawn_actor(self.ego_bp, carla.Transform(carla.Location(x=start[0], y=start[1], z=start[2])))
        return self.ego

if __name__ == '__main__':
    world = World()
    start = [-1021.21, 111.18, 168.00]
    end = [-1018.08, 109.84, 168.00]
    start = carla.Location(x=start[0], y=start[1], z=start[2])
    ego = world.spawn_ego(start)
    if ego is None:
        print("Failed to spawn ego vehicle")
        exit()
    else:
        print("Spawned ego vehicle")
    end = carla.Location(x=end[0], y=end[1], z=end[2])
    route = world._planner.trace_route(start, end)
    route_x = [world.map.get_waypoint(carla.Location(x=route[i][0], y=route[i][1], z=route[i][2])).transform.location.x for i in range(len(route))]
    route_y = [world.map.get_waypoint(carla.Location(x=route[i][0], y=route[i][1], z=route[i][2])).transform.location.y for i in range(len(route))]
    print(route)
    plt.figure(figsize=(10, 8))
    plt.plot(route_x, route_y)
    plt.show()
    