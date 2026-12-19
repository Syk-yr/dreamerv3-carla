"""Adapted from https://github.com/zhejz/carla-roach/ CC-BY-NC 4.0 license."""

import logging
import random

import carla

from .zombie_walker import ZombieWalker


class ZombieWalkerHandler:
    """Spawn background pedestrians near the current route, including on maps without Nav files."""

    def __init__(self, client, spawn_distance_to_ev=10., seed=0):
        self._world = client.get_world()
        self._map = self._world.get_map()
        self._rng = random.Random(seed)
        self._spawn_distance_to_ev = spawn_distance_to_ev
        self.zombie_walkers = {}

    def reset(self, num_zombie_walkers, egos):
        bounds = num_zombie_walkers
        count = int(bounds) if isinstance(bounds, (int, float)) else self._rng.randint(*map(int, bounds))
        if count <= 0:
            return
        egos = tuple(egos)
        starts = [ev.vehicle.get_location() for ev in egos]
        candidates = [(wp, side) for ev in egos for wp, _ in ev.route_plan[:90:3] for side in (-1, 1)]
        self._rng.shuffle(candidates)
        library = list(self._world.get_blueprint_library().filter('walker.pedestrian.*'))
        placed = []
        # A finite candidate list avoids waiting forever for a navigation mesh.
        for road, side in candidates:
            tf = road.transform
            sample = tf.location + tf.get_right_vector() * (side * 8.)
            wp = self._map.get_waypoint(carla.Location(sample), lane_type=carla.LaneType.Sidewalk)
            if not wp or wp.lane_width < .9:
                continue
            loc = wp.transform.location
            if (loc.distance(tf.location) > 24. or abs(loc.z - tf.location.z) > 2.
                    or any(loc.distance(p) < self._spawn_distance_to_ev for p in starts)
                    or any(loc.distance(p) < 3. for p in placed)):
                continue
            path = [loc]
            reverse = self._rng.choice((True, False))
            for _ in range(10):
                options = wp.previous(2.) if reverse else wp.next(2.)
                if not options or options[0].lane_type != carla.LaneType.Sidewalk:
                    break
                wp = options[0]
                if wp.transform.location.distance(path[-1]) > 3.:
                    break
                path.append(wp.transform.location)
            if len(path) < 4:
                continue
            bp = self._rng.choice(library)
            if bp.has_attribute('is_invincible'):
                bp.set_attribute('is_invincible', 'false')
            spawn = carla.Transform(carla.Location(loc.x, loc.y, loc.z + .95))
            walker = self._world.try_spawn_actor(bp, spawn)
            if walker is None:
                continue
            self.zombie_walkers[walker.id] = ZombieWalker(walker, path, self._rng.uniform(1., 1.8))
            placed.append(loc)
            if len(placed) == count:
                break
        logging.getLogger(__name__).debug('Background walkers placed %d/%d', len(placed), count)

    def tick(self):
        for walker in self.zombie_walkers.values():
            walker.tick()

    def clean(self):
        for walker in self.zombie_walkers.values():
            walker.clean()
        self.zombie_walkers.clear()
