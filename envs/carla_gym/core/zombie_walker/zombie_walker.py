"""Adapted from https://github.com/zhejz/carla-roach/ CC-BY-NC 4.0 license."""

import carla


class ZombieWalker:
    """Walk along a bounded sidewalk segment. No external navigation controller."""

    def __init__(self, walker, path, speed):
        self._walker = walker
        self._path = path
        self._speed = speed
        self._target = 1
        self._step = 1

    def tick(self):
        if not self._walker.is_alive:
            return
        loc = self._walker.get_location()
        if loc.distance_2d(self._path[self._target]) < .55:
            if self._target in (0, len(self._path) - 1):
                self._step *= -1
            self._target += self._step
        direction = self._path[self._target] - loc
        direction.z = 0.
        control = carla.WalkerControl()
        if direction.length() > .01:
            control.direction = direction.make_unit_vector()
            control.speed = self._speed
        self._walker.apply_control(control)

    def clean(self):
        if self._walker.is_alive:
            self._walker.destroy()
