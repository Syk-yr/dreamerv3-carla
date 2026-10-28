"""Bench2Drive scene/road settings embedded in the HR driving stack.

The package is intentionally split into a carla-free half and a carla-side half:

* :mod:`envs.bench2drive.route_parser`, :mod:`envs.bench2drive.catalog` and
  :mod:`envs.bench2drive.config` only need the Python standard library, so the
  route/scenario/scene definitions can be inspected and unit-tested offline.
* :mod:`envs.bench2drive.route_builder`, :mod:`envs.bench2drive.scene_builder`,
  :mod:`envs.bench2drive.scene_actors` and :mod:`envs.bench2drive.env` touch
  ``carla`` and are only imported by the running simulator.

Data files live in ``envs/bench2drive/data`` and are copied verbatim from
Bench2Drive 0.0.4 (``leaderboard/data``).  See ``docs/bench2drive_integration.md``.
"""

from envs.carla_gym.envs.bench2drive.route_parser import (
    RouteSpec,
    ScenarioSpec,
    WeatherSample,
    parse_routes_file,
    load_routes,
    resolve_route_file,
    ROUTE_FILES,
)
from envs.carla_gym.envs.bench2drive.catalog import (
    ABILITY_SCENARIOS,
    SCENARIO_ABILITIES,
    SCENARIO_FAMILIES,
    WEATHER_GROUPS,
    expand_scenario_types,
    scenario_family,
)

__all__ = [
    'RouteSpec',
    'ScenarioSpec',
    'WeatherSample',
    'parse_routes_file',
    'load_routes',
    'resolve_route_file',
    'ROUTE_FILES',
    'ABILITY_SCENARIOS',
    'SCENARIO_ABILITIES',
    'SCENARIO_FAMILIES',
    'WEATHER_GROUPS',
    'expand_scenario_types',
    'scenario_family',
]
