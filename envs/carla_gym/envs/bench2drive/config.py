"""Configuration object + task-catalogue construction for Bench2Drive scenes.

The env config (``configs/train_envs/b2d_*.yaml``) is a plain dict; this module
turns it into a validated :class:`Bench2DriveConfig` and builds the lightweight
task catalogue (one entry per ``(route, scenario)`` pair).  Heavy objects
(CARLA transforms, dense road polylines) are created lazily on reset, so a
catalogue of thousands of scenes costs almost no memory.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from envs.carla_gym.envs.bench2drive.catalog import expand_scenario_types
from envs.carla_gym.envs.bench2drive.route_parser import RouteSpec

SPAWN_MODES = ('near_scenario', 'start')
WEATHER_MODES = ('xml', 'group', 'fixed')
SCENARIO_ACTOR_MODES = ('all', 'static', 'off')


def _as_tuple(value, cast=None) -> Tuple:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    try:
        items = tuple(value)
    except TypeError:
        items = (value,)
    if cast is not None:
        items = tuple(cast(item) for item in items)
    return items


def _as_range(value, cast=float) -> Tuple[float, float]:
    """Accept ``[low, high]`` (zombie counts) or two scalars."""
    if value is None:
        return (0.0, 0.0)
    if isinstance(value, (int, float)):
        return (float(value), float(value))
    items = tuple(value)
    if len(items) == 1:
        return (cast(items[0]), cast(items[0]))
    return (cast(items[0]), cast(items[1]))


@dataclass
class Bench2DriveConfig:
    """Everything needed to turn Bench2Drive XML into HR tasks."""

    # --- data selection -----------------------------------------------------
    route_file: str = 'training'
    town: str = ''
    scenario_types: Tuple[str, ...] = ()
    scenario_abilities: Tuple[str, ...] = ()
    route_ids: Tuple[int, ...] = ()
    max_tasks: int = 1200

    # --- episode geometry ---------------------------------------------------
    spawn_mode: str = 'near_scenario'
    approach_distance: float = 60.0
    max_route_len: float = 600.0
    full_route: bool = False
    scene_distance_cap: float = 60.0
    dense_threshold: float = 5.0
    route_resolution: float = 2.0
    route_cache_size: int = 8

    # --- scene actors -------------------------------------------------------
    scenario_actors: str = 'all'
    actor_activation_distance: float = 45.0
    max_scene_actors: int = 4

    # --- weather ------------------------------------------------------------
    weather_mode: str = 'xml'
    weather_group: str = 'train'
    weather_name: str = 'ClearNoon'
    weather_follow_route: bool = True

    # --- background traffic -------------------------------------------------
    num_zombie_vehicles: Tuple[float, float] = (60.0, 100.0)
    num_zombie_walkers: Tuple[float, float] = (1.0, 2.0)

    #: filled by :meth:`from_dict`, not read from the YAML directly
    extra: Dict[str, object] = field(default_factory=dict)

    # ------------------------------------------------------------------ build
    @classmethod
    def from_dict(cls, cfg: Optional[dict] = None, town: str = '') -> 'Bench2DriveConfig':
        cfg = dict(cfg or {})
        if 'carla_map' in cfg:
            town = str(cfg.pop('carla_map'))
        if 'town' in cfg:
            town = str(cfg.pop('town'))

        known = {}
        for key in cls.__dataclass_fields__:  # type: ignore[attr-defined]
            if key in ('extra', 'town'):
                continue
            if key in cfg:
                known[key] = cfg.pop(key)

        result = cls(town=town, **known)
        # Full-route mode defaults to the complete catalogue; a caller may
        # still explicitly set max_tasks to sample it.
        if result.full_route is True and 'max_tasks' not in known:
            result.max_tasks = 0
        result.scenario_types = _as_tuple(result.scenario_types, str)
        result.scenario_abilities = _as_tuple(result.scenario_abilities, str)
        result.route_ids = _as_tuple(result.route_ids, int)
        result.num_zombie_vehicles = _as_range(result.num_zombie_vehicles)
        result.num_zombie_walkers = _as_range(result.num_zombie_walkers)
        result.max_tasks = int(result.max_tasks)
        result.approach_distance = float(result.approach_distance)
        result.max_route_len = float(result.max_route_len)
        if not isinstance(result.full_route, bool):
            raise ValueError("full_route must be a boolean")
        result.scene_distance_cap = float(result.scene_distance_cap)
        result.dense_threshold = float(result.dense_threshold)
        result.route_resolution = float(result.route_resolution)
        result.route_cache_size = int(result.route_cache_size)
        result.actor_activation_distance = float(result.actor_activation_distance)
        result.max_scene_actors = int(result.max_scene_actors)
        result.extra = cfg
        result.validate()
        return result

    def validate(self) -> None:
        if self.spawn_mode not in SPAWN_MODES:
            raise ValueError(
                'spawn_mode must be one of {}, got {!r}'.format(SPAWN_MODES, self.spawn_mode)
            )
        if self.weather_mode not in WEATHER_MODES:
            raise ValueError(
                'weather_mode must be one of {}, got {!r}'.format(
                    WEATHER_MODES, self.weather_mode
                )
            )
        if self.scenario_actors not in SCENARIO_ACTOR_MODES:
            raise ValueError(
                'scenario_actors must be one of {}, got {!r}'.format(
                    SCENARIO_ACTOR_MODES, self.scenario_actors
                )
            )
        if self.max_route_len <= 0:
            raise ValueError('max_route_len must be positive')
        if self.approach_distance < 0:
            raise ValueError('approach_distance must be >= 0')
        if self.scene_distance_cap < 0:
            raise ValueError('scene_distance_cap must be >= 0')
        if self.route_resolution <= 0:
            raise ValueError('route_resolution must be positive')
        for name, bounds in (('num_zombie_vehicles', self.num_zombie_vehicles),
                             ('num_zombie_walkers', self.num_zombie_walkers)):
            if bounds[0] < 0 or bounds[1] < bounds[0]:
                raise ValueError('{} must have ordered nonnegative bounds'.format(name))
        # Fail early on a typo in an ability name instead of training on nothing.
        expand_scenario_types(self.scenario_types, self.scenario_abilities)

    @property
    def scenario_type_filter(self) -> List[str]:
        return expand_scenario_types(self.scenario_types, self.scenario_abilities)


def filter_routes(
    routes: Sequence[RouteSpec],
    cfg: Bench2DriveConfig,
    town: Optional[str] = None,
) -> List[RouteSpec]:
    """Filter a route file by town and explicit route ids."""
    town = cfg.town if town is None else town
    wanted_ids = set(int(x) for x in cfg.route_ids)
    selected = []
    for route in routes:
        if town and route.town != town:
            continue
        if wanted_ids and route.route_id not in wanted_ids:
            continue
        selected.append(route)
    return selected


def build_task_metas(
    routes: Sequence[RouteSpec],
    cfg: Bench2DriveConfig,
    town: Optional[str] = None,
) -> List[Dict[str, object]]:
    """Build one lightweight task per eligible ``(route, scenario)`` pair.

    Routes whose scenario list does not match the configured
    ``scenario_types`` / ``scenario_abilities`` filter are dropped.  Tasks are
    grouped by scenario type before ``max_tasks`` stride sampling so a
    single-scenario filter still sees the whole town instead of one corner of it.
    """
    town = cfg.town if town is None else town
    type_filter = set(cfg.scenario_type_filter)

    metas: List[Dict[str, object]] = []
    for route in filter_routes(routes, cfg, town=town):
        for scenario_index, scenario in enumerate(route.scenarios):
            if scenario.trigger is None:
                continue
            if type_filter and scenario.type not in type_filter:
                continue
            metas.append(
                {
                    'route_file': route.source,
                    'route_id': int(route.route_id),
                    'town': route.town,
                    'scenario_index': int(scenario_index),
                    'scenario_type': scenario.type,
                    'scenario_name': scenario.name,
                    'num_zombie_vehicles': [int(round(v)) for v in cfg.num_zombie_vehicles],
                    'num_zombie_walkers': [int(round(v)) for v in cfg.num_zombie_walkers],
                }
            )

    if not metas:
        raise ValueError(
            'No Bench2Drive scene matched route_file={!r} town={!r} '
            'scenario_types={} abilities={} route_ids={}. '
            'Check the towns/scenarios present in the XML (see '
            'tools/check_bench2drive_integration.py --summary).'.format(
                cfg.route_file,
                town,
                list(cfg.scenario_types),
                list(cfg.scenario_abilities),
                list(cfg.route_ids),
            )
        )

    if cfg.extra.get('sequential'):
        metas.sort(key=lambda m: (int(m['route_id']), int(m['scenario_index'])))
    else:
        metas.sort(key=lambda m: (str(m['scenario_type']), int(m['route_id']), int(m['scenario_index'])))
    max_tasks = int(cfg.max_tasks)
    if max_tasks > 0 and len(metas) > max_tasks:
        step = len(metas) / float(max_tasks)
        metas = [metas[min(len(metas) - 1, int(i * step))] for i in range(max_tasks)]
    return metas


def summarize_routes(routes: Iterable[RouteSpec]) -> str:
    """Human readable town/scenario summary, used by the offline checker."""
    routes = list(routes)
    by_town: Dict[str, int] = {}
    by_scenario: Dict[str, int] = {}
    for route in routes:
        by_town[route.town] = by_town.get(route.town, 0) + 1
        for scenario in route.scenarios:
            by_scenario[scenario.type] = by_scenario.get(scenario.type, 0) + 1

    lines = ['routes: {}'.format(len(routes))]
    lines.append('towns: ' + ', '.join(
        '{}:{}'.format(town, count) for town, count in sorted(by_town.items())
    ))
    lines.append('scenarios ({} types):'.format(len(by_scenario)))
    for name in sorted(by_scenario):
        lines.append('  {:<48} {}'.format(name, by_scenario[name]))
    return '\n'.join(lines)
