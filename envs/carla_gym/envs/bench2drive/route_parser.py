"""Parse Bench2Drive route XML: road settings + scene settings.

Bench2Drive stores everything the simulator needs in one XML per route:

* road settings -- ``town``, the ``<waypoints>`` polyline and the
  ``<weathers>`` timeline;
* scene settings -- one or more ``<scenarios>`` blocks.  Each scenario has a
  ``name``, a ``type`` (one of the 44 Bench2Drive abilities), an optional
  ``<trigger_point>`` and a flat parameter list such as
  ``<distance value="120"/>`` or ``<source_dist_interval from="20" to="50"/>``.

This module only uses the standard library: it returns plain Python objects so
the data can be inspected/tested without CARLA installed.  CARLA objects are
created later by :mod:`envs.bench2drive.route_builder`.
"""

from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Tuple

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

#: Short names accepted by ``route_file`` in the env config.  A filesystem path
#: (absolute or relative to the HR repository root) is accepted as well.
ROUTE_FILES = {
    'training': 'routes_training.xml',
    'routes_training': 'routes_training.xml',
    'validation': 'routes_validation.xml',
    'routes_validation': 'routes_validation.xml',
    '220': 'bench2drive220.xml',
    'bench2drive220': 'bench2drive220.xml',
    'val': 'bench2drive_0.0.4_val.xml',
    '0.0.4_val': 'bench2drive_0.0.4_val.xml',
    'bench2drive_0.0.4_val': 'bench2drive_0.0.4_val.xml',
    'dev10': 'drivetransformer_bench2drive_dev10.xml',
    'drivetransformer_bench2drive_dev10': 'drivetransformer_bench2drive_dev10.xml',
}

#: Weather attributes understood by ``carla.WeatherParameters``.  Bench2Drive
#: writes a negative value when a field is intentionally unspecified.
WEATHER_FIELDS = (
    'cloudiness',
    'precipitation',
    'precipitation_deposits',
    'wetness',
    'wind_intensity',
    'sun_azimuth_angle',
    'sun_altitude_angle',
    'fog_density',
    'fog_distance',
    'fog_falloff',
    'scattering_intensity',
    'mie_scattering_scale',
    'rayleigh_scattering_scale',
)


@dataclass(frozen=True)
class Point3:
    """A world-space point as written in the Bench2Drive XML."""

    x: float
    y: float
    z: float

    def distance_xy(self, other: 'Point3') -> float:
        return math.hypot(self.x - other.x, self.y - other.y)

    def distance(self, other: 'Point3') -> float:
        return math.sqrt(
            (self.x - other.x) ** 2 + (self.y - other.y) ** 2 + (self.z - other.z) ** 2
        )


@dataclass(frozen=True)
class WeatherSample:
    """One ``<weather>`` entry, valid from ``percentage`` percent of the route."""

    percentage: float
    values: Dict[str, float] = field(default_factory=dict)

    def is_unspecified(self) -> bool:
        """True when every attribute is negative (Bench2Drive's "leave it" marker)."""
        return all(v < 0 for v in self.values.values()) if self.values else True


@dataclass(frozen=True)
class ScenarioSpec:
    """One ``<scenario>`` block of a Bench2Drive route."""

    name: str
    type: str
    trigger: Optional[Point3] = None
    trigger_yaw: Optional[float] = None
    parameters: Dict[str, Dict[str, str]] = field(default_factory=dict)
    actors: Tuple[Dict[str, str], ...] = ()

    def param(self, name: str, default: Optional[str] = None) -> Optional[str]:
        """Return the ``value`` attribute of ``<name value="..."/>``."""
        entry = self.parameters.get(name)
        if not entry:
            return default
        value = entry.get('value', default)
        return value

    def float_param(self, name: str, default: float) -> float:
        raw = self.param(name)
        if raw is None:
            return float(default)
        try:
            return float(raw)
        except (TypeError, ValueError):
            return float(default)

    def int_param(self, name: str, default: int) -> int:
        return int(round(self.float_param(name, default)))

    def str_param(self, name: str, default: str) -> str:
        raw = self.param(name)
        return str(default) if raw is None else str(raw)

    def bounds_param(self, name: str, default: Tuple[float, float]) -> Tuple[float, float]:
        entry = self.parameters.get(name) or {}
        try:
            low = float(entry.get('from', default[0]))
            high = float(entry.get('to', default[1]))
        except (TypeError, ValueError):
            return default
        return (low, high) if low <= high else (high, low)


@dataclass
class RouteSpec:
    """A Bench2Drive route: town + road geometry + weather + scenario list."""

    route_id: int
    town: str
    points: List[Point3]
    weathers: List[WeatherSample] = field(default_factory=list)
    scenarios: List[ScenarioSpec] = field(default_factory=list)
    road_id: Optional[int] = None
    source: str = ''

    @property
    def scenario_types(self) -> List[str]:
        return [s.type for s in self.scenarios]

    @property
    def length_m(self) -> float:
        return sum(
            self.points[i].distance_xy(self.points[i + 1])
            for i in range(len(self.points) - 1)
        )

    @property
    def median_segment_m(self) -> float:
        if len(self.points) < 2:
            return 0.0
        distances = sorted(
            self.points[i].distance_xy(self.points[i + 1])
            for i in range(len(self.points) - 1)
        )
        return distances[len(distances) // 2]


def _parse_float(element: ET.Element, name: str, default: float = 0.0) -> float:
    raw = element.attrib.get(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _parse_weathers(route_elem: ET.Element) -> List[WeatherSample]:
    samples: List[WeatherSample] = []
    for weathers_elem in route_elem.findall('weathers'):
        for weather_elem in weathers_elem.findall('weather'):
            values: Dict[str, float] = {}
            percentage = _parse_float(weather_elem, 'route_percentage', 0.0)
            for key, raw in weather_elem.attrib.items():
                if key == 'route_percentage':
                    continue
                try:
                    values[key] = float(raw)
                except (TypeError, ValueError):
                    continue
            samples.append(WeatherSample(percentage=percentage, values=values))
    samples.sort(key=lambda s: s.percentage)
    return samples


def _parse_scenarios(route_elem: ET.Element) -> List[ScenarioSpec]:
    scenarios: List[ScenarioSpec] = []
    for scenario_elem in route_elem.findall('scenarios/scenario'):
        trigger: Optional[Point3] = None
        trigger_yaw: Optional[float] = None
        parameters: Dict[str, Dict[str, str]] = {}
        actors: List[Dict[str, str]] = []

        for child in scenario_elem:
            tag = child.tag
            if tag == 'trigger_point':
                trigger = Point3(
                    _parse_float(child, 'x'),
                    _parse_float(child, 'y'),
                    _parse_float(child, 'z'),
                )
                if 'yaw' in child.attrib:
                    trigger_yaw = _parse_float(child, 'yaw')
            elif tag == 'other_actor':
                actors.append(dict(child.attrib))
            else:
                parameters[tag] = dict(child.attrib)

        scenarios.append(
            ScenarioSpec(
                name=scenario_elem.attrib.get('name', ''),
                type=scenario_elem.attrib.get('type', ''),
                trigger=trigger,
                trigger_yaw=trigger_yaw,
                parameters=parameters,
                actors=tuple(actors),
            )
        )
    return scenarios


def _parse_route(route_elem: ET.Element, source: str) -> Optional[RouteSpec]:
    waypoints_elem = route_elem.find('waypoints')
    if waypoints_elem is None:
        return None

    points: List[Point3] = []
    for position in waypoints_elem.findall('position'):
        points.append(
            Point3(
                _parse_float(position, 'x'),
                _parse_float(position, 'y'),
                _parse_float(position, 'z'),
            )
        )
    if not points:
        return None

    town = route_elem.attrib.get('town', '')
    if not town:
        return None

    road_id_raw = route_elem.attrib.get('road_id')
    try:
        road_id = int(road_id_raw) if road_id_raw is not None else None
    except (TypeError, ValueError):
        road_id = None

    scenarios = _parse_scenarios(route_elem)
    if not scenarios and route_elem.get('hr_plain') == 'true':
        # Only the HR sampler needs an anchor. The XML has no scenario actors.
        scenarios = [ScenarioSpec('LaneFollow', 'LaneFollow', points[len(points) // 2])]

    return RouteSpec(
        route_id=int(route_elem.attrib.get('id', -1)),
        town=town,
        points=points,
        weathers=_parse_weathers(route_elem),
        scenarios=scenarios,
        road_id=road_id,
        source=source,
    )


def parse_routes_file(path: str) -> List[RouteSpec]:
    """Parse a Bench2Drive route XML into :class:`RouteSpec` objects."""
    tree = ET.parse(path)
    root = tree.getroot()
    routes: List[RouteSpec] = []
    for route_elem in root.iter('route'):
        route = _parse_route(route_elem, source=os.path.basename(path))
        if route is not None:
            routes.append(route)
    if not routes:
        raise ValueError('No route found in {}'.format(path))
    return routes


def resolve_route_file(route_file: str) -> str:
    """Map a short alias (``training``, ``val``, ...) or a path to a real file."""
    if not route_file:
        raise ValueError('route_file must not be empty')
    candidate = os.path.expanduser(str(route_file))
    if os.path.isfile(candidate):
        return os.path.abspath(candidate)

    key = str(route_file).strip()
    if key.lower().endswith('.xml'):
        key = key[:-4]
    if key in ROUTE_FILES:
        return os.path.join(DATA_DIR, ROUTE_FILES[key])

    # Last chance: treat it as a path relative to the repository root.
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
    repo_candidate = os.path.join(repo_root, str(route_file))
    if os.path.isfile(repo_candidate):
        return repo_candidate

    raise FileNotFoundError(
        'Unknown Bench2Drive route file {!r}; known aliases: {}'.format(
            route_file, ', '.join(sorted(ROUTE_FILES))
        )
    )


@lru_cache(maxsize=8)
def load_routes(route_file: str = 'training') -> Tuple[RouteSpec, ...]:
    """Load (and cache) the routes of one Bench2Drive route file."""
    path = resolve_route_file(route_file)
    return tuple(parse_routes_file(path))


def parse_weather_file(path: Optional[str] = None) -> Dict[int, List[WeatherSample]]:
    """Parse ``leaderboard/data/weather.xml`` (weather_id -> samples)."""
    path = path or os.path.join(DATA_DIR, 'weather.xml')
    tree = ET.parse(path)
    cases: Dict[int, List[WeatherSample]] = {}
    for case_elem in tree.getroot().iter('case'):
        weather_id = int(case_elem.attrib.get('weather_id', -1))
        samples: List[WeatherSample] = []
        for weather_elem in case_elem.findall('weather'):
            values: Dict[str, float] = {}
            for key, raw in weather_elem.attrib.items():
                if key == 'route_percentage':
                    continue
                try:
                    values[key] = float(raw)
                except (TypeError, ValueError):
                    continue
            samples.append(
                WeatherSample(
                    percentage=_parse_float(weather_elem, 'route_percentage', 0.0),
                    values=values,
                )
            )
        samples.sort(key=lambda s: s.percentage)
        cases[weather_id] = samples
    return cases


def routes_by_town(routes: Iterable[RouteSpec], town: str) -> List[RouteSpec]:
    return [route for route in routes if route.town == town]
