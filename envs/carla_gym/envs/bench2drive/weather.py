"""Bench2Drive weather settings on top of ``carla.WeatherParameters``.

Every Bench2Drive route carries a small ``<weathers>`` timeline: a list of
``(route_percentage, {field: value})`` samples.  Bench2Drive writes a negative
value for fields it wants to leave untouched (the 0.0.4 validation set is
entirely ``-1``), so such fields fall back to CARLA's own defaults.

For an episode that starts in the middle of a long route, the episode progress
is used as the percentage.  This is exact for the short benchmark routes (the
episode covers the whole route) and an approximation for the 5-10 km training
routes; see ``docs/bench2drive_integration.md``.
"""

from __future__ import annotations

import random
from typing import Dict, Optional, Sequence

import carla

from envs.carla_gym.envs.bench2drive.catalog import WEATHER_GROUPS
from envs.carla_gym.envs.bench2drive.config import Bench2DriveConfig
from envs.carla_gym.envs.bench2drive.route_parser import WEATHER_FIELDS, RouteSpec, WeatherSample


def default_weather_values() -> Dict[str, float]:
    """CARLA defaults for every weather field used by Bench2Drive."""
    defaults = carla.WeatherParameters()
    values: Dict[str, float] = {}
    for name in WEATHER_FIELDS:
        if hasattr(defaults, name):
            values[name] = float(getattr(defaults, name))
    return values


def fill_weather_values(values: Dict[str, float]) -> Dict[str, float]:
    """Replace missing/negative fields with CARLA defaults."""
    result = default_weather_values()
    for name, value in (values or {}).items():
        if name in result and float(value) >= 0.0:
            result[name] = float(value)
    return result


def _weather_values(name: str) -> Dict[str, float]:
    """Field dict of a named CARLA weather preset (``ClearNoon``, ...)."""
    preset = getattr(carla.WeatherParameters, name, None)
    if preset is None:
        preset = carla.WeatherParameters.ClearNoon
    return {
        field: float(getattr(preset, field))
        for field in WEATHER_FIELDS
        if hasattr(preset, field)
    }


def interpolate_weather(
    samples: Sequence[WeatherSample], percentage: float
) -> Dict[str, float]:
    """Linear interpolation between two timeline samples (B2D's weather_sim)."""
    if not samples:
        return default_weather_values()
    percentage = float(max(0.0, min(100.0, percentage)))
    ordered = sorted(samples, key=lambda sample: sample.percentage)

    previous = ordered[0]
    following = ordered[0]
    for sample in ordered:
        if sample.percentage <= percentage:
            previous = sample
        if sample.percentage >= percentage:
            following = sample
            break

    span = following.percentage - previous.percentage
    if span <= 1e-6:
        return fill_weather_values(previous.values)

    ratio = (percentage - previous.percentage) / span
    values = default_weather_values()
    for name in values:
        start = previous.values.get(name, -1.0)
        end = following.values.get(name, -1.0)
        start = values[name] if start < 0 else float(start)
        end = start if end < 0 else float(end)
        values[name] = start + (end - start) * ratio
    return values


class WeatherTimeline(object):
    """A resolved weather setting: either a fixed name or a route timeline."""

    def __init__(
        self,
        samples: Optional[Sequence[WeatherSample]] = None,
        fixed_name: Optional[str] = None,
        source: str = 'xml',
    ):
        self.samples = list(samples or ())
        self.fixed_name = fixed_name
        self.source = source

    @property
    def is_dynamic(self) -> bool:
        """True only when the timeline actually changes a weather field."""
        if self.fixed_name is not None or len(self.samples) < 2:
            return False
        first = fill_weather_values(self.samples[0].values)
        for sample in self.samples[1:]:
            values = fill_weather_values(sample.values)
            if any(abs(values[key] - first[key]) > 1e-6 for key in first):
                return True
        return False

    def at(self, percentage: float = 0.0) -> Dict[str, float]:
        if self.fixed_name is not None:
            return fill_weather_values(_weather_values(self.fixed_name))
        return interpolate_weather(self.samples, percentage)

    def apply(self, world: carla.World, percentage: float = 0.0) -> None:
        if self.fixed_name is not None:
            world.set_weather(carla.WeatherParameters(**self.at(0.0)))
            return
        values = self.at(percentage)
        world.set_weather(carla.WeatherParameters(**values))

    def __repr__(self) -> str:  # pragma: no cover - logging only
        if self.fixed_name is not None:
            return 'WeatherTimeline(fixed={}, source={})'.format(self.fixed_name, self.source)
        return 'WeatherTimeline(samples={}, source={})'.format(len(self.samples), self.source)


def _group_weather_name(group: str, rng: random.Random) -> str:
    names = WEATHER_GROUPS.get(str(group))
    if names:
        return rng.choice(list(names))
    # Any other value is treated as a literal CARLA weather name, matching the
    # behaviour of EndlessEnv/LeaderboardEnv.
    if hasattr(carla.WeatherParameters, str(group)):
        return str(group)
    return 'ClearNoon'


def resolve_weather(
    route: RouteSpec,
    cfg: Bench2DriveConfig,
    rng: Optional[random.Random] = None,
) -> WeatherTimeline:
    """Resolve the env config + route XML into an applicable weather setting."""
    rng = rng or random.Random(0)

    if cfg.weather_mode == 'fixed':
        return WeatherTimeline(fixed_name=cfg.weather_name, source='fixed')
    if cfg.weather_mode == 'group':
        return WeatherTimeline(
            fixed_name=_group_weather_name(cfg.weather_group, rng), source='group'
        )

    samples = [sample for sample in route.weathers if not sample.is_unspecified()]
    if not samples:
        # The whole timeline is -1 (the 0.0.4 validation set): use the configured
        # weather group instead of pushing invalid values into CARLA.
        return WeatherTimeline(
            fixed_name=_group_weather_name(cfg.weather_group, rng), source='xml-empty'
        )
    return WeatherTimeline(samples=samples, source='xml')
