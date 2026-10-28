#!/usr/bin/env python
"""Offline checks for the embedded Bench2Drive scene/road settings.

No CARLA, GPU or training run is required: the parser/config/weather layers are
pure standard library, and the CARLA-facing builders are exercised with small
fake ``carla`` objects.  What is checked:

1. every Bench2Drive XML parses and its counts match the published sets;
2. every scenario type found in the XML has a catalog family, and every
   ability only references known scenarios;
3. config validation, filters and ``max_tasks`` stride sampling;
4. weather parsing / interpolation / unspecified (-1) fallback;
5. dense and sparse route windows: spawn offset, trigger distance, slicing;
6. approximate scene actor generation for the main families;
7. every touched source file compiles.

Usage::

    python tools/check_bench2drive_integration.py --root .
    python tools/check_bench2drive_integration.py --root . --summary
"""

from __future__ import annotations

import argparse
import os
import sys
import types

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


# --------------------------------------------------------------------------- #
# minimal fake carla module (only what route_builder / scene_builder touch)
# --------------------------------------------------------------------------- #
class FakeLocation(object):
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = float(x), float(y), float(z)

    def distance(self, other):
        return ((self.x - other.x) ** 2 + (self.y - other.y) ** 2 + (self.z - other.z) ** 2) ** 0.5


class FakeRotation(object):
    def __init__(self, roll=0.0, pitch=0.0, yaw=0.0):
        self.roll, self.pitch, self.yaw = float(roll), float(pitch), float(yaw)


class FakeTransform(object):
    def __init__(self, location=None, rotation=None):
        self.location = location or FakeLocation()
        self.rotation = rotation or FakeRotation()


class FakeWaypoint(object):
    def __init__(self, transform, lane_width=3.5):
        self.transform = transform
        self.lane_width = float(lane_width)
        self.road_id = 1
        self.lane_id = -1
        self.is_junction = False


class FakeLaneType(object):
    Driving = 'Driving'
    Parking = 'Parking'


class FakeVector3D(object):
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = float(x), float(y), float(z)

    def length(self):
        return (self.x * self.x + self.y * self.y + self.z * self.z) ** 0.5


class FakeVehicleControl(object):
    def __init__(self, **kwargs):
        self.throttle = kwargs.get('throttle', 0.0)
        self.steer = kwargs.get('steer', 0.0)
        self.brake = kwargs.get('brake', 0.0)
        self.hand_brake = kwargs.get('hand_brake', False)
        self.gear = kwargs.get('gear', 1)


class FakeWalkerControl(object):
    def __init__(self, direction=None, speed=0.0, jump=False):
        self.direction = direction or FakeVector3D(1.0, 0.0, 0.0)
        self.speed = float(speed)
        self.jump = jump


class FakeWeatherParameters(object):
    def __init__(self, **kwargs):
        self.cloudiness = 0.0
        self.precipitation = 0.0
        self.precipitation_deposits = 0.0
        self.wetness = 0.0
        self.wind_intensity = 0.0
        self.sun_azimuth_angle = 0.0
        self.sun_altitude_angle = 70.0
        self.fog_density = 0.0
        self.fog_distance = 0.75
        self.fog_falloff = 0.0
        self.scattering_intensity = 1.0
        self.mie_scattering_scale = 0.03
        self.rayleigh_scattering_scale = 0.0331
        for key, value in kwargs.items():
            setattr(self, key, float(value))


FakeWeatherParameters.ClearNoon = FakeWeatherParameters(sun_altitude_angle=90, cloudiness=10)
FakeWeatherParameters.ClearSunset = FakeWeatherParameters(sun_altitude_angle=15, cloudiness=10)
FakeWeatherParameters.WetNoon = FakeWeatherParameters(sun_altitude_angle=90, cloudiness=40, precipitation=20)
FakeWeatherParameters.HardRainNoon = FakeWeatherParameters(
    sun_altitude_angle=90, cloudiness=100, precipitation=100
)
FakeWeatherParameters.SoftRainSunset = FakeWeatherParameters(sun_altitude_angle=15, precipitation=10)
FakeWeatherParameters.WetSunset = FakeWeatherParameters(sun_altitude_angle=15, precipitation=10)
FakeWeatherParameters.Default = FakeWeatherParameters()


def install_fake_carla():
    carla = types.ModuleType('carla')
    carla.Location = FakeLocation
    carla.Rotation = FakeRotation
    carla.Transform = FakeTransform
    carla.Waypoint = FakeWaypoint
    carla.LaneType = FakeLaneType
    carla.WeatherParameters = FakeWeatherParameters
    carla.Vector3D = FakeVector3D
    carla.VehicleControl = FakeVehicleControl
    carla.WalkerControl = FakeWalkerControl
    sys.modules['carla'] = carla
    return carla


class FakeMap(object):
    def get_waypoint(self, location, project_to_road=True, lane_type=None):
        return FakeWaypoint(FakeTransform(FakeLocation(location.x, location.y, location.z)))


class FakeAttribute(object):
    def __init__(self, values):
        self.recommended_values = list(values)
        self.value = self.recommended_values[0] if self.recommended_values else ''

    def __str__(self):
        return self.value


class FakeBlueprint(object):
    def __init__(self):
        self._attributes = {
            'number_of_wheels': '4',
            'color': FakeAttribute(['1,1,1']),
            'driver_id': FakeAttribute(['driver']),
            'role_name': 'actor',
        }

    def has_attribute(self, name):
        return name in self._attributes

    def get_attribute(self, name):
        return self._attributes[name]

    def set_attribute(self, name, value):
        self._attributes[name] = value


class FakeBlueprintLibrary(object):
    def filter(self, pattern):
        return [FakeBlueprint()]


class FakeActor(object):
    _next_id = 0

    def __init__(self, transform):
        FakeActor._next_id += 1
        self.id = FakeActor._next_id
        self._transform = FakeTransform(
            FakeLocation(
                transform.location.x, transform.location.y, transform.location.z
            ),
            FakeRotation(yaw=transform.rotation.yaw),
        )
        self.destroyed = False
        self.last_control = None

    def get_location(self):
        return self._transform.location

    def get_transform(self):
        return self._transform

    def get_velocity(self):
        return FakeVector3D()

    def apply_control(self, control):
        self.last_control = control

    def destroy(self):
        self.destroyed = True


class FakeWorld(object):
    def __init__(self):
        self._map = FakeMap()
        self.actors = []
        self.weather = None
        self.ticks = 0

    def get_map(self):
        return self._map

    def get_blueprint_library(self):
        return FakeBlueprintLibrary()

    def try_spawn_actor(self, blueprint, transform):
        actor = FakeActor(transform)
        self.actors.append(actor)
        return actor

    def set_weather(self, weather):
        self.weather = weather

    def tick(self):
        self.ticks += 1


class FakeEgoVehicle(object):
    def __init__(self):
        self.vehicle = FakeActor(FakeTransform())
        self.route_length = 600.0
        self.route_completed = 0.0


class FakeEvHandler(object):
    def __init__(self):
        self.ego_vehicles = {'hero': FakeEgoVehicle()}


class FakeBaseEnv(object):
    """Minimal stand-in for ``CarlaMultiAgentEnv`` (wiring-only smoke test)."""

    def __init__(
        self, carla_map, host, port, seed, no_rendering, obs_configs,
        reward_configs, terminal_configs, all_tasks,
    ):
        self._all_tasks = all_tasks
        self._task_idx = 0
        self._shuffle_task = False
        self._task = all_tasks[0].copy()
        self.carla_map = carla_map
        self.obs_configs = obs_configs
        self._world = FakeWorld()
        self._client = object()
        self._ev_handler = FakeEvHandler()
        self.clean_calls = 0

    def clean(self):
        self.clean_calls += 1

    @property
    def num_tasks(self):
        return len(self._all_tasks)


class FakePlanner(object):
    """Traces straight segments at 2 m resolution, enough for the sparse test."""

    def trace_route(self, origin, destination):
        from envs.carla_gym.core.task_actor.common.navigation.map_utils import RoadOption
        length = ((destination.x - origin.x) ** 2 + (destination.y - origin.y) ** 2) ** 0.5
        steps = max(2, int(length / 2.0) + 1)
        trace = []
        for idx in range(steps):
            ratio = idx / float(steps - 1)
            location = FakeLocation(
                origin.x + (destination.x - origin.x) * ratio,
                origin.y + (destination.y - origin.y) * ratio,
                origin.z + (destination.z - origin.z) * ratio,
            )
            trace.append((FakeWaypoint(FakeTransform(location)), RoadOption.LANEFOLLOW))
        return trace


# --------------------------------------------------------------------------- #
# checks
# --------------------------------------------------------------------------- #
class Checker(object):
    def __init__(self, root, summary=False):
        self.root = os.path.abspath(root)
        self.summary = summary
        self.failures = []
        self.checks = 0

    def check(self, condition, message):
        self.checks += 1
        if not condition:
            self.failures.append(message)
            print('FAIL  {}'.format(message))
        return bool(condition)

    # ----------------------------------------------------------------- data
    def check_data(self):
        from envs.carla_gym.envs.bench2drive import route_parser
        from envs.carla_gym.envs.bench2drive.config import summarize_routes

        original_cwd = os.getcwd()
        try:
            os.chdir(os.path.dirname(self.root))
            relative_xml = 'envs/carla_gym/envs/bench2drive/data/bench2drive220.xml'
            resolved = route_parser.resolve_route_file(relative_xml)
            self.check(os.path.samefile(resolved, os.path.join(self.root, relative_xml)),
                       'route path should resolve relative to the HR root')
        finally:
            os.chdir(original_cwd)

        expectations = {
            'bench2drive220.xml': 220,
            'bench2drive_0.0.4_val.xml': 220,
            'routes_training.xml': 90,
            'routes_validation.xml': 20,
            'drivetransformer_bench2drive_dev10.xml': 10,
        }
        all_types = set()
        self.routes = {}
        for filename, expected in expectations.items():
            path = os.path.join(route_parser.DATA_DIR, filename)
            self.check(os.path.isfile(path), 'missing data file {}'.format(filename))
            routes = route_parser.parse_routes_file(path)
            self.routes[filename] = routes
            self.check(
                len(routes) == expected,
                '{}: expected {} routes, parsed {}'.format(filename, expected, len(routes)),
            )
            for route in routes:
                if len(route.points) < 2:
                    self.check(False, '{} route {} has <2 points'.format(filename, route.route_id))
                if not route.scenarios:
                    self.check(False, '{} route {} has no scenario'.format(filename, route.route_id))
                for scenario in route.scenarios:
                    all_types.add(scenario.type)
                    if scenario.trigger is None:
                        self.check(
                            False,
                            '{} route {} scenario {} has no trigger'.format(
                                filename, route.route_id, scenario.name
                            ),
                        )
            if self.summary:
                print('\n--- {} ---'.format(filename))
                print(summarize_routes(routes))

        self.all_types = all_types
        val_routes = self.routes['bench2drive_0.0.4_val.xml']
        val_types = {route.scenario_types[0] for route in val_routes}
        self.check(
            len(val_types) == 42,
            '0.0.4 val should contain 42 distinct scenario types (got {})'.format(len(val_types)),
        )
        with_weather = [route for route in val_routes if route.weathers]
        self.check(
            len(with_weather) >= 216,
            '0.0.4 val should carry weather for at least 216 routes (got {})'.format(
                len(with_weather)
            ),
        )
        fully_unspecified = [
            route
            for route in with_weather
            if all(sample.is_unspecified() for sample in route.weathers)
        ]
        self.check(
            len(fully_unspecified) >= 1,
            'some 0.0.4 val routes should use only -1 weather (leave-unchanged marker)',
        )
        self.check(
            any(
                any(value < 0 for value in sample.values.values())
                for route in with_weather
                for sample in route.weathers
            ),
            'negative (unspecified) weather fields should be detected',
        )
        training = self.routes['routes_training.xml']
        self.check(
            all(route.town == 'Town12' for route in training),
            'routes_training.xml should be Town12 only',
        )
        self.check(
            all(route.length_m > 1000.0 for route in training),
            'training routes should be long (5-10 km)',
        )

    # -------------------------------------------------------------- catalog
    def check_catalog(self):
        from envs.carla_gym.envs.bench2drive import catalog

        unknown = sorted(self.all_types - set(catalog.SCENARIO_FAMILIES))
        self.check(not unknown, 'scenario types without a family: {}'.format(unknown))
        for ability, scenarios in catalog.ABILITY_SCENARIOS.items():
            for scenario in scenarios:
                self.check(
                    scenario in catalog.SCENARIO_FAMILIES,
                    'ability {} references unknown scenario {}'.format(ability, scenario),
                )
        for scenario in catalog.SCENARIO_FAMILIES:
            self.check(
                catalog.scenario_family(scenario) in
                ('route_obstacle', 'slow_lead', 'cut_in', 'crossing', 'flow', 'oncoming', 'none'),
                'unexpected family for {}'.format(scenario),
            )
        merged = catalog.expand_scenario_types(['ParkingExit'], ['Merging'])
        self.check('ParkingExit' in merged, 'explicit scenario type dropped by ability merge')

    # --------------------------------------------------------------- config
    def check_config(self):
        from envs.carla_gym.envs.bench2drive.config import (
            Bench2DriveConfig,
            build_task_metas,
        )

        cfg = Bench2DriveConfig.from_dict(
            {
                'carla_map': 'Town12',
                'route_file': 'training',
                'approach_distance': 60,
                'max_route_len': 500,
                'num_zombie_vehicles': [10, 20],
            }
        )
        self.check(cfg.town == 'Town12', 'carla_map should populate town')
        self.check(cfg.route_file == 'training', 'route_file should round-trip')
        self.check(cfg.num_zombie_vehicles == (10.0, 20.0), 'zombie range should be coerced')

        training = self.routes['routes_training.xml']
        metas = build_task_metas(training, cfg, town='Town12')
        self.check(len(metas) > 100, 'training catalog should contain many scenes')
        self.check(
            all(meta['town'] == 'Town12' for meta in metas), 'town filter should apply'
        )
        self.check(
            all(meta['route_file'] == 'routes_training.xml' for meta in metas),
            'task meta should keep the concrete XML file name',
        )

        limited = Bench2DriveConfig.from_dict(
            {'carla_map': 'Town12', 'route_file': 'training', 'max_tasks': 25}
        )
        limited_metas = build_task_metas(training, limited, town='Town12')
        self.check(len(limited_metas) == 25, 'max_tasks should cap the catalogue')

        filtered = Bench2DriveConfig.from_dict(
            {
                'carla_map': 'Town12',
                'route_file': 'training',
                'scenario_abilities': ['Emergency_Brake'],
            }
        )
        filtered_metas = build_task_metas(training, filtered, town='Town12')
        allowed = set(
            type_name
            for type_name in filtered.scenario_type_filter
        )
        self.check(
            all(meta['scenario_type'] in allowed for meta in filtered_metas),
            'ability filter should only keep matching scenario types',
        )

        try:
            Bench2DriveConfig.from_dict({'weather_mode': 'nope'})
        except ValueError:
            self.check(True, '')
        else:
            self.check(False, 'invalid weather_mode should raise')

        # A town without routes must fail loudly instead of training on nothing.
        try:
            build_task_metas(training, cfg, town='Town05')
        except ValueError:
            self.check(True, '')
        else:
            self.check(False, 'empty catalogue should raise ValueError')

    # -------------------------------------------------------------- weather
    def check_weather(self):
        from envs.carla_gym.envs.bench2drive.route_parser import parse_weather_file, WeatherSample
        from envs.carla_gym.envs.bench2drive.weather import interpolate_weather, WeatherTimeline
        import envs.carla_gym.envs.bench2drive.weather as weather_module

        cases = parse_weather_file()
        self.check(len(cases) >= 10, 'weather.xml should contain several cases')
        self.check(
            all(len(samples) >= 1 for samples in cases.values()),
            'every weather case needs at least one sample',
        )

        samples = [
            WeatherSample(0.0, {'cloudiness': 0.0, 'sun_altitude_angle': 20.0}),
            WeatherSample(100.0, {'cloudiness': 100.0, 'sun_altitude_angle': 60.0}),
        ]
        middle = interpolate_weather(samples, 50.0)
        self.check(abs(middle['cloudiness'] - 50.0) < 1e-6, 'weather interpolation midpoint')
        self.check(abs(middle['sun_altitude_angle'] - 40.0) < 1e-6, 'weather interpolation sun')

        same_samples = [
            WeatherSample(0.0, {'cloudiness': 10.0}),
            WeatherSample(100.0, {'cloudiness': 10.0}),
        ]
        changed_samples = [
            WeatherSample(0.0, {'cloudiness': 10.0}),
            WeatherSample(100.0, {'cloudiness': 90.0}),
        ]
        self.check(
            not WeatherTimeline(samples=same_samples).is_dynamic,
            'identical weather samples must not be treated as dynamic',
        )
        self.check(
            WeatherTimeline(samples=changed_samples).is_dynamic,
            'changing weather samples must be treated as dynamic',
        )

        # Negative values must fall back to CARLA defaults, never be applied.
        filled = weather_module.fill_weather_values({'cloudiness': -1.0})
        defaults = weather_module.default_weather_values()
        self.check(
            abs(filled['cloudiness'] - defaults['cloudiness']) < 1e-9,
            'negative weather fields should fall back to defaults',
        )

        val_route = self.routes['bench2drive_0.0.4_val.xml'][0]
        cfg = __import__('envs.carla_gym.envs.bench2drive.config', fromlist=['Bench2DriveConfig']).Bench2DriveConfig(
            town='Town12'
        )
        timeline = weather_module.resolve_weather(val_route, cfg, None)
        self.check(
            timeline.fixed_name is not None,
            'all -1 weather should resolve to a fixed group weather',
        )
        self.check(isinstance(timeline, WeatherTimeline), 'resolve_weather type')

    # ---------------------------------------------------------- route build
    def check_route_builder(self):
        from envs.carla_gym.envs.bench2drive.config import Bench2DriveConfig
        from envs.carla_gym.envs.bench2drive.route_builder import RoutePathBuilder
        from envs.carla_gym.envs.bench2drive.route_parser import Point3, RouteSpec, ScenarioSpec

        cfg = Bench2DriveConfig.from_dict(
            {'approach_distance': 70.0, 'max_route_len': 600.0, 'route_resolution': 2.0}
        )

        # --- dense route ---------------------------------------------------
        points = [Point3(x, 0.0, 0.0) for x in range(0, 201, 2)]
        dense_route = RouteSpec(
            route_id=1,
            town='Town12',
            points=points,
            scenarios=[ScenarioSpec('S', 'ParkingExit', Point3(100.0, 0.0, 0.0))],
        )
        builder = RoutePathBuilder(FakeMap(), resolution=2.0, cache_size=2)
        episode = builder.build(dense_route, dense_route.scenarios[0], cfg)
        self.check(len(episode.transforms) == len(episode.waypoints), 'transform/waypoint lengths')
        self.check(
            abs(episode.trigger_distance - 70.0) < 2.5,
            'dense spawn should be approach_distance before the trigger (got {:.2f})'.format(
                episode.trigger_distance
            ),
        )
        self.check(
            abs(episode.transforms[0].location.x - 30.0) < 2.5,
            'dense spawn x should be 30 m for trigger=100 / approach=70 (got {:.2f})'.format(
                episode.transforms[0].location.x
            ),
        )
        self.check(
            abs(episode.length - 170.0) < 3.0,
            'dense slice should end at route end (got {:.2f})'.format(episode.length),
        )
        self.check(episode.trigger_index > 0, 'trigger index should be inside the window')
        self.check(
            abs(episode.transform_at(episode.length / 2.0).location.x - 115.0) < 30.0,
            'transform_at should interpolate along the window',
        )

        # --- sparse route (training XML style) -----------------------------
        sparse_points = [Point3(0.0, 0.0, 0.0), Point3(300.0, 0.0, 0.0), Point3(600.0, 0.0, 0.0)]
        sparse_route = RouteSpec(
            route_id=2,
            town='Town12',
            points=sparse_points,
            scenarios=[ScenarioSpec('S', 'ParkingExit', Point3(300.0, 0.0, 0.0))],
        )
        builder = RoutePathBuilder(FakeMap(), resolution=2.0, cache_size=2)
        builder._get_planner = lambda: FakePlanner()
        sparse = builder.build(sparse_route, sparse_route.scenarios[0], cfg)
        self.check(sparse.length > 100.0, 'sparse window should have a dense length')
        self.check(
            abs(sparse.transforms[0].location.x - 230.0) < 3.0,
            'sparse spawn should be approach_distance before the trigger (got {:.2f})'.format(
                sparse.transforms[0].location.x
            ),
        )
        self.check(
            abs(sparse.trigger_distance - 70.0) < 3.0,
            'sparse trigger distance should be approach_distance (got {:.2f})'.format(
                sparse.trigger_distance
            ),
        )
        self.check(
            abs(sparse.length - 370.0) < 5.0,
            'sparse slice should stop at the route end (got {:.2f})'.format(sparse.length),
        )

        self.check(all(hasattr(option, 'value') for _, option in sparse.route_plan()),
                   'route commands must be RoadOption values')
        self.check(abs(sparse.transform_at(1.0).location.x - 231.0) < 1e-6,
                   'transform_at must interpolate within the correct segment')

        broken = RoutePathBuilder(FakeMap())
        broken._get_planner = lambda: types.SimpleNamespace(trace_route=lambda *args: [])
        try:
            broken.build(sparse_route, sparse_route.scenarios[0], cfg)
        except ValueError:
            self.check(True, '')
        else:
            self.check(False, 'empty planner trace must fail, not use a straight fallback')

        broken = RoutePathBuilder(FakeMap())
        broken._get_planner = lambda: types.SimpleNamespace(
            trace_route=lambda *args: [(FakeWaypoint(FakeTransform()), -1)])
        try:
            broken.build(sparse_route, sparse_route.scenarios[0], cfg)
        except ValueError:
            self.check(True, '')
        else:
            self.check(False, 'non-enum route command must fail')

        distant = ScenarioSpec('far', 'ParkingExit', Point3(300.0, 100.0, 0.0))
        broken = RoutePathBuilder(FakeMap())
        broken._get_planner = lambda: FakePlanner()
        try:
            broken.build(sparse_route, distant, cfg)
        except ValueError:
            self.check(True, '')
        else:
            self.check(False, 'trigger far from the road must fail')

        short_cfg = Bench2DriveConfig.from_dict({
            'spawn_mode': 'start', 'max_route_len': 100.0,
        })
        broken = RoutePathBuilder(FakeMap())
        broken._get_planner = lambda: FakePlanner()
        try:
            broken.build(sparse_route, sparse_route.scenarios[0], short_cfg)
        except ValueError:
            self.check(True, '')
        else:
            self.check(False, 'trigger outside the route window must fail')

    # ---------------------------------------------------------- scene build
    def check_scene_builder(self):
        from envs.carla_gym.envs.bench2drive.config import Bench2DriveConfig
        from envs.carla_gym.envs.bench2drive.route_parser import Point3, ScenarioSpec
        from envs.carla_gym.envs.bench2drive.scene_builder import SceneBuilder
        from envs.carla_gym.envs.bench2drive.route_parser import RouteSpec

        cfg = Bench2DriveConfig.from_dict(
            {'scenario_actors': 'all', 'scene_distance_cap': 90.0, 'approach_distance': 70.0}
        )
        points = [Point3(x, 0.0, 0.0) for x in range(0, 301, 2)]
        dense_route = RouteSpec(
            route_id=3,
            town='Town12',
            points=points,
            scenarios=[],
        )
        builder = __import__(
            'envs.carla_gym.envs.bench2drive.route_builder', fromlist=['RoutePathBuilder']
        ).RoutePathBuilder(FakeMap(), resolution=2.0)
        episode = builder.build(
            dense_route, ScenarioSpec('S', 'Placeholder', Point3(100.0, 0.0, 0.0)), cfg
        )
        scene_builder = SceneBuilder(FakeMap())

        obstacle = scene_builder.build(
            episode,
            ScenarioSpec(
                'S', 'ParkedObstacle', Point3(100.0, 0.0, 0.0),
                parameters={'distance': {'value': '20'}, 'direction': {'value': 'right'}},
            ),
            cfg,
        )
        self.check(len(obstacle) == 1, 'ParkedObstacle should produce one static actor')
        self.check(obstacle and obstacle[0].kind == 'vehicle_static', 'ParkedObstacle kind')
        self.check(obstacle and obstacle[0].behavior == 'static', 'ParkedObstacle behaviour')

        two_ways = scene_builder.build(
            episode,
            ScenarioSpec('S', 'AccidentTwoWays', Point3(100.0, 0.0, 0.0)),
            cfg,
        )
        self.check(len(two_ways) == 2, 'AccidentTwoWays should produce two actors')

        crossing = scene_builder.build(
            episode,
            ScenarioSpec('S', 'PedestrianCrossing', Point3(100.0, 0.0, 0.0)),
            cfg,
        )
        self.check(
            len(crossing) == 1 and crossing[0].kind == 'walker',
            'PedestrianCrossing should produce one walker',
        )
        self.check(
            crossing and crossing[0].activation_distance > 0,
            'crossing walker should activate near the ego',
        )

        cut_in = scene_builder.build(
            episode,
            ScenarioSpec('S', 'StaticCutIn', Point3(100.0, 0.0, 0.0)),
            cfg,
        )
        self.check(
            len(cut_in) == 1 and cut_in[0].kind == 'vehicle_route',
            'StaticCutIn should produce a route-following vehicle',
        )
        self.check(cut_in and len(cut_in[0].route) >= 2, 'cut-in needs a route')

        oncoming = scene_builder.build(
            episode,
            ScenarioSpec('S', 'OppositeVehicleTakingPriority', Point3(100.0, 0.0, 0.0)),
            cfg,
        )
        self.check(
            len(oncoming) == 1 and oncoming[0].kind == 'vehicle_route',
            'oncoming scenario should produce a route-following vehicle',
        )

        none_specs = scene_builder.build(
            episode,
            ScenarioSpec('S', 'VanillaSignalizedTurnEncounterGreenLight', Point3(100.0, 0.0, 0.0)),
            cfg,
        )
        self.check(not none_specs, 'route-only scenario should not spawn actors')

        off_cfg = Bench2DriveConfig.from_dict({'scenario_actors': 'off'})
        self.check(
            not scene_builder.build(
                episode,
                ScenarioSpec('S', 'ParkedObstacle', Point3(100.0, 0.0, 0.0)),
                off_cfg,
            ),
            'scenario_actors=off should disable scene actors',
        )

        static_cfg = Bench2DriveConfig.from_dict({'scenario_actors': 'static'})
        self.check(
            len(scene_builder.build(
                episode,
                ScenarioSpec('S', 'ParkedObstacle', Point3(100.0, 0.0, 0.0)),
                static_cfg,
            )) == 1,
            'scenario_actors=static should keep static obstacles',
        )
        self.check(
            not scene_builder.build(
                episode,
                ScenarioSpec('S', 'PedestrianCrossing', Point3(100.0, 0.0, 0.0)),
                static_cfg,
            ),
            'scenario_actors=static should drop crossing actors',
        )

        # Every catalogued type must generate valid specs with plausible params.
        from envs.carla_gym.envs.bench2drive import catalog

        ego_location = episode.transforms[0].location
        for scenario_type in sorted(catalog.SCENARIO_FAMILIES):
            scenario = ScenarioSpec(
                scenario_type,
                scenario_type,
                Point3(100.0, 0.0, 0.0),
                parameters={
                    'distance': {'value': '30'},
                    'direction': {'value': 'right'},
                    'speed': {'value': '5'},
                    'flow_speed': {'value': '8'},
                },
            )
            specs = scene_builder.build(episode, scenario, cfg)
            for spec in specs:
                self.check(
                    spec.is_valid(),
                    '{}: invalid actor spec {}'.format(scenario_type, spec.actor_id),
                )
                self.check(
                    spec.spawn.location.distance(ego_location) > 4.0,
                    '{}: actor spawned on top of the ego'.format(scenario_type),
                )

    # -------------------------------------------------------------- compile
    def check_compilation(self):
        files = [
            'dreamer.py',
            'envs/carla_gym/envs/bench2drive/__init__.py',
            'envs/carla_gym/envs/bench2drive/route_parser.py',
            'envs/carla_gym/envs/bench2drive/catalog.py',
            'envs/carla_gym/envs/bench2drive/config.py',
            'envs/carla_gym/envs/bench2drive/route_builder.py',
            'envs/carla_gym/envs/bench2drive/scene_builder.py',
            'envs/carla_gym/envs/bench2drive/scene_actors.py',
            'envs/carla_gym/envs/bench2drive/weather.py',
            'envs/carla_gym/__init__.py',
            'envs/carla_gym/envs/__init__.py',
            'envs/carla_gym/envs/suites/bench2drive_env.py',
            'envs/carla_gym/carla_multi_agent_env.py',
            'envs/carla_gym/core/task_actor/ego_vehicle/ego_vehicle_handler.py',
            'envs/carla_gym/core/task_actor/common/task_vehicle.py',
        ]
        for relative in files:
            path = os.path.join(self.root, relative)
            if not os.path.isfile(path):
                self.check(False, 'missing file {}'.format(relative))
                continue
            try:
                with open(path, 'r', encoding='utf-8') as handle:
                    source = handle.read()
                # compile() instead of py_compile: no __pycache__ writes, which
                # keeps the check usable inside a read-only sandbox.
                compile(source, path, 'exec')
                self.check(True, '')
            except SyntaxError as exc:
                self.check(False, 'syntax error in {}: {}'.format(relative, exc))

    # --------------------------------------------------------------- env wire
    def check_env_smoke(self):
        """Load ``bench2drive_env`` with a stub base env and run one episode."""
        import importlib.util

        package = types.ModuleType('envs.carla_gym')
        package.__path__ = [os.path.join(self.root, 'envs', 'carla_gym')]
        sys.modules['envs.carla_gym'] = package
        base_module = types.ModuleType('envs.carla_gym.carla_multi_agent_env')
        base_module.CarlaMultiAgentEnv = FakeBaseEnv
        sys.modules['envs.carla_gym.carla_multi_agent_env'] = base_module

        path = os.path.join(
            self.root, 'envs', 'carla_gym', 'envs', 'suites', 'bench2drive_env.py'
        )
        spec = importlib.util.spec_from_file_location('b2d_env_smoke', path)
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
            self.check(True, '')
        except Exception as exc:  # pragma: no cover - import failure
            self.check(False, 'could not import bench2drive_env: {}'.format(exc))
            return

        try:
            env = module.Bench2DriveEnv(
                carla_map='Town12',
                host='localhost',
                port=30020,
                seed=7,
                no_rendering=True,
                obs_configs={'hero': {}},
                reward_configs={'hero': {}},
                terminal_configs={'hero': {}},
                route_file='val',
                scenario_actors='all',
                weather_mode='group',
                weather_group='eval',
            )
        except Exception as exc:  # pragma: no cover - constructor failure
            self.check(False, 'Bench2DriveEnv constructor failed: {}'.format(exc))
            return

        self.check(len(env._all_tasks) > 0, 'env task catalogue should not be empty')
        self.check(env.num_tasks == len(env._all_tasks), 'num_tasks should match catalogue')

        env.clean()
        try:
            env._prepare_episode()
        except Exception as exc:  # pragma: no cover - episode build failure
            self.check(False, '_prepare_episode failed: {}'.format(exc))
            return

        task = env._task
        routes = task['ego_vehicles']['routes']['hero']
        plan = task['route_plans']['hero']
        self.check(len(routes) >= 2, 'episode ego route should have >=2 poses')
        self.check(len(plan) == len(routes), 'route plan should match ego route length')
        self.check(task['spawn_index'] == 0, 'Bench2Drive spawn_index should be 0')
        self.check(task['align_spawn_to_road'] is True, 'spawn should align to the road')
        self.check(task['ego_vehicles']['endless']['hero'] is False, 'route must be finite')
        self.check(task['scenario_actors'] == {}, 'legacy scenario actor slot stays empty')
        self.check(env._weather is not None, 'weather resolved')
        self.check(env._world.weather is not None, 'weather should be applied to the world')

        env._spawn_scene_actors([routes[0].location])
        self.check(
            len(env._pending_actor_specs) > 0,
            'first val Town12 scenario should produce scene actors',
        )
        self.check(
            len(env._world.actors) == len(env._pending_actor_specs) or
            len(env._world.actors) > 0,
            'scene actors should be spawned',
        )
        try:
            env._tick_scene_actors()
        except Exception as exc:  # pragma: no cover - actor tick failure
            self.check(False, 'scene actor tick failed: {}'.format(exc))
        env.clean()
        self.check(
            all(actor.destroyed for actor in env._world.actors),
            'scene actors should be destroyed by clean()',
        )

        from envs.carla_gym.envs.bench2drive.scene_actors import SceneActorManager
        from envs.carla_gym.envs.bench2drive.scene_builder import ActorSpec

        class PartialSpawnWorld(FakeWorld):
            def try_spawn_actor(self, blueprint, transform):
                if self.actors:
                    return None
                return super().try_spawn_actor(blueprint, transform)

        failure_world = PartialSpawnWorld()
        failure_manager = SceneActorManager(failure_world, object(), env._ev_handler.ego_vehicles['hero'].vehicle)
        spec = ActorSpec('test_obstacle', 'vehicle_static', 'vehicle.*',
                         FakeTransform(FakeLocation(100.0, 0.0, 0.0)))
        try:
            failure_manager.spawn([spec, spec])
        except RuntimeError:
            self.check(True, '')
        else:
            self.check(False, 'partial scene actor spawn must raise')
        self.check(len(failure_world.actors) == 1 and failure_world.actors[0].destroyed,
                   'partial scene actor spawn must clean previously spawned actors')

        # scenario_actors=off must keep the road/weather but drop the actors.
        off_env = module.Bench2DriveEnv(
            carla_map='Town12', host='localhost', port=30021, seed=7, no_rendering=True,
            obs_configs={'hero': {}}, reward_configs={'hero': {}}, terminal_configs={'hero': {}},
            route_file='val', scenario_actors='off', weather_mode='group',
        )
        off_env.clean()
        off_env._prepare_episode()
        self.check(
            not off_env._pending_actor_specs,
            'scenario_actors=off should not build actor specs',
        )

        # Exercise suite wiring with a synthetic sparse road and fake planner.
        # This is not evidence that the real XML traces on a CARLA road graph.
        sparse_env = module.Bench2DriveEnv(
            carla_map='Town12', host='localhost', port=30022, seed=7, no_rendering=True,
            obs_configs={'hero': {}}, reward_configs={'hero': {}}, terminal_configs={'hero': {}},
            route_file='training', max_tasks=5, scenario_actors='static',
            approach_distance=60.0, max_route_len=600.0, weather_mode='group',
        )
        sparse_env.clean()
        from envs.carla_gym.envs.bench2drive.route_parser import Point3, RouteSpec, ScenarioSpec
        scenario = ScenarioSpec('synthetic', 'ParkingExit', Point3(300.0, 0.0, 0.0))
        route = RouteSpec(route_id=999, town='Town12', source='synthetic.xml',
                          points=[Point3(0.0, 0.0, 0.0), Point3(300.0, 0.0, 0.0),
                                  Point3(600.0, 0.0, 0.0)], scenarios=[scenario])
        sparse_env._routes = {(route.source, route.route_id): route}
        sparse_env._task = {'route_file': route.source, 'route_id': route.route_id,
                            'scenario_index': 0, 'scenario_type': scenario.type}
        sparse_env._get_path_builder()._get_planner = lambda: FakePlanner()
        sparse_env._prepare_episode()
        sparse_routes = sparse_env._task['ego_vehicles']['routes']['hero']
        self.check(
            len(sparse_routes) >= 2,
            'sparse training route should produce an ego route',
        )
        self.check(
            sparse_env._episode.length <= 605.0,
            'sparse training episode should respect max_route_len (got {:.1f})'.format(
                sparse_env._episode.length
            ),
        )
        self.check(
            sparse_env._episode.trigger_distance <= 65.0,
            'sparse training spawn should be near approach_distance before the trigger',
        )

        files = [
            'dreamer.py',
            'envs/carla_gym/envs/bench2drive/__init__.py',
            'envs/carla_gym/envs/bench2drive/route_parser.py',
            'envs/carla_gym/envs/bench2drive/catalog.py',
            'envs/carla_gym/envs/bench2drive/config.py',
            'envs/carla_gym/envs/bench2drive/route_builder.py',
            'envs/carla_gym/envs/bench2drive/scene_builder.py',
            'envs/carla_gym/envs/bench2drive/scene_actors.py',
            'envs/carla_gym/envs/bench2drive/weather.py',
            'envs/carla_gym/__init__.py',
            'envs/carla_gym/envs/__init__.py',
            'envs/carla_gym/envs/suites/bench2drive_env.py',
            'envs/carla_gym/carla_multi_agent_env.py',
            'envs/carla_gym/core/task_actor/ego_vehicle/ego_vehicle_handler.py',
            'envs/carla_gym/core/task_actor/common/task_vehicle.py',
        ]
        for relative in files:
            path = os.path.join(self.root, relative)
            if not os.path.isfile(path):
                self.check(False, 'missing file {}'.format(relative))
                continue
            try:
                with open(path, 'r', encoding='utf-8') as handle:
                    source = handle.read()
                # compile() instead of py_compile: no __pycache__ writes, which
                # keeps the check usable inside a read-only sandbox.
                compile(source, path, 'exec')
                self.check(True, '')
            except SyntaxError as exc:
                self.check(False, 'syntax error in {}: {}'.format(relative, exc))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default=REPO_ROOT)
    parser.add_argument('--summary', action='store_true', help='print town/scenario summaries')
    args = parser.parse_args()

    install_fake_carla()
    package = types.ModuleType('envs.carla_gym')
    package.__path__ = [os.path.join(os.path.abspath(args.root), 'envs', 'carla_gym')]
    sys.modules['envs.carla_gym'] = package
    env_package = types.ModuleType('envs.carla_gym.envs')
    env_package.__path__ = [os.path.join(package.__path__[0], 'envs')]
    sys.modules['envs.carla_gym.envs'] = env_package
    checker = Checker(args.root, summary=args.summary)

    for name in (
        'check_compilation',
        'check_data',
        'check_catalog',
        'check_config',
        'check_weather',
        'check_route_builder',
        'check_scene_builder',
        'check_env_smoke',
    ):
        print('== {} =='.format(name))
        getattr(checker, name)()

    print('\n{} checks, {} failures'.format(checker.checks, len(checker.failures)))
    if checker.failures:
        for failure in checker.failures:
            print(' - {}'.format(failure))
        return 1
    print('Bench2Drive integration checks passed.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
