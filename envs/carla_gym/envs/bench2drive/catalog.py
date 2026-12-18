"""Static catalogue of Bench2Drive scenarios, abilities and weather groups.

The ability grouping follows ``Bench2Drive/tools/ability_benchmark.py``.  The
families below group the 46 scenario types that appear in the 0.0.4 route XML
files into the interaction pattern that HR's approximate scene generator can
reproduce without the full py_trees scenario runner.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Tuple

#: ability -> scenario types (from Bench2Drive/tools/ability_benchmark.py)
ABILITY_SCENARIOS: Dict[str, Tuple[str, ...]] = {
    'Overtaking': (
        'Accident',
        'AccidentTwoWays',
        'ConstructionObstacle',
        'ConstructionObstacleTwoWays',
        'HazardAtSideLane',
        'HazardAtSideLaneTwoWays',
        'ParkedObstacle',
        'ParkedObstacleTwoWays',
        'VehicleOpensDoorTwoWays',
    ),
    'Merging': (
        'CrossingBicycleFlow',
        'EnterActorFlow',
        'HighwayExit',
        'InterurbanActorFlow',
        'HighwayCutIn',
        'InterurbanAdvancedActorFlow',
        'MergerIntoSlowTraffic',
        'MergerIntoSlowTrafficV2',
        'NonSignalizedJunctionLeftTurn',
        'NonSignalizedJunctionRightTurn',
        'NonSignalizedJunctionLeftTurnEnterFlow',
        'ParkingExit',
        'SequentialLaneChange',
        'SignalizedJunctionLeftTurn',
        'SignalizedJunctionRightTurn',
        'SignalizedJunctionLeftTurnEnterFlow',
    ),
    'Emergency_Brake': (
        'BlockedIntersection',
        'DynamicObjectCrossing',
        'HardBreakRoute',
        'OppositeVehicleTakingPriority',
        'OppositeVehicleRunningRedLight',
        'ParkingCutIn',
        'PedestrianCrossing',
        'ParkingCrossingPedestrian',
        'StaticCutIn',
        'VehicleTurningRoute',
        'VehicleTurningRoutePedestrian',
        'ControlLoss',
    ),
    'Give_Way': (
        'InvadingTurn',
        'YieldToEmergencyVehicle',
    ),
    'Traffic_Signs': (
        'BlockedIntersection',
        'OppositeVehicleTakingPriority',
        'OppositeVehicleRunningRedLight',
        'PedestrianCrossing',
        'VehicleTurningRoute',
        'VehicleTurningRoutePedestrian',
        'EnterActorFlow',
        'CrossingBicycleFlow',
        'NonSignalizedJunctionLeftTurn',
        'NonSignalizedJunctionRightTurn',
        'NonSignalizedJunctionLeftTurnEnterFlow',
        'SignalizedJunctionLeftTurn',
        'SignalizedJunctionRightTurn',
        'SignalizedJunctionLeftTurnEnterFlow',
        'T_Junction',
        'VanillaNonSignalizedTurn',
        'VanillaSignalizedTurnEncounterGreenLight',
        'VanillaSignalizedTurnEncounterRedLight',
        'VanillaNonSignalizedTurnEncounterStopsign',
    ),
}

#: scenario type -> abilities it contributes to (reverse index, de-duplicated)
SCENARIO_ABILITIES: Dict[str, Tuple[str, ...]] = {}
for _ability, _scenarios in ABILITY_SCENARIOS.items():
    for _scenario in _scenarios:
        SCENARIO_ABILITIES.setdefault(_scenario, ())
        if _ability not in SCENARIO_ABILITIES[_scenario]:
            SCENARIO_ABILITIES[_scenario] += (_ability,)
del _ability, _scenarios, _scenario

#: Interaction pattern used by the approximate scene generator.
#:
#: * ``route_obstacle``: stationary vehicle(s) on the ego lane / opposite lane;
#: * ``slow_lead``:          lead vehicle in the ego lane (optionally braking);
#: * ``cut_in``:             vehicle merging from an adjacent lane / parking;
#: * ``crossing``:           pedestrian / cyclist crossing the ego lane;
#: * ``flow``:               traffic joining from the junction / motorway;
#: * ``oncoming``:           vehicle approaching on the opposite lane;
#: * ``none``:               route-only scene (traffic lights, stop signs, ...).
SCENARIO_FAMILIES: Dict[str, str] = {
    # route obstacles
    'Accident': 'route_obstacle',
    'AccidentTwoWays': 'route_obstacle',
    'ConstructionObstacle': 'route_obstacle',
    'ConstructionObstacleTwoWays': 'route_obstacle',
    'ParkedObstacle': 'route_obstacle',
    'ParkedObstacleTwoWays': 'route_obstacle',
    'HazardAtSideLane': 'route_obstacle',
    'HazardAtSideLaneTwoWays': 'route_obstacle',
    'VehicleOpensDoorTwoWays': 'route_obstacle',
    'BlockedIntersection': 'route_obstacle',
    # slow lead traffic
    'HardBreakRoute': 'slow_lead',
    'MergerIntoSlowTraffic': 'slow_lead',
    'MergerIntoSlowTrafficV2': 'slow_lead',
    # cut-in / merging
    'StaticCutIn': 'cut_in',
    'ParkingCutIn': 'cut_in',
    'ParkingExit': 'cut_in',
    'HighwayCutIn': 'cut_in',
    'SequentialLaneChange': 'cut_in',
    # crossing actors
    'DynamicObjectCrossing': 'crossing',
    'ParkingCrossingPedestrian': 'crossing',
    'PedestrianCrossing': 'crossing',
    'VehicleTurningRoutePedestrian': 'crossing',
    'CrossingBicycleFlow': 'crossing',
    # junction / motorway flows
    'EnterActorFlow': 'flow',
    'EnterActorFlowV2': 'flow',
    'InterurbanActorFlow': 'flow',
    'InterurbanAdvancedActorFlow': 'flow',
    'HighwayExit': 'flow',
    'SignalizedJunctionLeftTurn': 'flow',
    'SignalizedJunctionRightTurn': 'flow',
    'NonSignalizedJunctionLeftTurn': 'flow',
    'NonSignalizedJunctionRightTurn': 'flow',
    'SignalizedJunctionLeftTurnEnterFlow': 'flow',
    'NonSignalizedJunctionLeftTurnEnterFlow': 'flow',
    'VehicleTurningRoute': 'flow',
    # oncoming traffic
    'OppositeVehicleTakingPriority': 'oncoming',
    'OppositeVehicleRunningRedLight': 'oncoming',
    'InvadingTurn': 'oncoming',
    # route-only scenes
    'LaneFollow': 'none',
    'VanillaTurn': 'none',
    'T_Junction': 'none',
    'PriorityAtJunction': 'none',
    'VanillaNonSignalizedTurn': 'none',
    'VanillaNonSignalizedTurnEncounterStopsign': 'none',
    'VanillaSignalizedTurnEncounterGreenLight': 'none',
    'VanillaSignalizedTurnEncounterRedLight': 'none',
    'ControlLoss': 'none',
    # The emergency vehicle starts behind the ego in Bench2Drive; HR's episode
    # starts at the route window, so spawning it would put it in the wrong place.
    'YieldToEmergencyVehicle': 'none',
}

#: Weather presets, kept consistent with ``EndlessEnv`` / ``LeaderboardEnv``.
WEATHER_GROUPS: Dict[str, Tuple[str, ...]] = {
    'train': ('ClearNoon', 'WetNoon', 'HardRainNoon', 'ClearSunset'),
    'new': ('SoftRainSunset', 'WetSunset'),
    'all': (
        'Default',
        'ClearNoon',
        'CloudyNoon',
        'WetNoon',
        'WetCloudyNoon',
        'SoftRainNoon',
        'MidRainyNoon',
        'HardRainNoon',
        'ClearSunset',
        'CloudySunset',
        'WetSunset',
        'WetCloudySunset',
        'SoftRainSunset',
        'MidRainSunset',
        'HardRainSunset',
    ),
    'simple': ('ClearNoon',),
    'eval': ('ClearNoon', 'ClearSunset'),
}


def scenario_family(scenario_type: str) -> str:
    """Return the approximate-scene family of ``scenario_type``."""
    if scenario_type not in SCENARIO_FAMILIES:
        raise ValueError('Unknown Bench2Drive scenario type {!r}'.format(scenario_type))
    return SCENARIO_FAMILIES[scenario_type]


def abilities_of(scenario_type: str) -> Tuple[str, ...]:
    return SCENARIO_ABILITIES.get(scenario_type, ())


def expand_scenario_types(
    scenario_types: Optional[Iterable[str]] = None,
    abilities: Optional[Iterable[str]] = None,
) -> List[str]:
    """Merge explicit ``scenario_types`` with the ones selected by ``abilities``.

    An empty result means "no filter", i.e. every scenario of the route files is
    eligible.  Unknown ability names raise a ``ValueError`` because they would
    silently select nothing.
    """
    selected: List[str] = []

    for scenario_type in scenario_types or ():
        scenario_type = str(scenario_type).strip()
        if scenario_type and scenario_type not in selected:
            selected.append(scenario_type)

    for ability in abilities or ():
        ability = str(ability).strip()
        if not ability:
            continue
        if ability not in ABILITY_SCENARIOS:
            raise ValueError(
                'Unknown Bench2Drive ability {!r}; available: {}'.format(
                    ability, ', '.join(sorted(ABILITY_SCENARIOS))
                )
            )
        for scenario_type in ABILITY_SCENARIOS[ability]:
            if scenario_type not in selected:
                selected.append(scenario_type)

    return selected
