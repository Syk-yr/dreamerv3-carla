"""Offline spawn retry/rollback checks; no CARLA server required."""
import ast
import math
import random
from pathlib import Path
from types import SimpleNamespace
from typing import List, Sequence
import unittest


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'envs/carla_gym/envs/bench2drive/scene_actors.py'


class Location:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z

    def distance(self, other):
        return math.sqrt((self.x-other.x)**2 + (self.y-other.y)**2 + (self.z-other.z)**2)


class Transform:
    def __init__(self, location, rotation):
        self.location, self.rotation = location, rotation


class FakeActor:
    def __init__(self):
        self.destroyed = False

    def destroy(self):
        self.destroyed = True


class FakeWrapper:
    def __init__(self, spec, actor, ego, *args):
        self.actor = actor

    def clean(self):
        self.actor.destroy()


class World:
    def __init__(self, decide):
        self.calls = []
        self.decide = decide

    def try_spawn_actor(self, blueprint, transform):
        pos = transform.location
        self.calls.append((pos.x, pos.y, pos.z))
        return self.decide(pos, len(self.calls))

    def get_map(self):
        return None


def make_spec(actor_id='car', kind='vehicle_static', x=0.0, yaw=0.0):
    return SimpleNamespace(actor_id=actor_id, kind=kind, model='vehicle.*',
                           behavior='static' if kind == 'vehicle_static' else 'follow',
                           spawn=Transform(Location(x, 0, 0), SimpleNamespace(yaw=yaw)))


tree = ast.parse(SOURCE.read_text(encoding='utf-8'))
tree.body = [node for node in tree.body if isinstance(node, ast.ClassDef)
             and node.name in ('SceneActorSpawnError', 'SceneActorManager')]
ns = dict(carla=SimpleNamespace(World=object, Client=object, Vehicle=object,
                                Location=Location, Transform=Transform),
          math=math, random=random, List=List, Sequence=Sequence, ActorSpec=object,
          KIND_WALKER='walker', KIND_VEHICLE_STATIC='vehicle_static',
          BEHAVIOR_STATIC='static', _VehicleActor=FakeWrapper, _WalkerActor=FakeWrapper)
exec(compile(tree, str(SOURCE), 'exec'), ns)
Manager, SpawnError = ns['SceneActorManager'], ns['SceneActorSpawnError']


class SpawnTests(unittest.TestCase):
    def manager(self, world, ego=None):
        manager = Manager(world, object(), ego)
        manager._blueprint = lambda spec: SimpleNamespace(id='vehicle.compact')
        return manager

    def test_static_retries_shift_without_mutating_spec(self):
        world = World(lambda pos, count: FakeActor() if count == 3 else None)
        manager = self.manager(world)
        spec = make_spec(yaw=90.0)
        self.assertEqual(manager.spawn([spec]), 1)
        self.assertEqual(len(world.calls), 3)
        self.assertAlmostEqual(world.calls[2][0], 0.0)
        self.assertAlmostEqual(world.calls[2][1], 2.0)
        self.assertEqual(spec.spawn.location.distance(Location()), 0.0)

    def test_exhaustion_reports_actor_and_rolls_back(self):
        first = FakeActor()
        world = World(lambda pos, count: first if count == 1 else None)
        manager = self.manager(world)
        with self.assertRaises(SpawnError) as error:
            manager.spawn([make_spec('first'), make_spec('blocked', x=10)])
        message = str(error.exception)
        self.assertIn('blocked', message)
        self.assertIn('attempts=10', message)
        self.assertIn('vehicle.compact', message)
        self.assertTrue(first.destroyed)
        self.assertEqual(manager.spawned, 0)
        self.assertEqual(len(manager), 0)

    def test_dynamic_vehicle_is_not_shifted(self):
        world = World(lambda pos, count: None)
        with self.assertRaises(SpawnError):
            self.manager(world).spawn([make_spec(kind='vehicle_route')])
        self.assertEqual(world.calls, [(0.0, 0.0, 0.0), (0.0, 0.0, 0.5)])

    def test_near_ego_and_missing_blueprint(self):
        ego = SimpleNamespace(get_location=lambda: Location())
        world = World(lambda pos, count: FakeActor())
        self.assertEqual(self.manager(world, ego).spawn([make_spec()]), 1)
        self.assertEqual(world.calls[0][0], 4.0)
        missing = self.manager(world)
        missing._blueprint = lambda spec: None
        with self.assertRaises(RuntimeError) as error:
            missing.spawn([make_spec('no-blueprint')])
        self.assertNotIsInstance(error.exception, SpawnError)
        self.assertIsInstance(error.exception.__cause__, ValueError)

    def test_rpc_exception_is_not_recoverable_spawn_error(self):
        def fail(pos, count):
            raise RuntimeError('CARLA RPC timeout')
        world = World(fail)
        with self.assertRaises(RuntimeError) as error:
            self.manager(world).spawn([make_spec('rpc')])
        self.assertNotIsInstance(error.exception, SpawnError)
        self.assertEqual(str(error.exception.__cause__), 'CARLA RPC timeout')
        self.assertEqual(len(world.calls), 1)


if __name__ == '__main__':
    unittest.main()
