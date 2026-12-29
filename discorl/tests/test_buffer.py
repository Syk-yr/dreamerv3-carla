"""Fast invariants for the refresh protocol. No CARLA or GPU needed."""
from itertools import chain
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from discorl.buffer import assign_routes, partition_buffer, route_key, validation_folds
from discorl.collect_buffer import check_destination
from discorl.meta_train import trust_penalty


class BufferTest(unittest.TestCase):
    def test_disjoint_and_frozen_refresh(self):
        pool = {(town, i): f"family{i % 7}" for town in ("Town12", "Town15") for i in range(40)}
        first = assign_routes(pool, 1002)
        self.assertEqual(list(map(len, first.values())), [44, 20, 16])
        self.assertEqual(first, assign_routes(dict(reversed(list(pool.items()))), 1002))
        previous = json.loads(json.dumps({"routes": first}))
        pool.update({("Town12", i): f"family{i % 7}" for i in range(40, 80)})
        second = assign_routes(pool, 1002, previous=previous)
        self.assertEqual(list(map(len, second.values())), [66, 30, 24])
        self.assertEqual(set(chain.from_iterable(second.values())), set(pool))
        for name in first:
            self.assertTrue(set(first[name]) <= set(second[name]))
        previous["routes"]["query"].append(first["val"][0])
        with self.assertRaises(ValueError):
            assign_routes(pool, 1002, previous=previous)

    def test_validation_never_queries_adaptation_route(self):
        episodes = [SimpleNamespace(stats=dict(town="A", route=i)) for i in range(16)] * 2
        folds = list(validation_folds(episodes, seed=312))
        self.assertEqual(folds, list(validation_folds(episodes, seed=312)))
        seen = []
        for supports, queries in folds:
            adaptations = {route_key(e.stats) for e in supports}
            self.assertEqual(len(adaptations), 2)
            self.assertFalse(any(route_key(e.stats) in adaptations for e in chain.from_iterable(queries)))
            seen.extend([route_key(group[0].stats) for group in queries])
        self.assertEqual(sorted(seen), [("A", i) for i in range(16)])

    def test_duplicate_routes_stay_together_and_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            contract = dict(native_modes=20)
            provenance = dict(contract=contract, town="A", weights_sha256="first")
            check_destination(folder, "A", provenance)
            check_destination(folder, "A", provenance)
            with self.assertRaises(ValueError):
                check_destination(folder, "A", dict(provenance, weights_sha256="second"))
            files = []
            for i in range(21):
                files.append(folder / f"ep_A_{i:04d}.pt")
                raw = dict(stats=dict(town="A", route=i % 20, decisions=4),
                           source=dict(provenance, ordinal=i), cf_scores=torch.zeros(4, 20))
                torch.save(raw, files[-1])
            sets, _ = partition_buffer(files, contract, 1, .20)
            self.assertTrue(any(files[0] in ids and files[-1] in ids for ids in sets.values()))
            with self.assertRaises(ValueError):
                partition_buffer(files, {"native_modes": 23}, 1, .20)
            raw["source"]["weights_sha256"] = "second"
            torch.save(raw, files[-1])
            with self.assertRaises(ValueError):
                partition_buffer(files, contract, 1, .20)

    def test_penalty_anchors_only_the_current_rule(self):
        param = torch.tensor([1., -1.], requires_grad=True)
        origin = param.detach().clone()
        with torch.no_grad():
            param[0] -= .5
        penalty = trust_penalty([param], [origin], .001)
        penalty.backward()
        self.assertAlmostEqual(penalty.item(), .00025)
        torch.testing.assert_close(param.grad, torch.tensor([-.001, 0.]))
        self.assertIsNone(origin.grad)
