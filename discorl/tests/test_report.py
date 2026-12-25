"""Prevent pseudoreplication and post-treatment selection in the HR study."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from discorl.checkpoint import digest, write_json
from discorl.panel import arms
from discorl.report import bootstrap, comparisons, groups, read_study, report, specificity
from discorl.study import record_path, save_failure, unavailable


class ReportTests(unittest.TestCase):
    def block(self, i):
        case = dict(road=i // 2, traffic="dense" if i % 2 else "standard",
                    route=100 + i, stage="main", seed=10000 + i,
                    family="flow", scenario="EnterActorFlow")
        rows = {}
        for label in arms([11, 22]):
            # A positive in the first seed and zero in the second, averaged per route.
            comp = .4 + (.2 if label == "s11_meta" else 0.)
            multi = label == "s11_meta" or (label == "repeat" and i == 1)
            stats = dict(case, completion=comp, outcome="off_route", brake_fraction=.05,
                         min_ttc=2., raw_return=33., distance_m=60., bg_vehicles=12,
                         multi_interaction=multi, peak_conflict=2 if multi else 0,
                         spawn_sha256="ok", town="Town13", actual=i, requested=i, actors=1,
                         actors_expected=1, ticks=10, start_frame=1, end_frame=11,
                         sampled_xy_noise=0., reward_terms={})
            stats.pop("road")
            stats.pop("stage")
            rows[label] = dict(ix=i, case=case, label=label, stats=stats, seconds=1.,
                               shadow={"base": {"switch": 0.}} if label == "base" else None)
        return case, rows

    def test_select_on_independent_repeat(self):
        self.assertNotIn("multi", groups(self.block(0)))
        self.assertIn("dense_multi", groups(self.block(1)))
        self.assertIn("two_conflicts", groups(self.block(1)))
        scores, effects = comparisons([self.block(1)], [11, 22], "multi", "main", samples=50)
        self.assertNotIn("repeat", [x["model"] for x in scores])
        self.assertTrue(all(x["lower"] is None and x["upper"] is None for x in effects))

    def test_cluster_paired_difference(self):
        weights = bootstrap([0, 0, 1, 2], 100)
        np.testing.assert_allclose(weights[:, 0], weights[:, 1])
        np.testing.assert_allclose(weights.sum(1), 1.)
        blocks = [self.block(i) for i in range(4)]
        _, effects = comparisons(blocks, [11, 22], "all", "main", 100)
        delta = {e["seed"]: e for e in effects if e["model"] == "meta" and
                 e["reference"] == "base" and e["metric"] == "completion_pct"}
        self.assertEqual(delta["mean"]["n"], 4)
        self.assertEqual(delta["mean"]["roads"], 2)
        self.assertAlmostEqual(delta["11"]["delta"], 20.)
        self.assertAlmostEqual(delta["22"]["delta"], 0.)
        self.assertAlmostEqual(delta["mean"]["delta"], 10.)
        self.assertTrue(delta["mean"]["degenerate"])

    def test_differential_improvement_conditions_on_repeat_only(self):
        blocks = [self.block(i) for i in range(8)]
        for case, rows in blocks:
            if case["traffic"] == "dense":
                rows["s22_meta"]["stats"]["completion"] += .2
        out = specificity(blocks, [11, 22], "main", samples=256)
        effects = {r["panel"]: r for r in out if r["reference"] == "base"
                   and r["metric"] == "completion_pct"}
        self.assertAlmostEqual(effects["dense"]["delta"], 20.)
        self.assertAlmostEqual(effects["dense"]["delta_other"], 10.)
        self.assertAlmostEqual(effects["dense"]["difference"], 10.)
        self.assertEqual(effects["multi"]["n"], 1)
        self.assertIsNone(effects["multi"]["lower"])
        blocks[3][1]["repeat"]["stats"]["multi_interaction"] = True
        mixed = specificity(blocks, [11, 22], "main", samples=256)
        summary = next(r for r in mixed if r["panel"] == "multi" and r["reference"] == "base"
                       and r["metric"] == "completion_pct")
        self.assertGreater(summary["valid_draws"], 0)
        self.assertIsNotNone(summary["lower"])
        self.assertLessEqual(summary["lower"], summary["difference"])
        self.assertGreaterEqual(summary["upper"], summary["difference"])

    def test_only_confirmed_spawn_failure_can_remove_a_case(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            case, _ = self.block(0)
            panel = dict(cases=[case])
            event = dict(unavailable="SceneActorSpawnError failed", route=case["route"], seed=case["seed"])
            with self.assertRaisesRegex(ValueError, "requested route"):
                save_failure(root, "run", 0, case, "base", dict(event, route=-1))
            with self.assertRaisesRegex(ValueError, "Only exhausted"):
                save_failure(root, "run", 0, case, "base", dict(event, unavailable="ValueError invalid"))
            marker = save_failure(root, "run", 0, case, "base", event)
            self.assertEqual(unavailable(root, panel, "run"), {0: marker})
            with self.assertRaisesRegex(ValueError, "Mismatched"):
                unavailable(root, panel, "different")
            path = record_path(root, 0, "base")
            path.parent.mkdir(parents=True)
            write_json(path, {})
            with self.assertRaisesRegex(ValueError, "also has a score"):
                unavailable(root, panel, "run")

    def test_partial_cases_and_trace_integrity(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            examples = [self.block(i) for i in range(6)]
            panel = dict(primary_cases=6, cases=[s[0] for s in examples])
            write_json(root / "panel.json", panel)
            write_json(root / "plan.json", dict(seeds=[11, 22], arms=arms([11, 22]),
                                                  panel_sha256=digest(root / "panel.json")))
            write_json(root / "models.json", dict(plan_sha256=digest(root / "plan.json")))
            for i, (_, rows) in enumerate(examples[:5]):
                for label, row in rows.items():
                    if i == 4 and label != "base":
                        continue
                    path = record_path(root, i, label)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    trace = path.with_suffix(".trace.json")
                    write_json(trace, [dict(ticks=10)])
                    write_json(path, dict(row, manifest_sha256=digest(root / "models.json"),
                                          trace_sha256=digest(trace)))
            with redirect_stdout(StringIO()):
                result = report(root)
            self.assertEqual(result["complete_episodes"], 32)
            self.assertEqual(result["partial"], {"104": ["base"]})
            self.assertEqual(result["missing_main"], [105])
            self.assertEqual(result["summaries"]["main/multi"]["n"], 1)
            self.assertEqual(result, json.loads((root / "analysis/quality.json").read_text()))
            trace.write_text("[]")
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                read_study(root)
