"""Bench2Drive subset integrity and paired attribution. No simulator or model required."""
from pathlib import Path
import unittest

from discorl.b2d_panel import build
from discorl.b2d_report import METRICS, actions, comparisons, endpoint, groups, specificity
from discorl.panel import arms, MODES

XML = Path("/root/autodl-tmp/Bench2Drive-0.0.4/leaderboard/data/bench2drive_0.0.4_val.xml")


class BenchTest(unittest.TestCase):
    @unittest.skipUnless(XML.is_file(), "Optional Bench2Drive checkout unavailable")
    def test_fixed_subset_is_independent_of_scores(self):
        panel = build(XML, 44)
        cases = panel["cases"]
        self.assertEqual(len(cases), 44)
        self.assertEqual(len({r["route"] for r in cases}), 44)
        self.assertEqual(len({r["road"] for r in cases}), 44)
        self.assertEqual(len({r["scenario"] for r in cases}), 42)
        self.assertEqual(len({r["town"] for r in cases}), 9)
        self.assertEqual(build(XML, 22)["cases"], cases[:22])
        with self.assertRaises(ValueError):
            build(XML, 220)

    def test_success_and_incidents_are_separate(self):
        fields = ("collisions_layout collisions_pedestrian collisions_vehicle vehicle_blocked "
                  "route_timeout red_light stop_infraction outside_route_lanes route_dev "
                  "scenario_timeouts yield_emergency_vehicle_infractions min_speed_infractions")
        bad = {k: [] for k in fields.split()}
        row = dict(status="Completed", scores=dict(score_composed=95, score_route=100), infractions=bad)
        bad["min_speed_infractions"].append("speed")
        self.assertEqual(endpoint(row)["success_pct"], 100)
        bad["collisions_vehicle"] = ["car1", "car2"]
        m = endpoint(row)
        self.assertEqual((m["success_pct"], m["finished_pct"], m["collision_pct"], m["collision_count"]),
                         (0, 100, 100, 2))
        self.assertEqual(m["ds"], 95)
        bad["collisions_vehicle"].clear()
        bad["outside_route_lanes"] = ["outside"]
        self.assertEqual(endpoint(row)["success_pct"], 0)
        row["status"] = "Failed - TickRuntime"
        self.assertEqual(endpoint(row)["stalled_pct"], 100)

    def test_hold_and_motion(self):
        trace = [dict(selected=k, controls=[[0., 0., 1.]] * 5) for k in [64] * 20 + [66, 65, 64]]
        summary = actions(trace, 64)
        self.assertEqual((summary["hold"], summary["left"], summary["right"]), (21, 1, 1))
        self.assertEqual(summary["longest_hold_s"], 10)
        self.assertEqual(summary["hold_10s_pct"], 100)
        self.assertEqual(actions(trace[1:], 64)["hold_10s_pct"], 0)

    def test_route_paired_by_training_seed(self):
        modes = [*MODES, "aux"]
        run = dict(seeds=[11, 22], arms=arms([11, 22], modes), modes=modes)
        blocks = []
        for i in range(6):
            case = dict(road=i, town="Town12")
            records = {}
            for label in run["arms"]:
                row = dict.fromkeys(METRICS, 0.)
                multi = label == "s22_meta" or (label == "repeat" and i < 2)
                row.update(ds=20 if label == "s11_meta" and i < 2 else 0, scene="initialized",
                           spawn_sha256="ok", multi_interaction=multi, peak_conflict=int(multi))
                records[label] = row
            blocks.append((case, records))
        multi = [b for b in blocks if "multi" in groups(b)]
        self.assertEqual(len(multi), 2)
        rows, effects = comparisons(run, multi, "multi", 100)
        self.assertFalse({"repeat", "base_mean"} & {r["model"] for r in rows})
        effect = {r["seed"]: r for r in effects if r["metric"] == "ds" and
                  r["model"] == "meta" and r["reference"] == "base"}
        self.assertEqual(effect["mean"]["n"], 2)
        self.assertEqual(effect["mean"]["delta"], 10)
        self.assertEqual(effect["11"]["delta"], 20)
        self.assertEqual(effect["22"]["delta"], 0)
        self.assertIsNone(effect["mean"]["lower"])
        diff = next(r for r in specificity(run, blocks, 100) if r["panel"] == "multi"
                    and r["reference"] == "base" and r["metric"] == "ds")
        self.assertEqual(diff["difference"], 10)
