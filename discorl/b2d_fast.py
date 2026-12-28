"""Fast 4-arm Bench2Drive 0.0.4 (22-route) official closed-loop verification for V3.1/V4 policies."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import signal
import statistics as st
import sys
import time
from types import SimpleNamespace

from .b2d import configure, install_camera_settings
from .b2d_panel import build
from .b2d_report import actions, endpoint
from .checkpoint import digest, identity, read as read_ckpt, restore_policy, write_json
from .config import ROOT, settings
from .study import exclusive, pin

DEFAULT_SPECS = [
    dict(arm="base",        overrides=["eval", "discorl=v4", "mode=frozen"], checkpoint=None),
    dict(arm="v3_1_frozen", overrides=["eval", "discorl=v3", "mode=frozen"],
         checkpoint="/root/autodl-tmp/HR-discorl/v3_1/world4scorer/s1002/frozen/latest.pt"),
    dict(arm="v4_disco103", overrides=["eval", "discorl=v4", "mode=frozen"],
         checkpoint="/root/autodl-tmp/HR-discorl/v4/world4scorer/s1002/disco103/latest.pt"),
    dict(arm="v4_ac",       overrides=["eval", "discorl=v4", "mode=ac"],
         checkpoint="/root/autodl-tmp/HR-discorl/v4/world4scorer/s1002/ac/latest.pt"),
]


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def prepare(args):
    from leaderboard.leaderboard_evaluator import RouteIndexer, RouteScenario
    xml = args.bench / "leaderboard/data/bench2drive_0.0.4_val.xml"
    panel = build(xml, args.count)
    labels = {x["route"]: x for x in panel["cases"]}
    routes = RouteIndexer(str(xml), 1, ",".join(map(str, labels)))
    types = RouteScenario.get_all_scenario_classes(None)
    if routes.total != args.count:
        raise RuntimeError("Incomplete Bench2Drive route selection")
    while routes.peek():
        cfg = routes.get_next_config()
        case = labels[int(cfg.name.split("_")[-1])]
        scene, = cfg.scenario_configs
        if cfg.town != case["town"] or scene.type != case["scenario"] or scene.type not in types:
            raise ValueError("Bench2Drive scenario mismatch")

    specs = []
    for sp in DEFAULT_SPECS:
        item = dict(sp)
        if item["checkpoint"] is not None:
            p = Path(item["checkpoint"]).resolve(strict=True)
            item["checkpoint"] = str(p)
            item["sha256"] = digest(p)
        else:
            item["sha256"] = None
        specs.append(item)

    run = dict(
        version="b2d-fast-v4-0.0.4",
        simulator_hz=20, controller_hz=10, decision_hz=2,
        panel=panel,
        arms=[s["arm"] for s in specs],
        specs=specs,
    )
    with exclusive(args.root / "index", wait=True):
        signature = pin(args.root / "manifest.json", run)
    print(f"Prepared Bench2Drive-{args.count} fast study at {args.root} ({len(specs)} arms, {len(labels)} routes)", flush=True)
    return run, signature


def todo(args, run, signature):
    rng = random.Random(33473)
    arms = list(run["arms"])
    for ix, case in enumerate(run["panel"]["cases"]):
        order = list(arms)
        rng.shuffle(order)
        if ix % args.workers != args.rank:
            continue
        folder = args.root / "results" / f"{ix:03d}"
        if (folder / "unavailable.json").exists():
            continue
        for arm in order:
            path = folder / f"{arm}.json"
            if path.exists():
                x = read_json(path)
                if x["manifest"] == signature and x["arm"] == arm:
                    continue
                raise RuntimeError(f"Conflicting record {path}")
            yield ix, case, arm, path


def make_runtime(args, run):
    import torch
    from .planner import build_planner
    from .policy import Policy

    torch.set_num_threads(2)
    torch.manual_seed(1002)
    _, base_cfg = settings(run["specs"][0]["overrides"])
    planner = build_planner(base_cfg.agent[base_cfg.planner], base_cfg.device)
    base_policy = Policy(planner, base_cfg).to(base_cfg.device).eval()

    policies = {}
    arm_params = {}
    for sp in run["specs"]:
        arm = sp["arm"]
        _, cfg = settings(sp["overrides"])
        pol = Policy(planner, cfg).to(cfg.device).eval()
        if sp["checkpoint"] is not None:
            expected = identity(cfg)
            payload = read_ckpt(sp["checkpoint"], expected)
            restore_policy(pol, payload)
        policies[arm] = pol
        arm_params[arm] = {k: v.detach().clone() for k, v in pol.parameters_for_update().items()}
    # Reset live planner trainable weights back to base after restoring each arm into cloned tensors
    for k, v in arm_params["base"].items():
        if k.startswith("planner."):
            pol_p = dict(base_policy.named_parameters())[k]
            with torch.no_grad():
                pol_p.copy_(v)
    return SimpleNamespace(
        policy=base_policy,
        policies=policies,
        cfg=base_cfg,
        arms=arm_params,
        comparisons={},
    )


def worker(args, run, signature):
    configure(args.bench, args.carla)
    import carla
    from leaderboard.leaderboard_evaluator import LeaderboardEvaluator, RouteIndexer, StatisticsManager
    from leaderboard.utils import parked_vehicles
    from envs.carla_gym.utils.obstacles import reserve_parking, set_parked_visible
    from eval_bench2drive import read_record
    from utils.tools import set_seed_everywhere

    class Evaluator(LeaderboardEvaluator):
        def _setup_simulation(self, options):
            return client, args.timeout, tm

        def _load_and_wait_for_world(self, options, town):
            super()._load_and_wait_for_world(options, town)
            scene = options.scenario
            if town == "Town15" and scene.type == "ParkingExit":
                p = scene.other_parameters
                lane = self.world.get_map().get_waypoint(scene.trigger_points[0].location)
                park = lane.get_left_lane() if p["direction"]["value"] == "left" else lane.get_right_lane()
                front = park.next(float(p["front_vehicle_distance"]["value"]))[0]
                rear = park.previous(float(p["behind_vehicle_distance"]["value"]))[0]
                self.reserved = reserve_parking(self.world, [x.transform for x in (park, front, rear)])
                if self.reserved:
                    self.world.tick()

        def _register_statistics(self, index, entry, crash_message=""):
            self.error = crash_message
            s = self.route_scenario
            self.scene = ("initialized" if s and s.list_scenarios else
                          "not_reached" if s and s.missing_scenario_configurations else "skipped")
            super()._register_statistics(index, entry, crash_message)

    runtime = make_runtime(args, run)
    install_camera_settings(runtime.cfg)
    xml = args.bench / "leaderboard/data/bench2drive_0.0.4_val.xml"
    parking = {k: v.copy() for k, v in vars(parked_vehicles).items() if k.startswith("Town")}
    client = carla.Client("localhost", args.port)
    client.set_timeout(args.timeout)
    client.get_world().apply_settings(carla.WorldSettings(
        synchronous_mode=True, fixed_delta_seconds=.05, deterministic_ragdolls=True,
        spectator_as_ego=False, no_rendering_mode=False))
    tm = client.get_trafficmanager(args.port + 6000)
    tm.set_synchronous_mode(True)
    tm.set_hybrid_physics_mode(True)

    for ix, case, arm, path in todo(args, run, signature):
        start = time.monotonic()
        rid = case["route"]
        route = RouteIndexer(str(xml), 1, str(rid)).get_next_config()
        if route.town in parking:
            setattr(parked_vehicles, route.town, parking[route.town].copy())
        seed = case["seed"]
        set_seed_everywhere(seed)
        runtime.policy = runtime.policies[arm]
        runtime.label, runtime.current = arm, None
        out = args.root / "raw" / f"{ix:03d}" / arm
        path.parent.mkdir(exist_ok=True, parents=True)
        attempt = out / str(time.time_ns())
        routes = attempt / "routes"
        routes.mkdir(exist_ok=False, parents=True)
        raw = routes / "result.json"
        log = attempt / "runner.log"
        options = SimpleNamespace(
            host="localhost", port=args.port, traffic_manager_port=args.port + 6000,
            traffic_manager_seed=seed, debug=0, timeout=args.timeout, scenario=route.scenario_configs[0],
            track="MAP", record="", agent=str(ROOT / "agent/discorl_bench2drive.py"), agent_config=str(attempt),
        )
        print(f"start ix={ix:02d} route={rid} {route.town} {case['scenario']} arm={arm}", flush=True)
        with log.open("w", buffering=1) as f, redirect_stdout(f), redirect_stderr(f):
            stats = StatisticsManager(str(raw), str(routes / "details.log"))
            runner = Evaluator(options, stats)
            runner.module_agent.DiscoBenchAgent.runtime = runtime
            stats.save_progress(0, 1)
            route.index = 0
            runner.error, runner.scene, runner.reserved = "Missing statistics", "", set()
            try:
                crashed = runner._load_and_run_scenario(options, route)
            finally:
                if runner.reserved:
                    set_parked_visible(runner.world, runner.reserved, True)
            if not crashed and runner.error in ("", "TickRuntime"):
                stats.save_progress(1, 1)
                stats.compute_global_statistics()
                stats.validate_and_write_statistics(runner.sensors_initialized, False)
        if crashed or runner.error not in ("", "TickRuntime"):
            evidence = log.read_text(errors="replace")
            if not runtime.current and ("Spawn failed because of collision" in evidence
                                        or "Failed to spawn ego vehicle" in evidence):
                write_json(path.parent / "unavailable.json", dict(
                    manifest=signature, case=case, arm=arm, reason="spawn failed",
                    log=str(log.relative_to(args.root)),
                ))
                print(f"unavailable spawn ix={ix:02d} route={rid} arm={arm}", flush=True)
                continue
            raise RuntimeError(f"Bench2Drive {rid} failed: {runner.error}. See {log}")
        official = read_record(raw, route)
        if runner.scene == "skipped":
            write_json(path.parent / "unavailable.json", dict(
                manifest=signature, case=case, arm=arm, reason="skipped",
                log=str(log.relative_to(args.root)),
            ))
            print(f"unavailable scene ix={ix:02d} route={rid} arm={arm}", flush=True)
            continue
        telemetry = runtime.current.finish()
        trace = runtime.current.trace
        trace_file = path.with_suffix(".trace.json")
        write_json(trace_file, trace)
        seconds = time.monotonic() - start
        write_json(path, dict(
            ix=ix, case=case, arm=arm, manifest=signature, worker=args.rank,
            statistics=official, scene=runner.scene, elapsed=seconds, telemetry=telemetry,
            trace_sha256=digest(trace_file), raw_sha256=digest(raw), raw=str(raw.relative_to(args.root)),
        ))
        ep = endpoint(official)
        print(
            f"done ix={ix:02d} route={rid} arm={arm:11s} DS={ep['ds']:5.1f} RC={ep['completion_pct']:5.1f} "
            f"SR={int(ep['success_pct']>0)} Coll={int(ep['collision_pct']>0)} Stall={int(ep['stalled_pct']>0)} "
            f"({seconds:.0f}s)", flush=True,
        )
        runtime.current = None


def drive(args, run, signature):
    from envs.carla_gym.utils.server_utils import CarlaServerManager
    from envs.gym_carla_rlbirdview import _wait_carla_ready
    from omegaconf import OmegaConf

    _, cfg = settings(["eval", "discorl=v4"])
    envs = OmegaConf.create([dict(gpu=[0], env_configs=dict(carla_fps=20))])
    server = CarlaServerManager(cfg.carla_sh_path, port=args.port, configs=envs, quality=cfg.carla_quality,
                                extra_args=cfg.carla_extra_args, run_user=cfg.carla_run_user)
    ctx = mp.get_context("spawn")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    retried = set()
    while True:
        first = next(todo(args, run, signature), None)
        if first is None:
            return
        proc = None
        try:
            server.start(lambda spec: _wait_carla_ready(spec["port"], timeout=args.timeout,
                         check_running=server.check_running, no_rendering=False))
            proc = ctx.Process(target=worker, args=(args, run, signature))
            proc.start()
            while proc.is_alive():
                proc.join(3)
                if proc.is_alive():
                    try:
                        server.check_running(args.port)
                    except ConnectionError:
                        proc.terminate()
                        break
        finally:
            if proc is not None and proc.pid:
                if proc.is_alive():
                    proc.terminate()
                proc.join(10)
            server.stop()
        failed = next(todo(args, run, signature), None)
        if failed is None:
            return
        ix, _, arm, path = failed
        key = (ix, arm)
        if key in retried:
            raise RuntimeError(f"Retry also failed for {path}")
        retried.add(key)
        print("Restarting CARLA port", args.port, "at", key, flush=True)


def report_fast(root):
    run = read_json(root / "manifest.json")
    arms = run["arms"]
    cases = run["panel"]["cases"]
    paired = []
    unavail = []
    total_eps = 0
    for ix, case in enumerate(cases):
        folder = root / "results" / f"{ix:03d}"
        if not folder.exists():
            continue
        if (folder / "unavailable.json").exists():
            unavail.append((ix, case["route"], case["scenario"]))
            continue
        block = {}
        for arm in arms:
            p = folder / f"{arm}.json"
            if p.exists():
                total_eps += 1
                row = read_json(p)
                tr = read_json(p.with_suffix(".trace.json"))
                ep = endpoint(row["statistics"])
                act = actions(tr, 64)
                block[arm] = dict(**ep, **act, status=row["statistics"]["status"], elapsed=row["elapsed"])
        if len(block) == len(arms):
            paired.append((ix, case, block))

    print(f"=== BENCH2DRIVE-{len(cases)} OFFICIAL PROGRESS: {total_eps}/{len(cases)*len(arms)} eps | "
          f"paired={len(paired)}/{len(cases)} | unavailable={len(unavail)} ===")
    if unavail:
        print("  Unavailable:", unavail)
    if not paired:
        return

    def show_subset(title, subset):
        if not subset:
            return
        print(f"\n--- {title} (n={len(subset)} paired routes) ---")
        print(f"  {'arm':12s} {'DS':>6s} {'RC%':>6s} {'SR%':>6s} {'Coll%':>6s} {'Stall%':>7s} {'Rule%':>6s} {'Out%':>6s} {'Hold10%':>8s} {'Side%':>6s}")
        for arm in arms:
            xs = [b[arm] for _, _, b in subset]
            m = lambda k: st.mean(x[k] for x in xs)
            print(f"  {arm:12s} {m('ds'):6.2f} {m('completion_pct'):6.1f} {m('success_pct'):6.1f} "
                  f"{m('collision_pct'):6.1f} {m('stalled_pct'):7.1f} {m('rule_pct'):6.1f} "
                  f"{m('outside_pct'):6.1f} {m('hold_10s_pct'):8.1f} {m('side_pct')*100:6.1f}")

    show_subset("ALL PAIRED ROUTES", paired)
    show_subset("CROSS-TOWN (unseen maps, != Town12/15)", [x for x in paired if x[1]["town"] not in ("Town12", "Town15")])
    show_subset("SAME-TOWN NEW ROADS (Town12/15)", [x for x in paired if x[1]["town"] in ("Town12", "Town15")])

    print("\n--- ROUTE-BY-ROUTE PAIRED TABLE ---")
    for ix, case, b in paired:
        cols = " | ".join(
            f"{a[:6]}:DS={b[a]['ds']:4.0f},SR={int(b[a]['success_pct']>0)},C={int(b[a]['collision_pct']>0)},S={int(b[a]['stalled_pct']>0)}"
            for a in arms
        )
        print(f"  {ix:02d} r={case['route']:5d} {case['town']:6s} {case['scenario']:30s} | {cols}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, choices=[22, 44], default=22)
    p.add_argument("--root", type=Path, default=Path("/root/autodl-tmp/HR-discorl/v4/bench22_fast"))
    p.add_argument("--bench", type=Path, default=Path("/root/autodl-tmp/Bench2Drive-0.0.4"))
    p.add_argument("--carla", type=Path, default=Path("/root/CARLA_0.9.15"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--rank", type=int)
    p.add_argument("--port", type=int, default=34300)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--check", action="store_true")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    args.root = args.root.resolve()
    if args.report:
        report_fast(args.root)
        return
    args.carla, args.bench = args.carla.resolve(), args.bench.resolve()
    configure(args.bench, args.carla)
    run, signature = prepare(args)
    if args.check:
        rt = make_runtime(args, run)
        print("CHECK OK! Arms loaded:", list(rt.arms.keys()), "Towns:", sorted({c["town"] for c in run["panel"]["cases"]}))
        return
    args.port += args.rank * 10
    with exclusive(args.root / "workers" / str(args.rank)):
        drive(args, run, signature)


if __name__ == "__main__":
    main()
