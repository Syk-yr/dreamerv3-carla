"""Isolated 22/44 route evaluation of the locked HR policies on Bench2Drive 0.0.4."""
import argparse
from contextlib import redirect_stdout, redirect_stderr
import json
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import time
from types import SimpleNamespace

from .b2d_panel import build
from .checkpoint import digest, write_json
from .config import ROOT, settings
from .panel import modes_for, schedule
from .study import exclusive, load_arms, pin


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def configure(bench, carla):
    os.environ.update(CARLA_ROOT=str(carla), LEADERBOARD_ROOT=str(bench / "leaderboard"),
                      SCENARIO_RUNNER_ROOT=str(bench / "scenario_runner"))
    sys.path[:0] = [str(ROOT), str(bench / "leaderboard"), str(bench / "scenario_runner"),
                    str(carla / "PythonAPI/carla")]
    os.chdir(bench)  # Upstream weather lookup uses a relative path.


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
    source = args.models
    models = read(source / "models.json")
    plan = read(source / "plan.json")
    if models["plan_sha256"] != digest(source / "plan.json") or plan["profile"] != "guided":
        raise ValueError("Unexpected model manifest")
    for item in models["models"].values():
        if digest(source / item["file"]) != item["sha256"]:
            raise RuntimeError("Modified policy checkpoint")
    run = dict(weights_sha256=digest(source / "models.json"), plan_sha256=models["plan_sha256"],
               simulator_hz=20, controller_hz=10, decision_hz=2, panel=panel, arms=plan["arms"],
               seeds=plan["seeds"], modes=list(modes_for(plan)), version="b2d-hr-0.0.4-v1")
    with exclusive(args.root / "index", wait=True):
        signature = pin(args.root / "manifest.json", run)
    print("Fixed study", args.root, signature, len(labels), "routes",
          len({x["scenario"] for x in labels.values()}), "types", len(run["arms"]), "policies", flush=True)
    return run, signature


def todo(args, run, signature):
    for ix, case, arm in schedule(run["panel"], run["seeds"], run["modes"]):
        if ix % args.workers != args.rank:
            continue
        folder = args.root / "results" / f"{ix:03d}"
        omit = folder / "unavailable.json"
        if omit.exists():
            if read(omit)["manifest"] != signature or read(omit)["case"] != case:
                raise RuntimeError(f"Unverified unavailable scene {omit}")
            continue
        path = folder / f"{arm}.json"
        if path.exists():
            x = read(path)
            if (x["manifest"] != signature or x["case"] != case or x["arm"] != arm
                    or digest(path.with_suffix(".trace.json")) != x["trace_sha256"]
                    or digest(args.root / x["raw"]) != x["raw_sha256"]):
                raise RuntimeError(f"Conflicting record {path}")
            continue
        yield ix, case, arm, path


def make_runtime(args, run):
    import torch
    from .planner import build_planner
    from .policy import Policy

    torch.set_num_threads(2)
    torch.manual_seed(1002)
    _, cfg = settings(["eval", "discorl=release"])
    if cfg.controller != "hr" or cfg.no_rendering:
        raise ValueError("Expected rendered RGB and the HR tracker")
    planner = build_planner(cfg.agent[cfg.planner], cfg.device)
    policy = Policy(planner, cfg).to(cfg.device).eval()
    params, models = load_arms(policy, args.models, cfg, read(args.models / "plan.json"))
    saved = read(args.models / "models.json")
    if models["models"] != saved["models"] or models["identity"] != saved["identity"]:
        raise RuntimeError("B2D setup does not match the locked policy weights")
    comparisons = {}
    for seed in run["seeds"]:
        comparisons[f"s{seed}_meta"] = f"s{seed}_frozen"
        for m in ("aux", "ac"):
            if m in run["modes"]:
                comparisons[f"s{seed}_{m}"] = f"s{seed}_meta"
    return SimpleNamespace(policy=policy, cfg=cfg, arms=params, comparisons=comparisons)


def install_camera_settings(cfg):
    """Restore only HR's camera lens attributes on the native sensor wrapper."""
    from leaderboard.autoagents.agent_wrapper import AgentWrapper
    original = AgentWrapper._preprocess_sensor_spec
    rig = cfg.agent[cfg.planner].obs_configs

    def attributes(self, spec):
        kind, name, pose, attrs = original(self, spec)
        if kind == "sensor.camera.rgb" and rig[name].get("distort_images", False):
            attrs.update(lens_circle_multiplier="3.0", lens_circle_falloff="3.0",
                         chromatic_aberration_intensity="0.5", chromatic_aberration_offset="0")
        return kind, name, pose, attrs

    AgentWrapper._preprocess_sensor_spec = attributes


def worker(args, run, signature):
    configure(args.bench, args.carla)
    import carla
    from leaderboard.leaderboard_evaluator import LeaderboardEvaluator, RouteIndexer, StatisticsManager
    from leaderboard.utils import parked_vehicles
    from envs.carla_gym.utils.obstacles import reserve_parking, set_parked_visible
    from eval_bench2drive import read_record
    from utils.tools import set_seed_everywhere

    # Same server ownership, slot reservation and scene status as HR's evaluator.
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
        if route.name != f"RouteScenario_{rid}" or case["town"] != route.town:
            raise RuntimeError(f"Wrong route loaded for {case}")
        if route.town in parking:
            setattr(parked_vehicles, route.town, parking[route.town].copy())
        seed = case["seed"]
        set_seed_everywhere(seed)
        runtime.label, runtime.current = arm, None
        out = args.root / "raw" / f"{ix:03d}" / arm
        path.parent.mkdir(exist_ok=True, parents=True)
        # A fresh StatisticsManager and RouteIndexer for every arm. All outputs
        # and retries are separate; never resume an interrupted run as a score.
        attempt = out / str(time.time_ns())
        routes = attempt / "routes"
        routes.mkdir(exist_ok=False, parents=True)
        raw = routes / "result.json"
        log = attempt / "runner.log"
        options = SimpleNamespace(host="localhost", port=args.port, traffic_manager_port=args.port + 6000,
            traffic_manager_seed=seed, debug=0, timeout=args.timeout, scenario=route.scenario_configs[0],
            track="MAP", record="", agent=str(ROOT / "agent/discorl_bench2drive.py"), agent_config=str(attempt))
        print("start", ix, rid, route.town, arm, "log", log, flush=True)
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
            # Infrastructure and agent faults must never silently become zeroes.
            evidence = log.read_text(errors="replace")
            if not runtime.current and ("Spawn failed because of collision" in evidence
                                        or "Failed to spawn ego vehicle" in evidence):
                write_json(path.parent / "unavailable.json", dict(manifest=signature, case=case,
                           arm=arm, reason="ego or scene spawn failed", log=str(log.relative_to(args.root))))
                print("unavailable spawn", ix, rid, arm, flush=True)
                continue
            raise RuntimeError(f"Bench2Drive {rid} failed: {runner.error}. See {log}")
        official = read_record(raw, route)
        if runner.scene == "skipped":
            write_json(path.parent / "unavailable.json", dict(manifest=signature, case=case, arm=arm,
                       reason="ScenarioRunner skipped scene creation", log=str(log.relative_to(args.root))))
            print("unavailable scene", ix, rid, arm, flush=True)
            continue
        telemetry = runtime.current.finish()
        trace = runtime.current.trace
        if len(trace) != telemetry["decisions"] or sum(len(t["controls"]) for t in trace) != telemetry["steps"]:
            raise ValueError("Incomplete trace")
        trace_file = path.with_suffix(".trace.json")
        write_json(trace_file, trace)
        seconds = time.monotonic() - start
        write_json(path, dict(ix=ix, case=case, arm=arm, manifest=signature, worker=args.rank,
            statistics=official, scene=runner.scene, elapsed=seconds, telemetry=telemetry,
            trace_sha256=digest(trace_file), raw_sha256=digest(raw), raw=str(raw.relative_to(args.root))))
        print(f"done {ix} {rid} {arm} scene={runner.scene} decisions={len(trace)} seconds={seconds:.1f}", flush=True)
        runtime.current = None


def drive(args, run, signature):
    from envs.carla_gym.utils.server_utils import CarlaServerManager
    from envs.gym_carla_rlbirdview import _wait_carla_ready
    from omegaconf import OmegaConf

    _, cfg = settings(["eval", "discorl=release"])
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
        key = ix, arm
        if key in retried:
            raise RuntimeError(f"Retry also failed for {path}. Resume after repairing the issue.")
        retried.add(key)
        print("Restarting only port", args.port, "at", key, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--count", type=int, choices=[22, 44], default=44)
    p.add_argument("--root", type=Path)
    p.add_argument("--models", type=Path)
    p.add_argument("--bench", type=Path, default=Path("/root/autodl-tmp/Bench2Drive-0.0.4"))
    p.add_argument("--carla", type=Path, default=Path("/root/CARLA_0.9.15"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--rank", type=int)
    p.add_argument("--port", type=int, default=34300)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--check", action="store_true")
    p.add_argument("--report", action="store_true")
    args = p.parse_args()
    args.root = (args.root or Path("/root/autodl-tmp/HR-discorl/credit_1226") / f"bench{args.count}").resolve()
    if args.report:
        from .b2d_report import report
        report(args.root)
        return
    _, cfg = settings(["eval", "discorl=release"])
    args.models = (args.models or Path(cfg.logdir).parents[1]).resolve()
    args.carla, args.bench = args.carla.resolve(), args.bench.resolve()
    if not 1 <= args.workers <= args.count or not 1024 <= args.port <= 59535 - 10 * (args.workers - 1):
        p.error("Invalid server count or port range")
    configure(args.bench, args.carla)
    run, signature = prepare(args)
    if args.check:
        make_runtime(args, run)
        print("Ready", sorted({c["town"] for c in run["panel"]["cases"]}))
        return
    if args.rank is None:
        ctx = mp.get_context("spawn")
        children = []
        for rank in range(args.workers):
            shard = SimpleNamespace(**vars(args))
            shard.rank = rank
            proc = ctx.Process(target=run_rank, args=(shard, run, signature))
            proc.start()
            children.append(proc)
        for child in children:
            child.join()
        if any(p.exitcode for p in children):
            raise RuntimeError("A worker failed. Run the same command to resume missing episodes.")
        from .b2d_report import report
        report(args.root)
    else:
        run_rank(args, run, signature)


def run_rank(args, run, signature):
    if not 0 <= args.rank < args.workers:
        raise ValueError("Invalid worker rank")
    args.port += args.rank * 10
    with exclusive(args.root / "workers" / str(args.rank)):
        drive(args, run, signature)


if __name__ == "__main__":
    main()
