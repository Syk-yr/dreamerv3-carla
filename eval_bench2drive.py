"""Evaluate one frozen HR checkpoint on the official Bench2Drive 0.0.4 routes."""
import fcntl
import hashlib
import json
import os
import runpy
import sys
import zipfile
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import carla
import hydra
import numpy as np
from omegaconf import OmegaConf

from envs.carla_gym.utils.server_utils import CarlaServerManager
from envs.gym_carla_rlbirdview import _wait_carla_ready
from utils.tools import set_seed_everywhere
# python -u eval_bench2drive.py servers=4 eval_checkpoint=990000
ROOT = Path(__file__).resolve().parent
XML_SHA256 = '885debbc3d87f14351b521d8da0dc9d25fcee1f0d926ed1c92cc9ff62504ca45'
VALID_XML_SHA256S = {
    XML_SHA256,
    'ffff24b3a2b8584632730fb42de7cb6036af780c3952cfef08ee8cf96a712f88',
}


def pin_checkpoint(cfg, suite, xml):
    logdir = Path(cfg.test_logdir).expanduser().resolve()
    step = cfg.eval_checkpoint
    if step == 'latest':
        numbered = sorted((int(p.stem) for p in logdir.glob('*.pt') if p.stem.isdecimal()), reverse=True)
        step = next((i for i in numbered if zipfile.is_zipfile(logdir / f'{i}.pt')), None)
        if step is None:
            raise FileNotFoundError(f'No complete numbered checkpoint in {logdir}')
    weights = logdir / f'{int(step)}.pt'
    agent = OmegaConf.to_container(cfg.agent[cfg.actors[cfg.ev_id].agent], resolve=True)
    obs = agent['obs_configs']
    obs['birdview']['actor_boxes'] = suite.actor_boxes
    eval_track = str(cfg.get('eval_track', 'MAP')).upper()
    eval_agent = str(cfg.get('eval_agent', 'agent/hr_bench2drive_agent.py'))
    if eval_track == 'SENSORS' and cfg.no_rendering:
        raise ValueError('Track.SENSORS camera evaluation requires no_rendering=false')
    student_w = cfg.get('student_weights', None)
    active_weights = Path(student_w).expanduser().resolve() if (eval_track == 'SENSORS' and student_w) else weights
    spec = dict(step=int(step), weights=str(active_weights),
                sha256=hashlib.sha256(active_weights.read_bytes()).hexdigest(),
                eval_track=eval_track, eval_agent=eval_agent,
                hr_ckpt_path=str(cfg.get('hr_ckpt_path') or weights),
                hr_config_path=str(cfg.get('hr_config_path') or (logdir / 'config.json')),
                model_config=json.loads((logdir / 'config.json').read_text()), seed=cfg.seed,
                routes=str(xml), xml_sha256=hashlib.sha256(xml.read_bytes()).hexdigest(),
                protocol=('Bench2Drive 0.0.4 / 4-Cam Track.SENSORS DinoDrift-HR'
                          if eval_track == 'SENSORS'
                          else 'Bench2Drive 0.0.4 / privileged HR BEV + static obstacles'),
                simulator_hz=suite.carla_fps,
                town15_parking='reserve ParkingExit slots',
                hero=cfg.ev_id, observations={cfg.ev_id: obs}, wrapper=agent['env_wrapper']['kwargs'],
                quality=cfg.carla_quality, no_rendering=cfg.no_rendering, server_args=cfg.carla_extra_args,
                latent_mpc=bool(cfg.get('latent_mpc', False)),
                latent_mpc_candidates=int(cfg.get('latent_mpc_candidates', 32)),
                latent_mpc_horizon=int(cfg.get('latent_mpc_horizon', 30)))
    if eval_track == 'SENSORS':
        spec.update(
            use_hr_teacher=bool(cfg.get('use_hr_teacher', True)),
            condition_on_belief=bool(cfg.get('condition_on_belief', False)),
            cliv_use_dual_safety_gate=bool(cfg.get('cliv_use_dual_safety_gate', True)),
            cliv_dual_gate_mode=str(cfg.get('cliv_dual_gate_mode', 'min')),
            cliv_scoring_mode=str(cfg.get('cliv_scoring_mode', 'advantage_dual_tr')),
            cliv_col_weight=float(cfg.get('cliv_col_weight', 0.0)),
            cliv_off_weight=float(cfg.get('cliv_off_weight', 0.0)),
            cliv_alpha_max=float(cfg.get('cliv_alpha_max', 0.095)),
            cliv_speed_thresh=float(cfg.get('cliv_speed_thresh', 0.8)),
            cliv_speed_tau=float(cfg.get('cliv_speed_tau', 0.25)),
            cliv_speed_cutoff=float(cfg.get('cliv_speed_cutoff', 1.5)),
            cliv_safety_env_ratio=float(cfg.get('cliv_safety_env_ratio', 0.85)),
            cliv_warmup_ticks=int(cfg.get('cliv_warmup_ticks', 60)),
            cliv_impasse_t_min=float(cfg.get('cliv_impasse_t_min', 15.5)),
            cliv_impasse_t_full=float(cfg.get('cliv_impasse_t_full', 22.0)),
            cliv_impasse_progress_scale_m=float(cfg.get('cliv_impasse_progress_scale_m', 1.5)),
            cliv_impasse_decay_rate=float(cfg.get('cliv_impasse_decay_rate', 2.0)),
            route_align=float(cfg.get('route_align', 4.0)),
            use_robust_route_scale=bool(cfg.get('use_robust_route_scale', False)),
            smooth_control=bool(cfg.get('smooth_control', False)),
            use_ema=bool(cfg.get('use_ema', True)),
            amp=bool(cfg.get('amp', True)),
            amp_dtype=str(cfg.get('amp_dtype', 'auto')),
        )
    if cfg.get('discorl_ckpt'):
        from discorl.sensor_driver import pin_actor
        pin_actor(spec, cfg.discorl_ckpt)
    if cfg.get('distilled_scorer_ckpt'):
        sc_path = Path(str(cfg.distilled_scorer_ckpt)).expanduser().resolve()
        if not sc_path.is_file():
            raise FileNotFoundError(f'distilled_scorer_ckpt not found: {sc_path}')
        spec['distilled_scorer_ckpt'] = str(sc_path)
        spec['distilled_scorer_sha256'] = hashlib.sha256(sc_path.read_bytes()).hexdigest()
    if bool(cfg.get('distilled_scorer_neutral_ep', False)):
        if not cfg.get('distilled_scorer_ckpt'):
            raise ValueError('distilled_scorer_neutral_ep requires distilled_scorer_ckpt')
        spec['distilled_scorer_neutral_ep'] = True
    if spec['xml_sha256'] not in VALID_XML_SHA256S or suite.carla_fps != 20:
        raise ValueError('Expected the official 220-route validation XML and 20 Hz simulation')
    out = (Path(cfg.out_dir).expanduser().resolve() if cfg.get('out_dir')
           else logdir / 'closed_loop' / 'bench2drive' / f"{int(step)}{cfg.eval_suffix}")
    out.mkdir(exist_ok=True, parents=True)
    return out, spec


def inspect_routes(cfg, xml, spec):
    from leaderboard.leaderboard_evaluator import RouteIndexer, RouteScenario
    from envs.carla_gym.core.obs_manager.birdview.map_cache import load_map_data

    indexer = RouteIndexer(str(xml), 1, '')
    routes = {}
    while indexer.peek():
        route = indexer.get_next_config()
        rid = int(route.name.split('_')[-1])
        if rid in routes or len(route.scenario_configs) != 1:
            raise ValueError(f'Invalid route {rid}')
        routes[rid] = route
    classes = {r.scenario_configs[0].type for r in routes.values()}
    missing = classes - RouteScenario.get_all_scenario_classes(None).keys()
    if len(routes) != 220 or missing:
        raise RuntimeError(f'Found {len(routes)} routes. Missing scenario types: {missing}')
    routes_json = cfg.get('routes_json', None)
    if routes_json:
        raw_rj = json.loads(Path(routes_json).expanduser().read_text())
        rj_items = raw_rj['routes'] if isinstance(raw_rj, dict) and 'routes' in raw_rj else raw_rj
        ids = [int(r['route_id'] if isinstance(r, dict) else r) for r in rj_items]
    else:
        ids = [int(i) for i in cfg.route_ids] or list(routes)
    if len(ids) != len(set(ids)) or not set(ids).issubset(routes):
        raise ValueError('route_ids must be unique route IDs from the XML')
    selected = set(ids)
    ids = [i for i in routes if i in selected]
    towns = Counter(routes[i].town for i in ids)
    print(f'Bench2Drive: {len(routes)} routes, {len(classes)} types. Selected {len(ids)}: {dict(towns)}')
    if spec.get('eval_track', 'MAP') != 'SENSORS':
        maps = ROOT / 'envs/carla_gym/core/obs_manager/birdview/maps'
        ppm = spec['observations'][cfg.ev_id]['birdview']['pixels_per_meter']
        for town in towns:
            load_map_data(maps / f'{town}.h5', ppm)
    return routes, ids


def read_record(path, route):
    data = json.loads(path.read_text())
    record, = data['_checkpoint']['records']
    if (data['entry_status'] != 'Finished' or record['route_id'] != route.name + '_rep0'
            or record['town_name'] != route.town or record['scenario_name'] != route.scenario_configs[0].name
            or not np.isfinite(list(record['scores'].values())).all()):
        raise RuntimeError(f'Invalid or mismatched route result: {path}')
    metric = path.parent.parent / 'metrics' / record['save_name'] / 'metric_info.json'
    if not metric.is_file() or not metric.stat().st_size:
        raise RuntimeError(f'Missing telemetry: {metric}')
    return record


def _load_agent_policy(manifest):
    import importlib.util
    spec = json.loads(Path(manifest).read_text())
    if str(ROOT / 'agent') not in sys.path:
        sys.path.insert(0, str(ROOT / 'agent'))
    agent_path = ROOT / spec.get('eval_agent', 'agent/hr_bench2drive_agent.py')
    mod_spec = importlib.util.spec_from_file_location('_eval_agent_mod', str(agent_path))
    agent_mod = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(agent_mod)
    policy, loaded_spec = agent_mod.load_policy(str(manifest))
    return policy, loaded_spec, agent_path


def run_shard(cfg, manifest, ids):
    """One process per port: CARLA's DataProvider and GameTime use module globals."""
    from contextlib import redirect_stdout, redirect_stderr
    from leaderboard.leaderboard_evaluator import LeaderboardEvaluator, RouteIndexer, StatisticsManager
    from leaderboard.utils import parked_vehicles
    from envs.carla_gym.utils.obstacles import reserve_parking, set_parked_visible

    class HREvaluator(LeaderboardEvaluator):
        def _setup_simulation(self, args):
            return client, cfg.timeout, tm

        def _load_and_wait_for_world(self, args, town):
            super()._load_and_wait_for_world(args, town)
            scene = args.scenario
            if town != 'Town15' or scene.type != 'ParkingExit':
                return
            # Town15 has baked-in cars in the slots reserved for the ego and two blockers.
            params = scene.other_parameters
            lane = self.world.get_map().get_waypoint(scene.trigger_points[0].location)
            park = lane.get_left_lane() if params['direction']['value'] == 'left' else lane.get_right_lane()
            front = park.next(float(params['front_vehicle_distance']['value']))[0]
            rear = park.previous(float(params['behind_vehicle_distance']['value']))[0]
            slots = [wp.transform for wp in (park, front, rear)]
            self.parked_ids = reserve_parking(self.world, slots)
            if self.parked_ids:
                self.world.tick()
                print(f'ParkingExit: reserved slots by hiding {len(self.parked_ids)} static cars')

        def _register_statistics(self, route_index, entry_status, crash_message=''):
            self.error = crash_message
            s = self.route_scenario
            if s and s.list_scenarios:
                self.scene = 'initialized'
            elif s and s.missing_scenario_configurations:
                self.scene = 'not_reached'
            else:
                self.scene = 'skipped'
            super()._register_statistics(route_index, entry_status, crash_message)

    out = manifest.parent
    with (out / f'worker_{cfg.port}.log').open('a', buffering=1) as log, \
            redirect_stdout(log), redirect_stderr(log):
        _, spec, agent_path = _load_agent_policy(manifest)
        indexer = RouteIndexer(spec['routes'], 1, ','.join(map(str, ids)))
        client = carla.Client('localhost', cfg.port)
        client.set_timeout(cfg.timeout)
        client.get_world().apply_settings(carla.WorldSettings(
            synchronous_mode=True, fixed_delta_seconds=1. / LeaderboardEvaluator.frame_rate,
            deterministic_ragdolls=True, spectator_as_ego=False, no_rendering_mode=cfg.no_rendering))
        tm = client.get_trafficmanager(cfg.port + 6000)
        tm.set_synchronous_mode(True)
        tm.set_hybrid_physics_mode(True)
        # RouteScenario filters these module-level parking lists in place.
        parking = {k: v for k, v in vars(parked_vehicles).items() if k.startswith('Town')}
        while indexer.peek():
            route = indexer.get_next_config()
            rid = int(route.name.split('_')[-1])
            dest = out / 'routes' / f'{rid}.json'
            if rid not in ids or dest.exists():
                raise RuntimeError(f'Unexpected or duplicate route {rid}')
            if route.town in parking:
                setattr(parked_vehicles, route.town, parking[route.town].copy())
            set_seed_everywhere(cfg.seed)
            args = SimpleNamespace(host='localhost', port=cfg.port, traffic_manager_port=cfg.port + 6000,
                                   traffic_manager_seed=cfg.seed, debug=0, timeout=cfg.timeout,
                                   scenario=route.scenario_configs[0],
                                   track=spec.get('eval_track', 'MAP'), record='', agent=str(agent_path),
                                   agent_config=str(manifest))
            # Use official scenario and statistics code without the GPU-wide cleanup in run().
            tmp = dest.with_suffix('.pending')
            stats = StatisticsManager(str(tmp), str(dest.with_suffix('.log')))
            runner = HREvaluator(args, stats)
            stats.save_progress(0, 1)
            route.index = 0
            runner.error = 'No statistics registered'
            runner.parked_ids = set()
            try:
                crashed = runner._load_and_run_scenario(args, route)
            finally:
                if runner.parked_ids:
                    set_parked_visible(runner.world, runner.parked_ids, True)
            # At 4000 ticks Bench2Drive scores an unfinished drive as Failed - TickRuntime.
            # Commit that record and keep this worker on its remaining routes.
            if crashed or runner.error not in ('', 'TickRuntime'):
                raise RuntimeError(f'Route {rid} not saved: {runner.error or "simulation interrupted"}')
            stats.save_progress(1, 1)
            stats.compute_global_statistics()
            stats.validate_and_write_statistics(runner.sensors_initialized, False)
            record = read_record(tmp, route)
            # Keep upstream scores unchanged, but never hide a skipped scenario.
            data = json.loads(tmp.read_text())
            data['_checkpoint']['records'][0]['scenario_status'] = runner.scene
            tmp.write_text(json.dumps(data, indent=2, allow_nan=False))
            tmp.replace(dest)
            print(f"[{cfg.port}] {rid} {route.town} {runner.scene} {record['status']} {record['scores']}",
                  file=sys.__stdout__, flush=True)


def drive(cfg, manifest, pending):
    import multiprocessing as mp
    import signal
    import time

    n = min(int(cfg.servers), len(pending))
    if n < 1 or len(cfg.train_envs) != 1 or cfg.kill_running:
        raise ValueError('Use servers>=1, one Bench2Drive preset and kill_running=false')
    envs = OmegaConf.create(OmegaConf.to_container(cfg.train_envs, resolve=True))
    envs[0].gpu = [envs[0].gpu[0]] * n
    server = CarlaServerManager(cfg.carla_sh_path, port=cfg.port, configs=envs,
                                extra_args=cfg.carla_extra_args, quality=cfg.carla_quality,
                                run_user=cfg.carla_run_user)
    shards = {env['port']: pending[i::n] for i, env in enumerate(server.env_configs)}
    children = {}
    retried = set()

    def launch(port):
        worker = SimpleNamespace(port=port, timeout=cfg.timeout, seed=cfg.seed, no_rendering=cfg.no_rendering)
        proc = mp.get_context('spawn').Process(target=run_shard, args=(worker, manifest, shards[port]))
        proc.start()
        children[port] = proc

    print('Evaluation routes by RPC port:', {p: len(ids) for p, ids in shards.items()}, flush=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        server.start(lambda s: _wait_carla_ready(s['port'], timeout=cfg.timeout,
                                                 check_running=server.check_running,
                                                 no_rendering=cfg.no_rendering))
        for port in shards:
            launch(port)
        while children:
            time.sleep(1)
            for port, proc in list(children.items()):
                if proc.is_alive():
                    try:
                        server.check_running(port)
                        continue
                    except ConnectionError:  # UE4 exited; do not wait for a blocked RPC timeout.
                        proc.terminate()
                proc.join()
                del children[port]
                todo = [i for i in shards[port] if not (manifest.parent / 'routes' / f'{i}.json').is_file()]
                if not todo:
                    continue
                if todo[0] in retried:
                    print(f'Worker {port} stopped. See worker_{port}.log and resume remaining routes.', flush=True)
                    continue
                retried.add(todo[0])
                shards[port] = todo
                print(f'Restarting only evaluation port {port} at route {todo[0]}', flush=True)
                server.restart(port)
                launch(port)
    finally:
        for proc in children.values():
            if proc.is_alive():
                proc.terminate()
            proc.join(timeout=5)
        server.stop()


def aggregate(out, routes, xml, bench):
    from statistics import mean
    records = []
    for rid, route in routes.items():
        path = out / 'routes' / f'{rid}.json'
        if path.is_file():
            records.append(read_record(path, route))

    def summarize(rows):
        # Same success criterion as tools/merge_route_json.py. Partial runs use their actual count.
        success = sum(r['status'] in ('Completed', 'Perfect') and
                      not any(v for k, v in r['infractions'].items() if k != 'min_speed_infractions')
                      for r in rows)
        return dict(n=len(rows), success=success, sr=success / len(rows),
                    ds=mean(r['scores']['score_composed'] for r in rows),
                    rc=mean(r['scores']['score_route'] for r in rows))

    if not records:
        return
    result = dict(complete=len(records) == 220, **summarize(records))
    result['by_town'] = {t: summarize([r for r in records if r['town_name'] == t])
                         for t in sorted({r['town_name'] for r in records})}
    for state in ('skipped', 'not_reached'):
        result[state] = [r['route_id'] for r in records if r.get('scenario_status') == state]
    if result['skipped']:
        print('WARNING: upstream skipped scenarios. Check these route IDs:', result['skipped'], flush=True)
    if result['complete']:
        # The upstream merger divides by 220 even on a subset, so call it only on the exact set.
        folder = out / 'routes'
        if {f.stem for f in folder.glob('*.json')} - {'merged'} != {str(i) for i in routes}:
            raise ValueError('Unexpected JSON in the route directory')
        runpy.run_path(str(bench / 'tools/merge_route_json.py'))['merge_route_json'](str(folder))
        merged = out / 'merged.json'
        (folder / 'merged.json').replace(merged)
        official = json.loads(merged.read_text())
        result.update(ds=official['driving score'], sr=official['success rate'])
        metrics = runpy.run_path(str(bench / 'tools/efficiency_smoothness_benchmark.py'))
        data, eff = metrics['read_from_json'](str(merged), str(out / 'metrics'))
        result['efficiency'] = mean(eff) if eff else None
        result['smoothness'] = mean(metrics['seg_compute_comfort_metric'](**x) for x in data)
        runpy.run_path(str(bench / 'tools/ability_benchmark.py'))['main'](
            SimpleNamespace(file=str(xml), result_file=str(merged)))
    (out / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    print(json.dumps(result), flush=True)


@hydra.main(config_path='configs', config_name='eval_bench2drive', version_base='1.1')
def main(cfg):
    bench = Path(cfg.bench_root).resolve()
    suite = cfg.train_envs[0].env_configs
    xml = Path(cfg.routes_xml).expanduser().resolve() if cfg.get('routes_xml') else bench / suite.route_file
    out, spec = pin_checkpoint(cfg, suite, xml)
    os.environ.update(CARLA_ROOT=str(Path(cfg.carla_sh_path).resolve().parent),
                      LEADERBOARD_ROOT=str(bench / 'leaderboard'),
                      SCENARIO_RUNNER_ROOT=str(bench / 'scenario_runner'),
                      SAVE_PATH=str(out / 'metrics'), IS_BENCH2DRIVE='True')
    sys.path[:0] = [str(ROOT / 'agent'), str(bench / 'leaderboard'),
                    str(bench / 'scenario_runner'), cfg.carla_python_api]
    os.chdir(bench)  # The official weather lookup uses leaderboard/data/weather.xml.
    # Policy loader resolved dynamically via _load_agent_policy(manifest).

    with (out / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = out / 'manifest.json'
        routes, ids = inspect_routes(cfg, xml, spec)
        if 'discorl_ckpt' in spec:
            spec['route_ids'] = ids
        if manifest.exists() and json.loads(manifest.read_text()) != spec:
            raise ValueError('Weights or configuration changed. Set a new eval_suffix.')
        if not manifest.exists():
            manifest.write_text(json.dumps(spec, indent=2))
        (out / 'routes').mkdir(exist_ok=True)
        print(f"Checkpoint: {spec['weights']} | output: {out}", flush=True)
        pending = []
        for rid in ids:
            path = out / 'routes' / f'{rid}.json'
            if path.exists():
                read_record(path, routes[rid])
            else:
                pending.append(rid)
        print(f'Pending {len(pending)}/{len(ids)} selected routes', flush=True)
        if cfg.check_only:
            _load_agent_policy(manifest)
            print('Agent weights loaded strictly. Evaluation mode, no exploration.', flush=True)
            return
        if pending:
            drive(cfg, manifest, pending)
        aggregate(out, routes, xml, bench)
        missing = [i for i in ids if not (out / 'routes' / f'{i}.json').is_file()]
        if missing:
            raise RuntimeError(f'Incomplete evaluation. Run the same command to resume {len(missing)} routes.')


if __name__ == '__main__':
    # Keep the regular Hydra discorl_ckpt=... spelling, and allow the CLI flag.
    if '--discorl-ckpt' in sys.argv:
        i = sys.argv.index('--discorl-ckpt')
        if i + 1 == len(sys.argv):
            raise SystemExit('--discorl-ckpt needs a file')
        sys.argv[i:i + 2] = ['discorl_ckpt=' + sys.argv[i + 1]]
    sys.argv[1:] = [a.replace('--discorl-ckpt=', 'discorl_ckpt=', 1) if a.startswith('--discorl-ckpt=')
                    else a for a in sys.argv[1:]]
    main()
