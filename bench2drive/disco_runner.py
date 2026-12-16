"""Supervisor for the multi-environment DiscoRL launcher. All paths are repo-relative."""
import argparse
from collections import Counter
from contextlib import closing
import fcntl
import json
from multiprocessing.connection import Client
import os
from pathlib import Path
import random
import re
import signal
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

from bench2drive.tools.build_rl_train_routes import _sha256_file, assign_skill_family, partition_routes
from disco_metrics import DRIVING_STATUSES, append_jsonl, read_records, select_best, summarize, validate_record
from drivable import route_towns, validate_rasters

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RUNS = HERE / "runs/disco_rl"
DATA = REPO / "leaderboard/data"
MANIFEST = DATA / "bench2drive_rl_manifest.json"
EVALUATOR = REPO / "leaderboard/leaderboard/leaderboard_evaluator.py"
AGENTS = HERE / "b2d_agent"
SMOKE_TRAIN = ("15612", "3740")
SMOKE_DEV = ("5423", "3483")


def enabled(key, default=False):
    return os.environ.get(key, str(default)).lower() in ("yes", "true", "1", "y")


def write_json(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def pin_json(path, value):
    """Create or verify one immutable input, including simultaneous shards."""
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_file():
            if json.loads(path.read_text()) != value:
                raise ValueError(f"Cannot mix different inputs in {path.parent}")
        else:
            write_json(path, value)


def write_routes(path, routes):
    root = ET.Element("routes")
    root.extend(routes)
    ET.indent(root, space="   ")
    ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)


def route_ids(path):
    return [r.attrib["id"] for r in ET.parse(path).iterfind("route")]


def validate_suite(manifest, data_dir=DATA):
    if (manifest["backend"] != "carla_global_route_planner_1m"
            or manifest.get("corridor_check") != "bidirectional"
            or manifest["min_trigger_spacing_m"] < 35 or manifest["max_contiguous_overlap_m"] > 25
            or not manifest.get("opendrive_sha256")
            or manifest.get("trigger_distance_m") != 2.0 or manifest.get("trigger_yaw_deg") != 10.0):
        raise ValueError("Training requires the audited CARLA GlobalRoutePlanner suite")
    official = data_dir / "bench2drive220.xml"
    if _sha256_file(official) != manifest["test_sha256"]:
        raise ValueError("Official test set changed")
    split = {}
    for name in ("train", "dev"):
        path = REPO / manifest[name + "_xml"]
        if _sha256_file(path) != manifest[name + "_sha256"]:
            raise ValueError(f"Hash mismatch for {path}")
        ids = route_ids(path)
        if ids != manifest[name + "_route_ids"] or len(set(ids)) != len(ids):
            raise ValueError(f"Duplicate or mismatched IDs in {path}")
        split[name] = list(ET.parse(path).iterfind("route"))
    def skills(rows):
        return {r.find("scenarios/scenario").attrib["type"] for r in rows}
    train_ids, dev_ids = map(set, (manifest["train_route_ids"], manifest["dev_route_ids"]))
    if (train_ids & dev_ids or (train_ids | dev_ids) & set(route_ids(official))
            or len(dev_ids) != 20 or len(skills(split["dev"])) != 20
            or skills(split["train"]) != skills(ET.parse(official).iterfind("route"))
            or len(skills(split["train"])) != 44):
        raise ValueError("Training requires 44 skills, a disjoint dev20 and disjoint test IDs")
    return split


def validate_maps(manifest, routes, root, subset=""):
    folder = Path(root) / "CarlaUE4/Content/Carla/Maps"
    xodr = {p.stem: p for p in folder.rglob("*.xodr")}
    towns = route_towns(routes, subset)
    bad = [town for town in towns if town not in xodr or
           _sha256_file(xodr[town]) != manifest["opendrive_sha256"].get(town)]
    if bad:
        raise ValueError(f"Missing or changed OpenDRIVE maps {bad}. Check CARLA_ROOT and rebuild routes.")
    print(f"[routes] OpenDRIVE hashes match for {len(towns)} towns")


def validate_shards(manifest, num_envs):
    shards = manifest["env_xmls"]
    if manifest["num_envs"] != num_envs or len(shards) != num_envs:
        raise ValueError(f"Manifest has {manifest['num_envs']} shards, requested {num_envs}")
    ids = []
    for i, shard in enumerate(shards):
        path = REPO / shard["path"]
        rows = route_ids(path)
        if (shard["env_id"] != i or not rows or len(rows) != shard["num_routes"]
                or _sha256_file(path) != shard["sha256"]):
            raise ValueError(f"Corrupt route shard {path}")
        ids.extend(rows)
    if Counter(ids) != Counter(manifest["train_route_ids"]):
        raise ValueError("Worker routes do not cover the master XML exactly once")


def prepare_epoch(manifest, split, folder, num_envs, epoch, seed, smoke):
    folder.mkdir(parents=True, exist_ok=True)
    train, dev = split["train"], split["dev"]
    info = dict(manifest, epoch=epoch, shuffle_seed=seed + epoch - 1,
                num_envs=num_envs, env_xmls=[], smoke=smoke)
    if smoke:
        def selected(routes, ids):
            by_id = {r.get("id"): r for r in routes}
            rows = [by_id[key] for key in ids]
            if [r.get("town") for r in rows] != ["Town12", "Town13"]:
                raise ValueError("Smoke routes must cover Town12 and Town13")
            return rows
        train, dev = selected(train, SMOKE_TRAIN), selected(dev, SMOKE_DEV)
        for name, routes in (("train", train), ("dev", dev)):
            path = folder / f"smoke_{name}.xml"
            write_routes(path, routes)
            info[name + "_xml"] = str(path)
            info[name + "_sha256"] = _sha256_file(path)
            info[name + "_route_ids"] = route_ids(path)
            info[name + "_num_skills"] = len(routes)
        info["dev_skills"] = [r.find("scenarios/scenario").get("type") for r in dev]
        info.pop("train_median_arc_m", None)
        info.pop("train_max_arc_m", None)
    buckets = partition_routes(train, num_envs, info["shuffle_seed"])
    for i, routes in enumerate(buckets):
        path = folder / f"train_env{i}.xml"
        write_routes(path, routes)
        families = Counter(assign_skill_family(r.find("scenarios/scenario").get("type")) for r in routes)
        info["env_xmls"].append(dict(env_id=i, path=str(path), sha256=_sha256_file(path),
                                     num_routes=len(routes), families=dict(families)))
    validate_shards(info, num_envs)
    write_json(folder / "manifest.json", info)
    print(f"[epoch {epoch}] {len(train)} routes / {info['train_num_skills']} skills, "
          f"family counts by worker: {[s['families'] for s in info['env_xmls']]}")
    return info


def rpc(address, cmd, timeout=300):
    with closing(Client(address, family="AF_UNIX")) as conn:
        conn.send({"cmd": cmd})
        if not conn.poll(timeout):
            raise TimeoutError(f"Central server did not complete {cmd}")
        return conn.recv()


def spawn(command, log, env):
    print(f"[start] {log}")
    with log.open("a") as output:
        return subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT,
                                env={**os.environ, **env}, start_new_session=True)


def stop(proc, timeout=60):
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def merge_results(pairs, master_routes, output):
    """Recompute global statistics in master XML order, with one vote per route."""
    from leaderboard.leaderboard.utils.statistics_manager import StatisticsManager
    manager = StatisticsManager(str(output), str(output.with_suffix(".txt")))
    sensors = None
    for result, xml in pairs:
        read_records(result, xml)
        payload = json.loads(result.read_text())
        if sensors is not None and payload["sensors"] != sensors:
            raise ValueError("Sensor rigs differ between evaluation workers")
        sensors = payload["sensors"]
        manager.add_file_records(str(result))
    order = {f"RouteScenario_{key}_rep0": i for i, key in enumerate(route_ids(master_routes))}
    records = manager._results.checkpoint.records
    if len(records) != len(order) or {rec.route_id for rec in records} != set(order):
        raise ValueError("Mismatched or duplicate routes across workers")
    records.sort(key=lambda rec: order[rec.route_id])
    for i, rec in enumerate(records):
        rec.index = i
    manager.save_progress(len(records), len(records))
    manager.save_sensors(sensors)
    manager.compute_global_statistics()
    manager.validate_and_write_statistics(True, False)
    return read_records(output, master_routes)


def resume_prefix(result, routes):
    """Retain all valid outcomes. Only infrastructure failures may be retried."""
    if not result.exists() or result.stat().st_size == 0:
        return 0
    data = json.loads(result.read_text())
    expected = list(ET.parse(routes).iterfind("route"))
    ck = data["_checkpoint"]
    if ck["progress"][1] != len(expected) or len(ck["records"]) > len(expected):
        raise ValueError(f"Unexpected shard size in {result}")
    n = 0
    for route, record in zip(expected, ck["records"]):
        if record["route_id"] != f"RouteScenario_{route.get('id')}_rep0":
            raise ValueError(f"Cannot resume a changed shard: {result}")
        if record["status"] not in DRIVING_STATUSES:
            break
        validate_record(record, route)
        n += 1
    if n == len(expected):
        if data["entry_status"] != "Finished" or not ck["global_record"]:
            # The last valid route was written before a native teardown fault.
            from leaderboard.leaderboard.utils.statistics_manager import StatisticsManager
            manager = StatisticsManager(str(result), str(result.with_suffix(".txt")))
            manager.add_file_records(str(result))
            manager.save_sensors(data["sensors"])
            manager.save_progress(n, n)
            manager.compute_global_statistics()
            manager.validate_and_write_statistics(True, False)
        read_records(result, routes)
        return n
    if len(ck["records"]) > n:
        if any(r["status"] in DRIVING_STATUSES for r in ck["records"][n + 1:]):
            raise ValueError(f"Refusing to discard a valid driving outcome after a crash: {result}")
        result.rename(result.with_suffix(f".fault-{time.time_ns()}.json"))
    data.update(entry_status="Started", eligible=False, labels=[], values=[])
    ck.update(progress=[n, len(expected)], records=ck["records"][:n], global_record={})
    write_json(result, data)
    return n


def pinned_command(command, index):
    base = os.getenv("DISCO_PIN_BASE")
    if not base:
        return command
    width = int(os.getenv("DISCO_CORES", "6"))
    first = int(base) + index * int(os.getenv("DISCO_CPU_STEP", width))
    cores = list(range(first, first + width))
    if not cores or not set(cores) <= os.sched_getaffinity(0):
        raise ValueError(f"CPU range outside available affinity: {cores}")
    return ["taskset", "-c", f"{cores[0]}-{cores[-1]}", *command]


def native_crash(log, start):
    """Detect a dead UE4 server while the native client still waits for RPC."""
    with log.open("rb") as stream:
        stream.seek(max(start, log.stat().st_size - 4096))
        return b"Engine crash handling finished; re-raising signal" in stream.read()


def run_group(args, server, address, cfg_path, items, folder, evaluate):
    jobs = {}
    completed = []
    failures = {}
    exhausted = []
    limit = int(os.getenv("DISCO_RETRIES", "3"))
    watchdog = int(os.getenv("DISCO_STALL_SECONDS", "420"))

    def launch(item, retry=False):
        i, routes, name = item
        result = folder / f"{name}.json"
        log = folder / f"{name}.log"
        if result.exists() and not (retry or enabled("RESUME")):
            raise FileExistsError(f"Refusing to overwrite {result}. Use a fresh tag or resume.")
        done = resume_prefix(result, routes)
        if done == len(route_ids(routes)):
            completed.extend(read_records(result, routes))
            print(f"[complete] {name} verified {done} routes")
            return
        if retry:
            attempts = failures.get((name, done), 0) + 1
            failures[name, done] = attempts
            if attempts > limit:
                # A deterministic spawn error on one map must not discard
                # the other workers' active episodes. Fail before promotion.
                msg = f"{name} repeatedly failed after {done} valid routes. See {log}"
                exhausted.append(msg)
                print(f"[failed] {msg}", flush=True)
                return
            print(f"[retry] {name}, {done} valid routes kept, attempt {attempts}/{limit}")
            time.sleep(2)
        agent = "world4scorer_agent.py" if evaluate else "world4scorer_disco_agent.py"
        if evaluate and getattr(args, "released_agent", None):
            agent = args.released_agent  # absolute path, pinned and verified by disco_eval
        cmd = [sys.executable, "-X", "faulthandler", "-u", str(EVALUATOR), f"--routes={routes}", "--repetitions=1",
               "--track=SENSORS", f"--checkpoint={result}", f"--debug-checkpoint={folder}/{name}_live.txt",
               f"--agent={AGENTS/agent}", f"--agent-config={cfg_path}", f"--gpu-rank={args.gpu}",
               f"--port={args.port+i*10}", f"--traffic-manager-port={args.tm_port+i*10}", "--timeout=600"]
        if done:
            cmd.append("--resume=True")
        env = {"CUDA_VISIBLE_DEVICES": str(args.gpu) if evaluate else "",
               "DISCO_ENV_ID": str(i), "DISCO_SERVER_SOCK": "" if evaluate else address,
               "DISCO_TRAIN_ROLLOUT": "0" if evaluate else "1",
               "DISCO_FLOW_DORMANCY_GUARD": "1" if not evaluate or name.startswith("dev") else "0"}
        offset = log.stat().st_size if log.exists() else 0
        proc = spawn(pinned_command(cmd, i), log, env)
        jobs[name] = (proc, item, time.time(), offset)

    # Optional one-shot waits let ongoing reference evaluations release
    # CPU/GPU slots individually. No running simulator is stopped or reused.
    prior = os.getenv("DISCO_WAIT_PIDS", "").split(",") if not evaluate else []
    waiting = list(items)
    try:
        while jobs or waiting:
            for item in list(waiting):
                i = item[0]
                if i < len(prior) and prior[i]:
                    status = Path(f"/proc/{int(prior[i])}/status")
                    try:
                        if "State:\tZ" not in status.read_text():
                            continue
                    except FileNotFoundError:
                        pass
                launch(item)
                waiting.remove(item)
            if server is not None and server.poll() is not None:
                raise RuntimeError(f"Central server exited ({server.returncode})")
            for name, (proc, item, started, offset) in list(jobs.items()):
                log = folder / f"{name}.log"
                if proc.poll() is None:
                    quiet = time.time() - max(started, log.stat().st_mtime)
                    if quiet >= 3 and native_crash(log, offset):
                        print(f"[fault] {name} lost CARLA during an RPC")
                        stop(proc, 3)
                    elif watchdog and quiet >= watchdog:
                        print(f"[stall] {name} has not logged a tick for {watchdog}s")
                        stop(proc, 15)
                    else:
                        continue
                del jobs[name]
                if proc.returncode:
                    print(f"[exit] {name} rc={proc.returncode}, checking for completed routes")
                launch(item, retry=True)
            if jobs or waiting:
                time.sleep(1)
    finally:
        for proc, _, _, _ in jobs.values():
            stop(proc)
    if exhausted:
        raise RuntimeError("\n".join(exhausted))
    return completed


def evaluation_shards(routes, workers, suite):
    rows = list(ET.parse(routes).iterfind("route"))
    if suite != "test220":
        return partition_routes(rows, workers, 42)
    # Fixed, model-independent order. With five workers each shard
    # covers every skill once. Shorter runs must not report a 220 score.
    rng = random.Random(42)
    groups = {}
    for row in rows:
        groups.setdefault(row.find("scenarios/scenario").get("type"), []).append(row)
    if len(groups) != 44 or {len(g) for g in groups.values()} != {5}:
        raise ValueError("Expected five test routes per skill")
    shards = [[] for _ in range(workers)]
    start = 0
    for key in sorted(groups):
        group = groups[key]
        rng.shuffle(group)
        for row in group:
            shards[start % workers].append(row)
            start += 1
    for shard in shards:
        rng.shuffle(shard)
    return shards


def evaluate_suite(args, cfg_path, routes, folder, name, server=None):
    workers = min(args.num_envs, len(route_ids(routes)))
    signature = dict(checkpoint=_sha256_file(Path(json.loads(cfg_path.read_text())["ckpt"])),
                     config=_sha256_file(cfg_path), routes=_sha256_file(routes), workers=workers,
                     split_seed=42, track="SENSORS", repetitions=1)
    if name == "test220":
        source = getattr(args, "released_agent", None) or AGENTS / "world4scorer_agent.py"
        signature.update(split="skill_round_robin", agent_sha256=_sha256_file(Path(source)))
    mark = folder / f"{name}_inputs.json"
    pin_json(mark, signature)
    output = folder / f"{name}.json"
    if workers == 1:
        return run_group(args, server, "", cfg_path, [(0, routes, name)], folder, True)
    shards = evaluation_shards(routes, workers, name)
    single = getattr(args, "shard_index", None)
    items = []
    for i, rows in enumerate(shards):
        if single is not None and i != single:
            continue
        path = folder / f"{name}{i}.xml"
        write_routes(path, rows)
        items.append((i, path, f"{name}{i}"))
    run_group(args, server, "", cfg_path, items, folder, True)
    if single is not None:
        return None
    if signature["checkpoint"] != _sha256_file(Path(json.loads(cfg_path.read_text())["ckpt"])):
        raise RuntimeError("Evaluated checkpoint changed during evaluation")
    return merge_results([(folder / f"{tag}.json", part) for _, part, tag in items], routes, output)


def run_workers(args, server, address, cfg_path, info, folder, evaluate=False):
    if evaluate:
        dev_path = REPO / info["dev_xml"]
        if _sha256_file(dev_path) != info["dev_sha256"]:
            raise ValueError("Dev routes changed after training started")
        dev_args = argparse.Namespace(**vars(args))
        dev_args.num_envs = 1 if info["smoke"] else int(os.getenv("DEV_WORKERS", args.num_envs))
        return evaluate_suite(dev_args, cfg_path, dev_path, folder, "dev", server)
    validate_shards(info, args.num_envs)
    items = [(s["env_id"], Path(s["path"]), f"env{s['env_id']}") for s in info["env_xmls"]]
    return run_group(args, server, address, cfg_path, items, folder, False)


def run(args, root):
    cfg = json.loads((AGENTS / "disco_config.json").read_text())
    if os.getenv("DISCO_PROFILE"):
        cfg.update(json.loads(Path(os.environ["DISCO_PROFILE"]).read_text()))
    smoke = enabled("DISCO_SMOKE")
    if smoke and (args.num_envs != 2 or args.epochs != 1):
        raise ValueError("Use run_b2d_disco_smoke.sh for two-map smoke checks")
    if args.epochs < 1 or args.num_envs < 1:
        raise ValueError("EPOCHS and NUM_ENVS must be positive")
    if enabled("REBUILD_ROUTES") or not MANIFEST.exists():
        subprocess.run([sys.executable, str(HERE / "tools/build_rl_train_routes.py"),
                        "--num-envs", str(args.num_envs)], check=True)
    manifest = json.loads(MANIFEST.read_text())
    split = validate_suite(manifest)
    try:
        validate_shards(manifest, args.num_envs)
    except (OSError, KeyError, ET.ParseError, ValueError) as exc:
        print(f"[routes] {exc}. Repartitioning from the verified master for every epoch.")
    if enabled("RESUME") and (root / "config.json").is_file():
        old_cfg = json.loads((root / "config.json").read_text())
        if old_cfg.get("num_envs") != args.num_envs or old_cfg.get("shuffle_seed", 42) != args.seed:
            raise ValueError("Reusing worker results requires identical worker count and shuffle seed")
    active = root / "active_manifest.json"
    metrics = root / "metrics.jsonl"
    if args.checkpoint != "-":
        cfg["ckpt"] = args.checkpoint
    elif os.getenv("CKPT_PATH"):
        cfg["ckpt"] = os.environ["CKPT_PATH"]
    target = Path(os.getenv("SAVE_CKPT", str(RUNS / f"w4s_disco_{args.tag}.ckpt"))).resolve()
    resume = enabled("TRAIN_RESUME")
    if not resume and not enabled("DRY_RUN") and (target.exists() or metrics.exists()):
        raise FileExistsError("Training outputs exist. Choose a new tag/save path or set TRAIN_RESUME=1.")
    if enabled("RESUME") and not resume:
        raise ValueError("Worker resume requires TRAIN_RESUME=1 to restore the matching learner")
    if resume and not target.is_file():
        raise FileNotFoundError(f"TRAIN_RESUME=1 but {target} is missing")
    if target == Path(cfg["ckpt"]).resolve() and not resume:
        raise ValueError("Save to a different path from the initial model")
    cfg.update(num_envs=args.num_envs, shuffle_seed=args.seed, resume=resume, save_ckpt=str(target), routes_manifest=str(active),
               metrics_jsonl=str(metrics), warmup_steps=int(os.getenv("WARMUP_STEPS", cfg["warmup_steps"])),
               eval_every_epochs=int(os.getenv("EVAL_EVERY_EPOCHS", cfg["eval_every_epochs"])))
    if cfg["eval_every_epochs"] < 0:
        raise ValueError("EVAL_EVERY_EPOCHS must be >= 0")
    for key in ("ckpt", "vocab_npz", "disco_ckpt"):
        if not Path(cfg[key]).is_file():
            raise FileNotFoundError(f"Missing {key}: {cfg[key]}")
    cfg_path = root / "config.json"
    previous = root / "completed.json"
    start = 1
    if resume and previous.is_file():
        old = json.loads(previous.read_text())
        if old["train_sha256"] != manifest["train_sha256"] or old["smoke"] != smoke:
            raise ValueError("Cannot resume with a different training suite")
        start = old["epoch"] + 1
        cfg["completed_step"] = old["step"]
    if args.num_envs < 1 or int(os.getenv("DEV_WORKERS", args.num_envs)) < 1:
        raise ValueError("Worker counts must be positive")
    print(f"[run] {sys.executable}, tag={args.tag}, epochs={start}..{args.epochs}, warmup={cfg['warmup_steps']}")
    if start > args.epochs:
        print("Requested epochs already complete.")
        return
    if enabled("DRY_RUN"):
        root = root / "preflight"
        root.mkdir(exist_ok=True)
        cfg_path = root / "config.json"
    # Generate an isolated set per epoch even when a valid static partition exists.
    epochs = {}
    for epoch in range(start, args.epochs + 1):
        folder = root / f"epoch_{epoch:03d}"
        epochs[epoch] = prepare_epoch(manifest, split, folder, args.num_envs, epoch, args.seed, smoke)
    cfg["expected_train_sha256"] = epochs[start]["train_sha256"]
    active_paths = [s["path"] for s in epochs[start]["env_xmls"]]
    validate_maps(manifest, active_paths + [REPO / epochs[start]["dev_xml"]], os.environ["CARLA_ROOT"])
    validate_rasters(cfg["drivable_dir"], active_paths)
    import carla
    version = (Path(os.environ["CARLA_ROOT"]) / "VERSION").read_text().strip()
    if carla.Client("127.0.0.1", args.port, 1).get_client_version() != version:
        raise RuntimeError(f"Please activate plan (requires carla=={version})")
    write_json(cfg_path, cfg)
    if enabled("DRY_RUN"):
        print(f"[preflight] verified {root}")
        return
    write_json(active, epochs[start])
    address = os.getenv("SOCK_PATH", f"/tmp/disco_{args.tag}_{os.getpid()}.sock")
    if Path(address).exists():
        raise FileExistsError(f"Socket already in use: {address}")
    server = spawn([sys.executable, "-u", str(HERE / "disco_multi_env_server.py"),
                    "--config", str(cfg_path), "--socket", address], root / "central.log",
                   {"CUDA_VISIBLE_DEVICES": str(args.gpu),
                    "PYTORCH_CUDA_ALLOC_CONF": os.getenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")})
    try:
        deadline = time.monotonic() + 180
        while not Path(address).is_socket():
            if server.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"Central server failed to start. See {root}/central.log")
            time.sleep(0.5)
        step = rpc(address, "ping", 30)["step"]
        for epoch, info in epochs.items():
            folder = root / f"epoch_{epoch:03d}"
            write_json(active, info)
            if cfg.get("dense"):
                phase = rpc(address, "begin_epoch", 30)
                expected = cfg["dense"]["start_epoch"]
                if phase["epoch"] != epoch or phase["dense"] != (0 < expected <= epoch):
                    raise RuntimeError(f"Central server did not confirm the requested training phase: {phase}")
                print(f"[epoch {epoch}] dense={phase['dense']} step={phase['step']}")
                write_json(folder / "phase.json", dict(phase, config=cfg["dense"]))
            rows = run_workers(args, server, address, cfg_path, info, folder)
            last = step
            step = rpc(address, "flush")["step"]
            if step == last and not enabled("RESUME"):
                raise RuntimeError("No learner updates received during epoch")
            summary = dict(kind="train", epoch=epoch, step=step, smoke=smoke, **summarize(rows))
            if resume and last == step and metrics.exists():
                previous_train = [row for line in metrics.read_text().splitlines() if line.strip()
                                  and (row := json.loads(line))["kind"] == "train" and row["epoch"] == epoch]
                if previous_train and any(previous_train[-1].get(k) != v for k, v in summary.items()):
                    raise RuntimeError("Resumed epoch disagrees with its recorded training summary")
                if not previous_train:
                    append_jsonl(metrics, summary)
            else:
                append_jsonl(metrics, summary)
            print(f"[epoch {epoch}] train DS={summary['driving_score']} step={step} -> {target}")
            if enabled("SAVE_EPOCH_MODELS", True):
                # The central writer always replaces the file atomically.
                # Hard-link a stable per-epoch snapshot if on the same device.
                archive = folder / "model.ckpt"
                if not archive.exists():
                    try:
                        os.link(target, archive)
                    except OSError:
                        import shutil
                        shutil.copyfile(target, archive)
            interval = cfg["eval_every_epochs"]
            if interval and (epoch % interval == 0 or (cfg["eval_at_end"] and epoch == args.epochs)):
                eval_cfg = folder / "eval_config.json"
                write_json(eval_cfg, {"ckpt": str(target), "use_disco_residual": True})
                rows = run_workers(args, server, address, eval_cfg, info, folder, evaluate=True)
                promoted = False
                if not smoke:
                    promoted = select_best(root, target, folder / "dev.json", REPO / info["dev_xml"],
                                           manifest, step, epoch)
                summary = dict(kind="dev", epoch=epoch, step=step, smoke=smoke, best=promoted, **summarize(rows))
                append_jsonl(metrics, summary)
                print(f"[epoch {epoch}] dev routes={len(rows)} DS={summary['driving_score']} best={promoted}")
            write_json(previous, dict(epoch=epoch, step=step, smoke=smoke, train_sha256=manifest["train_sha256"]))
        rpc(address, "shutdown")
        if server.wait(timeout=120):
            raise RuntimeError("Central server failed to shut down cleanly")
    finally:
        stop(server, 120)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("num_envs", type=int)
    ap.add_argument("gpu", type=int)
    ap.add_argument("tag")
    ap.add_argument("checkpoint")
    args = ap.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", args.tag):
        ap.error("Use a simple experiment tag")
    args.epochs = int(os.getenv("EPOCHS", "3"))
    args.seed = int(os.getenv("SHUFFLE_SEED", "42"))
    args.port = int(os.getenv("BASE_PORT", "2000"))
    args.tm_port = int(os.getenv("BASE_TM_PORT", "8000"))
    root = RUNS / args.tag
    root.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if args.num_envs > 0 and (not 1 <= args.port <= 65533 - 10 * (args.num_envs - 1)
                              or not 1 <= args.tm_port <= 65535 - 10 * (args.num_envs - 1)):
        ap.error("Invalid CARLA/TM port range")
    with (root / "run.lock").open("w") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args, root)


if __name__ == "__main__":
    main()
