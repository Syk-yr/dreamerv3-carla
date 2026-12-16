#!/usr/bin/env python3
"""Evaluate one fixed greedy policy on dev20 or the untouched Bench2Drive-220."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import sys
import xml.etree.ElementTree as ET

from disco_metrics import read_records, summarize
from disco_runner import (DATA, MANIFEST, REPO, RUNS, _sha256_file, enabled,
                          evaluate_suite, pin_json, route_ids, validate_maps, write_json)

TEST_SHA256 = "ffff24b3a2b8584632730fb42de7cb6036af780c3952cfef08ee8cf96a712f88"


RELEASE_AGENT = "d93dfa9e2207ae576b9d96cedb20690e6f61d972ff2ad7fa97ff32214a981590"
RELEASE_MODEL = "ed3f61a9ac850627c07bbf1d37cc0a9e123d5b41a9c1cecefe820644e14aff5b"


def suite_path(suite, manifest):
    test = suite == "test220"
    path = DATA / "bench2drive220.xml" if test else REPO / manifest["dev_xml"]
    keys = route_ids(path)
    expected = manifest["test_sha256" if test else "dev_sha256"]
    if _sha256_file(path) != expected or (test and expected != TEST_SHA256):
        raise ValueError(f"Unaudited route file: {path}")
    if len(keys) != len(set(keys)) or len(keys) != (220 if test else 20):
        raise ValueError(f"Incomplete or duplicate route set: {path}")
    if test:
        skills = {r.find("scenarios/scenario").get("type") for r in ET.parse(path).iterfind("route")}
        if len(skills) != 44 or set(keys).intersection(manifest["train_route_ids"] + manifest["dev_route_ids"]):
            raise ValueError("Skill coverage or test isolation check failed")
    elif keys != manifest["dev_route_ids"]:
        raise ValueError("Dev20 differs from manifest")
    return path


def write_report(folder, name, routes, ckpt_sha):
    """Return route-weighted scores after validating every route, including failures."""
    result = folder / f"{name}.json"
    rows = read_records(result, routes)
    summary = summarize(rows)
    skills = sorted({row["skill"] for row in rows})
    summary.update(suite=name, routes_sha256=_sha256_file(routes),
                   checkpoint_sha256=ckpt_sha, result_sha256=_sha256_file(result),
                   by_skill={key: summarize([r for r in rows if r["skill"] == key])
                             for key in skills})
    for group in summary["by_skill"].values():
        group.pop("by_family")
    write_json(folder / "summary.json", summary)
    infractions = sorted({key for r in rows for key in r["infractions"]})
    with (folder / "routes.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["route_id", "town", "family", "skill", "status", "driving_score",
                         "route_completion", "penalty", "duration_game", "duration_system", *infractions])
        for r in rows:
            writer.writerow([r["route_id"], r["town_name"], r["family"], r["skill"], r["status"],
                             r["scores"]["score_composed"], r["scores"]["score_route"],
                             r["scores"]["score_penalty"], r["meta"]["duration_game"],
                             r["meta"]["duration_system"], *(len(r["infractions"].get(k, [])) for k in infractions)])
    if name == "test220":
        # Format used by the Bench2Drive tools. Shard JSONs and configs must
        # never be mixed together in a wildcard merge.
        if len(rows) != 220:
            raise ValueError("A partial result has no Bench2Drive-220 score")
        recorded = json.loads(result.read_text())["_checkpoint"]["records"]
        clean = [{k: v for k, v in r.items() if k != "index"} for r in recorded]
        write_json(folder / "merged.json", {
            "_checkpoint": {"records": sorted(clean, key=lambda r: r["route_id"], reverse=True)},
            "driving score": sum(r["scores"]["score_composed"] for r in clean) / 220,
            "success rate": summary["success_rate"], "eval num": len(rows),
        })
    return summary


def evaluate(args, folder):
    manifest = json.loads(MANIFEST.read_text())
    routes = suite_path(args.suite, manifest)
    ckpt = Path(args.checkpoint).resolve(strict=True)
    ckpt_sha = _sha256_file(ckpt)
    if ckpt.name == "best.ckpt" and (ckpt.parent / "best.json").exists():
        selection = json.loads((ckpt.parent / "best.json").read_text())
        if (selection["checkpoint_sha256"] != ckpt_sha or selection["dev_sha256"] != manifest["dev_sha256"]
                or selection["routes"] != 20):
            raise ValueError("best.ckpt does not match the dev20 selection record")
    if args.released_agent:
        path = Path(args.released_agent).resolve(strict=True)
        if _sha256_file(path) != RELEASE_AGENT or ckpt_sha != RELEASE_MODEL:
            raise ValueError("Expected the published route-point agent and epoch-14 model")
        args.released_agent = str(path)
    cfg = {"ckpt": str(ckpt), "use_disco_residual": not bool(args.released_agent)}
    cfg_path = folder / "config.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text()) != cfg:
        raise ValueError("Use a separate evaluation tag for each model")
    validate_maps(manifest, [routes], os.environ["CARLA_ROOT"])
    print(f"[{args.suite}] ckpt={ckpt}, sha256={ckpt_sha}, workers={args.num_envs}, "
          f"routes={routes}, sha256={_sha256_file(routes)}")
    if enabled("DRY_RUN"):
        return
    pin_json(cfg_path, cfg)
    rows = evaluate_suite(args, cfg_path, routes, folder, args.suite)
    if _sha256_file(ckpt) != ckpt_sha:
        raise ValueError("Model changed during evaluation")
    if rows is None:
        print(f"Validated shard {args.shard_index}. Full-suite report pending.")
        return
    summary = write_report(folder, args.suite, routes, ckpt_sha)
    print(f"[{args.suite}] n={summary['routes']} DS={summary['driving_score']:.6f} "
          f"SR={summary['success_rate']:.2%} RC={summary['route_completion']:.4f} -> {folder}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint")
    ap.add_argument("num_envs", type=int)
    ap.add_argument("gpu", type=int)
    ap.add_argument("tag")
    ap.add_argument("--suite", choices=("test220", "dev20"), default="test220")
    ap.add_argument("--released-agent", default=os.getenv("B2D_RELEASE_AGENT"))
    ap.add_argument("--shard-index", type=int, default=os.getenv("EVAL_SHARD_INDEX"))
    args = ap.parse_args()
    if args.shard_index is not None and (args.suite != "test220" or args.num_envs < 2 or
                                         not 0 <= args.shard_index < min(args.num_envs, 220)):
        ap.error("A single shard requires a valid index for multi-worker test220")
    args.port = int(os.getenv("BASE_PORT", "2910"))
    args.tm_port = int(os.getenv("BASE_TM_PORT", "8910"))
    if args.num_envs < 1 or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", args.tag):
        ap.error("Use a positive worker count and a simple output tag")
    if (not 1 <= args.port <= 65533 - 10 * (args.num_envs - 1)
            or not 1 <= args.tm_port <= 65535 - 10 * (args.num_envs - 1)):
        ap.error("Invalid CARLA/TM port range")
    folder = RUNS / args.tag / args.suite
    folder.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    with (folder / "run.lock").open("w") as lock:
        single = args.shard_index
        fcntl.flock(lock.fileno(), (fcntl.LOCK_EX if single is None else fcntl.LOCK_SH) | fcntl.LOCK_NB)
        if single is None:
            evaluate(args, folder)
        else:
            # The first shard establishes the immutable signature. Once
            # present, different shards can run independently on free slots.
            with (folder / f"shard{single}.lock").open("w") as part:
                fcntl.flock(part.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                evaluate(args, folder)


if __name__ == "__main__":
    main()
