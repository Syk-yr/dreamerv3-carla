"""Write isolated eval_bench2drive test directories, pinning both checkpoint hashes."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(work, dest, track, checkpoint, base_config=None, frozen_time=False):
    if track == "MAP":
        if not base_config or frozen_time:
            raise ValueError("MAP requires v2 eval config and does not use frozen_time")
        cfg = json.loads(base_config.read_text())
        path = work / "oracle/calibrator.pt"
        key = "calibrator"
        source = json.loads((work / "oracle/complete.json").read_text())
        expected = source["teacher"]
    elif track == "SENSORS":
        cfg = {}
        key = "wm_distill"
        path = checkpoint
        source = torch.load(path, map_location="cpu", weights_only=True)["source"]
        expected = source["stage1"]
        checkpoint = work / "stage1.ckpt"
    else:
        raise ValueError(track)
    if digest(checkpoint) != expected:
        raise ValueError("wrong base checkpoint")
    cfg[key] = {"path": str(path.resolve()), "sha256": digest(path)}
    if track == "SENSORS":
        cfg[key]["evolve"] = not frozen_time
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "1.pt").symlink_to(checkpoint.resolve())
    (dest / "config.json").write_text(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("track", choices=["MAP", "SENSORS"])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--base-config", type=Path)
    parser.add_argument("--frozen-time", action="store_true")
    prepare(**vars(parser.parse_args()))
