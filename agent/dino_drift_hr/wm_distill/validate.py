"""Compare full and frozen-time maps on identical cached S1 proposals."""

import argparse
import json
from pathlib import Path

import torch

from .phase1 import Cache, validate
from .student import STBEVScorer


def compare(work, runs, batch):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = Cache(work, dev)
    model = STBEVScorer().to(dev).eval()
    result = {}
    for name in runs:
        checkpoint = torch.load(
            work / name / "best.pt", map_location=dev, weights_only=True
        )
        if checkpoint["source"] != json.loads(
            (work / "oracle/complete.json").read_text()
        ):
            raise ValueError("different teacher cache")
        model.load_state_dict(checkpoint["state"])
        result[name] = {
            "pool": checkpoint["pool"],
            "epoch": checkpoint["metrics"]["epoch"],
            "full": validate(model, cache, batch),
            "frozen_time": validate(model, cache, batch, evolve=False),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args()
    print(
        json.dumps(compare(args.work, args.runs, args.batch), indent=2, allow_nan=False)
    )
