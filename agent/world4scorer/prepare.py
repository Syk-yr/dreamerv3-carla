"""Extract just the tensors of the known B2D route-TP epoch-14 release, offline.

The upstream PyTorch archive has two top-level entries: state_dict, then cfg.
The latter contains pickle globals from the original training environment.
The exact file digest pins this specific archive layout. Arbitrary checkpoints
must be converted by their own trusted export tools.
"""
import argparse
import hashlib
import io
import os
from pathlib import Path
import pickletools
from tempfile import TemporaryDirectory
import zipfile

import torch

RELEASE = "ed3f61a9ac850627c07bbf1d37cc0a9e123d5b41a9c1cecefe820644e14aff5b"
SOURCE = Path("/root/autodl-tmp/w4s_b2d_route_tp_ep14.ckpt")
DESTINATION = SOURCE.parent / "HR-discorl/weights/w4s_b2d_route_tp_ep14_stripped.ckpt"


def extract(source):
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != RELEASE:
        raise ValueError("Expected the original World4Scorer B2D route-TP epoch-14 archive")
    stream = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(raw)) as src, zipfile.ZipFile(stream, "w") as dst:
        for name in src.namelist():
            data = src.read(name)
            if name.endswith("/data.pkl"):
                end = next(i for op, v, i in pickletools.genops(data)
                           if op.name == "BINUNICODE" and v == "cfg")
                # Close the outer dictionary and stop before any configuration objects.
                data = data[:end] + b"u."
            dst.writestr(name, data)
    stream.seek(0)
    state = torch.load(stream, map_location="cpu", weights_only=True)["state_dict"]
    if len(state) != 431 or not all(torch.isfinite(v).all() for v in state.values()):
        raise ValueError("Incomplete or nonfinite release tensors")
    return dict(state)


def verify(state, path):
    loaded = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    if state.keys() != loaded.keys() or not all(
            x.dtype == loaded[k].dtype and torch.equal(x, loaded[k]) for k, x in state.items()):
        raise ValueError(f"Different state_dict already exists at {path}")


def prepare(source, target):
    state = extract(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        verify(state, target)
    else:
        with TemporaryDirectory(dir=target.parent) as folder:
            path = Path(folder) / target.name
            torch.save({"state_dict": state}, path)
            verify(state, path)
            os.link(path, target)  # Publish once. Never replace an existing base checkpoint.
    print(f"{len(state)} verified tensors  {hashlib.sha256(target.read_bytes()).hexdigest()}  {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=SOURCE)
    parser.add_argument("target", nargs="?", type=Path, default=DESTINATION)
    args = parser.parse_args()
    prepare(args.source, args.target)
