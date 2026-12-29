"""Build aligned teacher targets and calibrate on training routes only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from agent.dino_drift_hr.physical_metrics import (
    PHYS_METRIC_NAMES,
    label_candidates_physical,
)
from agent.hr_v3.b2d_bev_agent import load_policy
from agent.hr_v3.dataset import HRv3BEVDataset

from .oracle import Calibrator, query


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_batch(root, arrays, i, n, **values):
    for name, v in values.items():
        v = v.half().cpu().numpy()
        if not np.isfinite(v).all():
            raise ValueError(f"nonfinite {name} at {i}")
        if name not in arrays:
            arrays[name] = np.lib.format.open_memmap(
                root / f"{name}.npy", mode="w+", dtype=v.dtype, shape=(n, *v.shape[1:])
            )
        arrays[name][i : i + len(v)] = v


@torch.no_grad()
def build(w, teacher, device, bs):
    cache, root = w / "s1", w / "oracle"
    root.mkdir(exist_ok=False)
    meta = json.loads((cache / "meta.json").read_text())
    if meta["nan_batches"] or meta["ckpt_sha256"] != sha(w / "stage1.ckpt"):
        raise ValueError("invalid Stage-1 cache or checkpoint")
    manifest = root / "source.json"
    manifest.write_text(
        json.dumps(
            {
                "weights": str(teacher.resolve()),
                "stage1": meta["ckpt_sha256"],
                "teacher": sha(teacher),
                "samples": sha(w / "processed/samples.jsonl"),
            }
        )
    )
    net, _ = load_policy(str(manifest))
    ds = HRv3BEVDataset(str(w / "processed"))
    data = ds._data
    idx = np.load(cache / "sample_idx.npy")
    val = np.load(cache / "is_val.npy")
    if not (
        np.array_equal(idx, np.flatnonzero(data["ok"]))
        and np.array_equal(idx[~val], ds.idx)
    ):
        raise ValueError("Stage-1 and HR-v3 splits disagree")
    lookup = {}
    previous = np.load(cache / "prev_cache_idx.npy")
    if len(previous) != len(idx):
        raise ValueError("temporal cache length mismatch")
    for pos, row_id in enumerate(idx):
        r = data["rows"][row_id]
        clip, t = r["clip"], int(r["t"])
        if previous[pos] != lookup.get((clip, t - 5), -1):
            raise ValueError(f"invalid predecessor for {clip} at {t}")
        lookup[clip, t] = pos
    props = np.load(cache / "candidates.npy", mmap_mode="r")
    arrays = {}
    n = len(idx)
    for i in range(0, n, bs):
        rows = idx[i : i + bs]

        def get(k, rows=rows):
            return torch.as_tensor(data[k][rows], device=device)

        cur, mask, gt = get("agent_cur").float(), get("agent_cur_mask"), get("fut")
        x, paths, out, bev = query(
            net,
            get("bev_bits"),
            get("ego"),
            cur,
            mask,
            torch.tensor(props[i : i + bs], device=device, dtype=torch.float),
        )
        labels = label_candidates_physical(
            paths, get("boxes"), get("bmask"), gt, get("drivable")
        )
        phys = torch.stack([labels[k] for k in PHYS_METRIC_NAMES], -1).clamp(0, 1)
        ade = (paths[..., :2] - gt[:, None, :, :2]).norm(dim=-1).mean(-1)
        stop = (gt[:, -1, :2].norm(dim=-1, keepdim=True) < 1.5).float()
        save_batch(
            root,
            arrays,
            i,
            n,
            x=x,
            paths=paths,
            phys=phys,
            ade=ade,
            bev=bev,
            stop=0.6 * stop + 0.4 * out["stop_logit"].sigmoid(),
            future=out["pred_agent_fut"],
            cur=cur,
            mask=mask,
            ego=get("ego"),
        )
        if i % (bs * 50) == 0:
            print("cached", i + len(rows), "/", n, flush=True)
    for arr in arrays.values():
        arr.flush()
    (root / "complete.json").write_text(manifest.read_text())


def calibrate(w, device):
    root = w / "oracle"
    if (root / "source.json").read_bytes() != (root / "complete.json").read_bytes():
        raise ValueError("incomplete cache")
    x, gt, ade = [
        torch.tensor(np.load(root / f"{k}.npy"), device=device, dtype=torch.float)
        for k in ("x", "phys", "ade")
    ]
    val = torch.tensor(np.load(w / "s1/is_val.npy"), device=device)
    train = torch.where(~val)[0]
    model = Calibrator().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)

    def loss(rows):
        z = model(x[rows])
        phys = F.binary_cross_entropy_with_logits(z[..., :5], gt[rows])
        rank = F.cross_entropy(z[..., 5], (-2 * ade[rows]).softmax(-1))
        return phys + 0.25 * rank

    best = float("inf")
    for epoch in range(6):
        if epoch:
            for ids in train[torch.randperm(len(train), device=device)].split(256):
                opt.zero_grad(set_to_none=True)
                loss(ids).backward()
                opt.step()
        with torch.no_grad():
            score = loss(val).item()
            print("epoch", epoch, "val_loss", score, flush=True)
            if score < best:
                torch.save(model.state_dict(), root / "calibrator.pt")
                best = score
    model.load_state_dict(torch.load(root / "calibrator.pt", weights_only=True))
    with torch.no_grad():
        logits = torch.cat([model(b) for b in x.split(512)])
        save_batch(root, {}, 0, len(x), logits=logits)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("work", type=Path)
    ap.add_argument("teacher", type=Path)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--calibrate-only", action="store_true")
    args = ap.parse_args()
    torch.manual_seed(42)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not args.calibrate_only:
        build(args.work, args.teacher, dev, args.batch)
    calibrate(args.work, dev)
