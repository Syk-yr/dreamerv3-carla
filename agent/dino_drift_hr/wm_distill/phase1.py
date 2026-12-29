"""Phase 1. Route-disjoint offline training and validation, frozen Stage-1 cameras."""

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .oracle import grid
from .student import STBEVScorer, utility


def history_indices(prev, val):
    rows = np.arange(len(prev))
    if not (
        len(val) == len(prev)
        and np.all((prev >= -1) & (prev < rows))
        and np.all((prev < 0) | (val[prev] == val))
    ):
        raise ValueError("invalid temporal cache or train/validation leakage")
    chain = [rows]
    for _ in range(3):
        p = prev[chain[-1]]
        chain.append(np.where(p < 0, chain[-1], p))
    return np.stack(chain[::-1], 1)


class Cache:
    def __init__(self, w, device):
        root = w / "oracle"
        if (root / "complete.json").read_bytes() != (root / "source.json").read_bytes():
            raise ValueError("incomplete oracle")

        def load(folder, key):
            return np.load(folder / f"{key}.npy", mmap_mode="r")

        val = load(w / "s1", "is_val")
        self.train = torch.tensor(np.flatnonzero(~val), device=device)
        self.val = torch.tensor(np.flatnonzero(val), device=device)
        self.index = torch.tensor(
            history_indices(load(w / "s1", "prev_cache_idx"), val), device=device
        )
        self.scene = torch.tensor(load(w / "s1", "scene"), device=device)
        self.data = {
            k: torch.tensor(load(root, k), device=device)
            for k in (
                "paths",
                "phys",
                "ade",
                "bev",
                "logits",
                "future",
                "mask",
                "cur",
                "stop",
                "ego",
            )
        }
        self.data["base"] = torch.tensor(load(root, "x")[..., :6], device=device)
        self.data["risk"] = torch.tensor(load(root, "x")[..., 6:10], device=device)
        self.data["anchor"] = torch.tensor(load(w / "s1", "phys_probs"), device=device)
        if not np.array_equal(
            load(w / "s1", "candidates"), load(root, "paths")[:, :20]
        ):
            raise ValueError("candidate cache mismatch")

    def batch(self, idx):
        batch = {k: v[idx].float() for k, v in self.data.items()}
        batch["history"] = self.scene[self.index[idx]].float()
        return batch


def occupancy(batch):
    """Binary vehicle/walker center occupancy at 1,2,3,4 seconds in current ego frame."""
    points = batch["future"][:, :, 1::2, :2].transpose(1, 2)
    xy = ((grid(points) + 1) * 15.5).round().long()
    ok = ((xy >= 0) & (xy < 32)).all(-1) & batch["mask"][:, None].bool()
    channel = (batch["cur"][:, None, :, 9] > 0.5).long()
    idx = channel * 1024 + xy[..., 1] * 32 + xy[..., 0]
    counts = points.new_zeros((len(points), 4, 2048))
    counts.scatter_add_(2, idx.clamp(0, 2047), ok.float())
    return counts.view(-1, 4, 2, 32, 32).clamp_max(1)


def distill(out, b, n):
    z = b["base"][:, :n]
    risk = b["risk"][:, :n]
    target = 0.6 * b["phys"][:, :n] + 0.4 * b["logits"][:, :n, :5].sigmoid()
    physical = F.binary_cross_entropy_with_logits(out["phys"], 0.97 * target + 0.015)
    danger = F.binary_cross_entropy_with_logits(out["risk"], risk, weight=1 + 2 * risk)
    stop = F.binary_cross_entropy_with_logits(out["stop"], b["stop"])
    teacher = utility(z[..., :5].sigmoid(), z[..., 5], risk)
    score = utility(out["phys"].sigmoid(), out["imit"], out["risk"].sigmoid())
    imitation = F.cross_entropy(
        out["imit"],
        0.6 * (-2 * b["ade"][:, :n]).softmax(-1) + 0.4 * z[..., 5].softmax(-1),
    )
    rank = F.kl_div(score.log_softmax(-1), teacher.softmax(-1), reduction="batchmean")
    best = teacher.argmax(-1, keepdim=True)
    wrong = (teacher.gather(1, best) - teacher) > 0.5
    margin = (F.relu(0.3 + score - score.gather(1, best)) * wrong).mean()
    cosine = F.cosine_similarity(out["bev"].float(), b["bev"], dim=1).mean()
    occ = occupancy(b)
    occ_loss = F.binary_cross_entropy_with_logits(
        out["occ"].float(), occ, weight=1 + 60 * occ
    )
    mask = b["mask"][:, :16]
    presence = F.binary_cross_entropy_with_logits(out["presence"], mask)
    motion_target = b["future"][:, :16] / b["future"].new_tensor([20, 20, 3.14159])
    error = F.smooth_l1_loss(
        out["motion"], motion_target, beta=0.1, reduction="none"
    ).mean((-2, -1))
    motion = (error * mask).sum() / mask.sum().clamp_min(1)
    return (
        physical
        + danger
        + 0.3 * stop
        + 0.3 * imitation
        + 0.5 * rank
        + 0.3 * margin
        + 0.8 * (1 - cosine)
        + 0.3 * occ_loss
        + 0.1 * presence
        + 0.2 * motion
    )


def auc(scores, positive):
    """Mann-Whitney AUROC with average ranks for ties."""
    a = scores.flatten().cpu().numpy()
    y = positive.flatten().cpu().numpy().astype(bool)
    neg = np.sort(a[~y])
    if not len(neg) or not y.any():
        return None
    return float(
        (neg.searchsorted(a[y], "left") + neg.searchsorted(a[y], "right")).mean()
        / (2 * len(neg))
    )


@torch.no_grad()
def validate(model, cache, bs, evolve=True):
    results = []
    for ids in cache.val.split(bs):
        b = cache.batch(ids)
        out = model(b["history"], b["ego"], b["paths"][:, :20], aux=True, evolve=evolve)
        z = b["base"][:, :20]
        r = b["risk"][:, :20]
        teacher = utility(z[..., :5].sigmoid(), z[..., 5], r)
        scores = utility(
            out["phys"].sigmoid(), out["imit"], out["risk"].sigmoid(), b["anchor"]
        )
        idx = scores.argmax(-1, keepdim=True)
        target = occupancy(b).bool()
        pred = out["occ"] > 0
        results.append(
            {
                "cos": F.cosine_similarity(out["bev"].float(), b["bev"], dim=1).mean(
                    (1, 2)
                ),
                "agreement": (idx[:, 0] == teacher.argmax(-1)).float(),
                "nc": b["phys"][:, :20, 0].gather(1, idx),
                "regret": teacher.amax(1, keepdim=True) - teacher.gather(1, idx),
                "intersection": (pred & target).sum((2, 3, 4)),
                "union": (pred | target).sum((2, 3, 4)),
                "risk": out["risk"][..., :2].amax(-1),
                "positive": r[..., :2].amax(-1) > 0,
            }
        )
    m = {k: torch.cat([r[k] for r in results]) for k in results[0]}
    iou = m["intersection"].sum(0) / m["union"].sum(0).clamp_min(1)
    metrics = {k: m[k].mean().item() for k in ("cos", "agreement", "nc", "regret")}
    return {**metrics, "iou": iou.tolist(), "auc": auc(m["risk"], m["positive"])}


def train(args):
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache = Cache(args.work, device)
    run = args.work / args.name
    run.mkdir(exist_ok=False)
    model = STBEVScorer().to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        model.parameters(), lr=0.0004, weight_decay=0.01, fused=device.type == "cuda"
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, args.epochs, eta_min=0.00003
    )
    scaler = torch.amp.GradScaler(
        device.type,
        enabled=device.type == "cuda" and torch.cuda.get_device_capability()[0] < 8,
    )
    dtype = torch.float16 if scaler.is_enabled() else torch.bfloat16
    best = float("inf")
    step = 0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        order = cache.train[torch.randperm(len(cache.train), device=device)]
        losses = []
        for ids in order.split(args.batch):
            b = cache.batch(ids)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device.type, dtype=dtype, enabled=device.type == "cuda"
            ):
                out = model(
                    b["history"], b["ego"], b["paths"][:, : args.pool], aux=True
                )
            loss = distill(out, b, args.pool)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            torch._foreach_lerp_(
                list(ema.parameters()),
                [p.detach() for p in model.parameters()],
                max(0.002, 2 / (step + 1)),
            )
            losses.append(loss.detach())
            if step == 10 or step % 200 == 0:
                print(
                    f"{epoch=} {step=} loss={loss.item():.4f} elapsed={time.time() - start:.1f}s",
                    flush=True,
                )
        schedule.step()
        metrics = validate(ema, cache, args.batch)
        row = {
            "epoch": epoch,
            "seconds": time.time() - start,
            "loss": torch.stack(losses).mean().item(),
            **metrics,
        }
        print(json.dumps(row, allow_nan=False), flush=True)
        with (run / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(row) + "\n")
        metric = metrics["regret"] + 2 * (1 - metrics["nc"])
        if metric < best:
            best = metric
            torch.save(
                {
                    "state": ema.state_dict(),
                    "metrics": row,
                    "pool": args.pool,
                    "source": json.loads(
                        (args.work / "oracle/complete.json").read_text()
                    ),
                },
                run / "best.pt",
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("work", type=Path)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--pool", type=int, choices=(20, 40), default=40)
    parser.add_argument("--name", default="student")
    train(parser.parse_args())
