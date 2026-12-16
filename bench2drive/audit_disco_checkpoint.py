#!/usr/bin/env python3
"""Audit full-training checkpoints on disk. Run from the repository root in plan."""
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "b2d_agent"))
from bench2drive.tools.build_rl_train_routes import _sha256_file
from world4scorer_agent import World4ScorerAgent, _DINO, model_config, TARGET_DIM
from w4s_disco_model import World4ScorerDiscoModel


def relative_change(current, base, prefixes):
    n = 0
    sqdiff = sqref = maxdiff = 0.0
    for k, value in current.items():
        if k.startswith(prefixes) and value.numel():
            x, y = value.float(), base[k].float()
            n += x.numel()
            sqdiff += (x-y).square().sum().item()
            sqref += y.square().sum().item()
            maxdiff = max(maxdiff, (x-y).abs().amax().item())
    if not n or not math.isfinite(sqdiff):
        raise ValueError(f"Missing or non-finite tensors for {prefixes}")
    return dict(numel=n, relative_l2=math.sqrt(sqdiff/max(1e-20, sqref)), max_abs=maxdiff)


def audit_weights(ckpt, base):
    raw = torch.load(ckpt, map_location="cpu", weights_only=False)
    orig = torch.load(base, map_location="cpu", weights_only=False)["state_dict"]
    groups = dict(frozen=("image_backbone.", "hist_encoding.", "scene_embeds"),
                  generator=("init_feature.", "trajectory_decoder.", "traj_head."),
                  scorer=("pos_embed.", "future_predictor.", "scorer."))
    changes = {key: relative_change(raw["state_dict"], orig, prefixes) for key, prefixes in groups.items()}
    if changes["frozen"]["max_abs"] or not changes["scorer"]["max_abs"]:
        raise ValueError("Frozen or scorer weight integrity check failed")
    for key, state in raw["ref_generator"].items():
        for name, value in state.items():
            if not torch.equal(value, orig[f"{key[4:]}.{name}"]):
                raise ValueError(f"Drift in {key}.{name} trust reference")
    for head, state in raw["disco_heads"].items():
        if not all(torch.isfinite(value).all() for value in state.values()):
            raise ValueError(f"Nonfinite head {head}")
    last = raw["disco_heads"]["delta_rl_head"]["3.weight"]
    learner = raw["learner_state"]
    if not last.abs().max() or learner["step_count"] != raw["disco_step"]:
        raise ValueError("Inactive residual or inconsistent saved step")
    return dict(step=raw["disco_step"], weights=changes, residual_output_l2=last.float().norm().item(),
                policy=raw["policy_config"], train_sha256=(raw.get("route_manifest") or {}).get("train_sha256"),
                checkpoint_sha256=_sha256_file(ckpt), base_sha256=_sha256_file(base))


@torch.no_grad()
def compare_policy(ckpt, policy, count=12):
    """Independent, synthetic scene features. This does not measure driving skill."""
    torch.manual_seed(719)
    agent = World4ScorerAgent.__new__(World4ScorerAgent)
    agent.model = World4ScorerAgent._load(str(ckpt))
    agent.use_disco_residual, agent.plan = True, None
    for key in ("residual_cap", "route_align_weight", "inertial_weight", "max_route_pts"):
        setattr(agent, key, policy.get(key, 0.))
    cfg = model_config.build_b2d_config(_DINO, ego_status_dim=11 + TARGET_DIM)
    model = World4ScorerDiscoModel(cfg, base_ckpt_path=str(ckpt)).cuda().eval()
    max_diff = 0.
    for i in range(count):
        pts = torch.randn(1, 32, 2, device="cuda").cumsum(1)
        pts[:, :, 0] += torch.arange(32, device="cuda")
        agent._route_ahead = lambda *_: pts[0].tolist()
        obs = dict(scene_features=torch.randn(1,64,256,device="cuda"),
                   ego_status=torch.randn(1,1,13,device="cuda"))
        evaluated = agent.model(obs)
        utility = agent._deployment_scores(evaluated, np.zeros(3))
        out = model.forward_flat(dict(obs, route_pts=pts,
                                      route_mask=torch.ones(1,32,device="cuda",dtype=torch.bool)),
                                 route_align_weight=agent.route_align_weight, inertial_weight=agent.inertial_weight)
        torch.testing.assert_close(out["proposals"], evaluated["proposals"], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(utility, out["total_utility"], rtol=1e-5, atol=1e-5)
        if utility.argmax().item() != out["total_utility"].argmax().item():
            raise ValueError("Deployment and trainer disagree on the greedy action")
        max_diff = max(max_diff, (utility-out["total_utility"]).abs().max().item())
    return dict(synthetic_cases=count, maximum_utility_error=max_diff)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--base", type=Path, default=HERE/"b2d_agent/weights/w4s_b2d_route_tp_ep14.ckpt")
    ap.add_argument("--compare-policy", action="store_true")
    ap.add_argument("--output", type=Path)
    args = ap.parse_args()
    report = audit_weights(args.checkpoint, args.base)
    if args.compare_policy:
        report.update(compare_policy(args.checkpoint, report["policy"]))
    encoded = json.dumps(report, allow_nan=False, indent=2)
    if args.output:
        args.output.write_text(encoded + "\n")
    print(encoded)


if __name__ == "__main__":
    main()
