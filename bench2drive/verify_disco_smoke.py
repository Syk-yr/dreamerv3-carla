"""Audit one fresh two-worker smoke run. No simulator, update or file write is performed.

Run from the repository root after sourcing bench2drive/disco_env.sh.
The raw logs are needed to compare every observed physics frame with the replay counts.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from disco_metrics import read_records, summarize
from disco_multi_env_server import CentralDiscoWorld4ScorerServer
from disco_runner import SMOKE_DEV, SMOKE_TRAIN, validate_shards
from world4scorer_agent import (
    B2D_H, B2D_ORDER, B2D_W, REPLAN_TICKS, World4ScorerAgent, previous_plan_ego, world_plan,
)


def read_json(path):
    return json.loads(Path(path).read_text())


def verify_results(root, cfg, manifest, updates, reports):
    folder = root / "epoch_001"
    assert manifest["smoke"] and manifest["epoch"] == 1
    assert tuple(manifest["train_route_ids"]) == SMOKE_TRAIN
    assert tuple(manifest["dev_route_ids"]) == SMOKE_DEV
    validate_shards(manifest, 2)
    assert {r["env_id"] for r in updates} == {0, 1}
    assert [u["step"] for u in updates] == list(range(1, len(updates) + 1))
    assert all(math.isfinite(x) for r in updates for x in r.values() if isinstance(x, float))
    if any("repeat" not in r for r in updates):
        raise ValueError("This legacy run lacks per-repeat metrics. Use a fresh two-town smoke run.")
    assert all(("loss_path_b" in r) == (r["repeat"] == cfg["path_a_repeats"] - 1) for r in updates)
    assert all(("fresh" in r) == (r["repeat"] == 0) for r in updates)
    assert all(0 <= r["tube_violation_rate"] <= 1 and
               r["q_bonus_abs_max"] <= cfg["path_b_q_weight"] + 1e-6
               for r in updates if "loss_path_b" in r)
    counts, train = {}, []
    for env in manifest["env_xmls"]:
        i = env["env_id"]
        record, = read_records(folder / f"env{i}.json", env["path"])
        train.append(record)
        rows = [r for r in updates if r["env_id"] == i]
        assert all(r["town"] == record["town_name"] and
                   r["route_id"] + "_rep0" == record["route_id"] for r in rows)
        windows = [r["fresh"] for r in rows if "fresh" in r]
        totals = {key: (max if key == "max_actor_wait_ms" else sum)(w[key] for w in windows)
                  for key in windows[0]}
        with (folder / f"env{i}.log").open(errors="replace") as log:
            ticks = sum("=== [Agent] -- Wallclock" in line for line in log)
        # An action first issued on the terminal frame moves the vehicle zero ticks.
        assert math.ceil((ticks - 1) / REPLAN_TICKS) == totals["transitions"] == totals["drivable_labels"]
        assert totals["terminal_transitions"] == 1 and totals["blocked_progress_labels"] == 0
        counts[record["town_name"]] = dict(ticks=ticks, **totals)
    dev = read_records(folder / "dev.json", manifest["dev_xml"])
    assert [r["kind"] for r in reports] == ["train", "dev"]
    for report, records in zip(reports, (train, dev)):
        assert report["step"] == len(updates) and report["smoke"]
        assert all(report[k] == v for k, v in summarize(records).items())
    assert not reports[-1]["best"] and not (root / "best.ckpt").exists()
    return counts


@torch.no_grad()
def verify_checkpoint(cfg, manifest, updates):
    payload = torch.load(cfg["save_ckpt"], weights_only=False, map_location="cpu")
    base = torch.load(cfg["ckpt"], weights_only=False, map_location="cpu")
    assert "learner_state" not in base, "Use a fresh base checkpoint for this diagnostic"
    orig, state = base["state_dict"], payload["state_dict"]
    assert payload["route_manifest"] == manifest
    assert orig.keys() == state.keys() and all(torch.isfinite(v).all() for v in state.values())
    for group in payload["disco_heads"].values():
        assert group and all(torch.isfinite(v).all() for v in group.values())
    changes = {}
    frozen = ("image_backbone", "scene_embeds", "hist_encoding")
    for group in (*frozen, "init_feature", "trajectory_decoder", "traj_head", "future_predictor", "pos_embed", "scorer"):
        changes[group] = max((v.float() - orig[k].float()).abs().max().item()
                             for k, v in state.items() if k.startswith(group) and v.numel())
        assert (changes[group] == 0) == (group in frozen), group
    for group, weights in payload["ref_generator"].items():
        for name, value in weights.items():
            assert torch.equal(value, orig[group.removeprefix("ref_") + "." + name])
    server = CentralDiscoWorld4ScorerServer(dict(
        cfg, resume=True, expected_train_sha256=manifest["train_sha256"], completed_step=len(updates),
    ))
    server.writer.shutdown()
    learner = server.learner
    assert server.actor_version == learner.step_count == payload["disco_step"] == len(updates)
    torch.testing.assert_close(learner.export_learner_state(), payload["learner_state"],
                               rtol=0, atol=0, check_device=False)
    n_b = sum("loss_path_b" in u for u in updates)
    n_ep = sum(u["progress_supervised_fraction"] > 0 for u in updates)
    names = {id(p): name for name, p in learner.model.named_parameters()}
    for opt, expected in ((learner.opt_path_a, len(updates)), (learner.opt_path_b, n_b)):
        assert opt.state and expected
        for param, optim in opt.state.items():
            key = names[id(param)]
            assert int(optim["step"]) == (n_ep if ".ego_progress." in key else expected), key

    # Compare learner and actual leaderboard deployment with the same cached scene.
    agent = World4ScorerAgent.__new__(World4ScorerAgent)
    agent.model = World4ScorerAgent._load(cfg["save_ckpt"])
    assert agent.model._disco_policy == payload["policy_config"]
    for key, value in agent.model._disco_policy.items():
        setattr(agent, key, value)
    agent.use_disco_residual = True
    pose = np.array([10., 5., .25])
    agent.plan = world_plan(pose, np.column_stack((np.arange(1, 9), np.zeros((8, 2)))))
    prev, valid = previous_plan_ego(pose, agent.plan)
    dev = server.dev
    torch.manual_seed(17)
    scene = dict(scene_features=torch.randn(1, 64, 256, device=dev),
                 ego_status=torch.randn(1, 1, 13, device=dev))
    route = torch.randn(1, min(16, agent.max_route_pts), 2, device=dev) * 10
    agent._route_ahead = lambda pose, horizon: route[0].tolist()
    def compare(rollout, deployment):
        actor = server.actor.forward_flat(
            dict(rollout, route_pts=route, route_mask=torch.ones(route.shape[:2], dtype=torch.bool, device=dev),
                 prev_plan_ego=torch.as_tensor(prev[None], device=dev), has_prev=torch.tensor([valid], device=dev)),
            route_align_weight=agent.route_align_weight, inertial_weight=agent.inertial_weight,
        )
        output = agent.model(deployment)
        deployed = agent._deployment_scores(output, pose)
        torch.testing.assert_close(output["proposals"], actor["proposals"], atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(deployed, actor["total_utility"], atol=2e-5, rtol=2e-5)
        assert deployed.argmax().item() == actor["total_utility"].argmax().item()
        return float((deployed - actor["total_utility"]).abs().max())

    cached_diff = compare(scene, scene)
    # Synthetic full-size BGRA frames also exercise channel order, resizing,
    # normalization and both image-backbone paths. They carry no driving labels.
    rng = np.random.default_rng(22)
    frames = {cam: (0, rng.integers(0, 256, (B2D_H, B2D_W, 4), dtype=np.uint8)) for cam in B2D_ORDER}
    rgb = np.stack([frames[cam][1][:, :, [2, 1, 0]].copy() for cam in B2D_ORDER])
    agent.dev = dev
    rollout_image = server._preprocess_rgb(rgb)
    evaluation_image = agent._images_tensor(frames)
    torch.testing.assert_close(rollout_image, evaluation_image, atol=0, rtol=0)
    cache, _ = server.actor.extract_visual_cache(rollout_image)
    image_diff = compare(dict(scene_features=cache, ego_status=scene["ego_status"][:, 0]),
                         dict(image=evaluation_image, ego_status=scene["ego_status"]))
    return dict(path_a=len(updates), path_b=n_b, ep_updates=n_ep, max_weight_change=changes,
                max_utility_diff=cached_diff, max_image_utility_diff=image_diff)


def main(root):
    if not __debug__:
        raise RuntimeError("This diagnostic requires assertions enabled")
    cfg = read_json(root / "config.json")
    completed = read_json(root / "completed.json")
    assert completed["smoke"] and completed["epoch"] == 1 and not cfg["resume"]
    manifest = read_json(root / "epoch_001/manifest.json")
    metrics = list(map(json.loads, (root / "metrics.jsonl").read_text().splitlines()))
    updates = [r for r in metrics if r["kind"] == "update"]
    reports = [r for r in metrics if r["kind"] != "update"]
    assert completed["step"] == len(updates) > 0
    counts = verify_results(root, cfg, manifest, updates, reports)
    weights = verify_checkpoint(cfg, manifest, updates)
    print(json.dumps(dict(counts=counts, weights=weights,
                          driving_score={r["kind"]: r["driving_score"] for r in reports}),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
