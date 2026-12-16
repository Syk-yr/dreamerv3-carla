#!/usr/bin/env python3
"""Exercise both phases on synthetic features and real weights, without CARLA."""
import argparse
import gc
import json
from pathlib import Path
import shutil
import tempfile
import numpy as np
import torch

from disco_multi_env_server import CentralDiscoWorld4ScorerServer
from disco_runner import AGENTS, MANIFEST
from test_w4s_disco_pipeline import _make_dummy_step
from w4s_disco_model import build_truncated_behaviour_logits


def exercise(folder, source=None):
    cfg = json.loads((AGENTS / "disco_config.json").read_text())
    cfg.update(json.loads((AGENTS / "disco_full.json").read_text()))
    info = json.loads(MANIFEST.read_text())
    xml = Path(info["train_xml"])
    path, metrics, ck = folder / "manifest.json", folder / "stream.jsonl", folder / "resume.ckpt"
    cfg.update(unroll_length=4, num_envs=4, warmup_steps=0, save_ckpt=str(ck),
               save_every_updates=1000000, resume=bool(source), expected_train_sha256=info["train_sha256"],
               routes_manifest=str(path), metrics_jsonl=str(metrics))
    if source:
        shutil.copyfile(source, ck)
    server = CentralDiscoWorld4ScorerServer(cfg)
    version = server.actor_version
    info.update(epoch=1)
    path.write_text(json.dumps(info))
    assert not server.begin_epoch()["dense"]
    info.update(epoch=2)
    path.write_text(json.dumps(info))
    assert server.begin_epoch()["dense"]
    assert not server.actor.joint_residual_gradient and server.model.joint_residual_gradient
    print("phase switch OK", version)
    rng = np.random.default_rng(61)
    model = server.model
    with torch.no_grad():
        for i in range(4):
            step = _make_dummy_step(0., 0, np.zeros(64, dtype=np.float32))
            step["drivable_valid"] = True
            step["scene_features"] = rng.standard_normal((64, 256), dtype=np.float32)
            step["route_pts"][:, 0] = np.arange(16)
            step["ego_status"][3] = 3.
            step["ego_status"][-2] = 18.
            step.update(route_id="RouteScenario_" + info["train_route_ids"][i], episode_id="test"+str(i),
                        policy_version=version, during_update=False, during_write=False, lock_wait_ms=0.)
            obs = {k: torch.as_tensor(step[k], device=server.dev)[None] for k in
                   ("scene_features", "route_pts", "ego_status", "route_mask", "prev_plan_ego", "has_prev")}
            out = server.actor.forward_flat(obs, temperature=.5, route_align_weight=cfg["route_align_weight"])
            mu = build_truncated_behaviour_logits(out["logits"][0].float(), 8)
            action = int(mu.argmax())
            step.update(behaviour_logits=mu.cpu().numpy(), action=action,
                        executed_traj=out["proposals"][0, action].float().cpu().numpy())
            # Observed moving close pass. All updates below are synthetic.
            for t in range(16):
                pt = np.array([t, 0., 0.], dtype=np.float32)
                car = dict(id=1, pose=pt + np.array([4.55, 0., 0.]), hlen=1.9, hwid=.9)
                server.pool.push_step(i, dict(step, is_first_step=t == 0, pose=pt, world_actors=[car],
                                              safety_event=(i == 1 and t == 5)))
    before = server.model.w4s.traj_head[-1].mlp[-1].weight.detach().clone()
    frozen = next(model.w4s.hist_encoding.parameters()).detach().clone()
    for i in (0, 1):
        server._enqueue_windows(i, 1)
        job = server.jobs.get_nowait()
        server._run_updates(*job)
        if i == 0:
            # Advance the archive's age without fabricating RL policy versions.
            for bucket in server.learner.bank.rows.values():
                for key, (ts, data) in bucket.items():
                    bucket[key] = (ts - 25, data)
            assert len(server.learner.bank)
    log = json.loads(metrics.read_text().splitlines()[-1])
    assert log["archive_samples"] and log["dense"]
    assert log["replay_draw"]["draws"] == 3
    assert len(set(log["window_ids"])) == 4
    assert log["target_max_correction"] <= cfg["dense"]["critical_cap"]
    assert log["target_critical"] + log["target_ordinary"] == 16
    assert all(np.isfinite(log[k]) for k in ("loss_path_a", "loss_path_b", "gnorm_a", "gnorm_b"))
    assert not torch.equal(before, server.model.w4s.traj_head[-1].mlp[-1].weight)
    assert torch.equal(frozen, next(model.w4s.hist_encoding.parameters()))
    server._schedule_save()
    server.writer.shutdown()
    server.example_future.result()
    examples = list((folder / "epoch_002/training_examples").glob("*.npz"))
    assert len(examples) >= 2
    with np.load(examples[0], allow_pickle=False) as data:
        assert data["scene_features"].shape == (64, 256) and "reward" not in data
    size = len(server.learner.bank)
    del server, model, job
    gc.collect()
    cfg["resume"] = True
    other = CentralDiscoWorld4ScorerServer(cfg)
    assert other.begin_epoch()["dense"] and other.actor_version == version + 2
    assert len(other.learner.bank) == size
    other.writer.shutdown()
    print("frozen blocks, generator update, bank replay and restore OK", size, xml)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--resume-from")
    args = ap.parse_args()
    torch.manual_seed(61)
    np.random.seed(61)
    with tempfile.TemporaryDirectory() as temp:
        exercise(Path(temp), args.resume_from)
