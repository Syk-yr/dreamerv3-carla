"""V6 frozen-model tests, synthetic geometry, teacher isolation and offline evaluation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
for path in (ROOT, ROOT / "agent"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from agent.dino_drift_hr.distilled_scorer import GeoSTBEVConfig, GeoSTBEVHDScorer, load_distilled_scorer
from agent.dino_drift_hr.distilled_scorer.train_hd import (
    GeoSTBEVDataset, apply_lr_flip_batch, build_ext_bev_targets, compute_v6_loss, parse_args, run_validation,
)
from agent.dino_drift_hr.distilled_scorer.v6 import (
    V6_GROUPS, conditional_bce, moving_center_counts, rasterize_obb, teacher_occupancy,
)
from agent.dino_drift_hr.physical_metrics import composite_physical_score, trajectory_comfort, EGO_R2C


def make_model():
    torch.manual_seed(23)
    return GeoSTBEVHDScorer(GeoSTBEVConfig(
        version=6, bev_dim=32, horizon_dim=16, use_coarse_patches=False, dropout=0.,
    )).eval()


def test_v6_conditional_value_identity_and_undefined_labels():
    # Three possible worlds for the same proposal and a deterministic comfort score.
    labels = torch.tensor([[0., 1., 0., 1., 1.], [1., .5, 1., 0., 1.], [1., 1., 0., .75, 1.]])
    n, d, t, e, _ = labels.T
    p = torch.stack([n.mean(), (n*d).sum()/n.sum(), (n*d*t).sum()/(n*d).sum(),
                     (n*d*e).sum()/(n*d).sum(), torch.tensor(1.)])
    torch.testing.assert_close(composite_physical_score(p), composite_physical_score(labels).mean())
    logits = torch.logit(p[:4]).requires_grad_()
    terms = conditional_bce(logits.expand(1, 3, 4), labels.unsqueeze(0))
    torch.testing.assert_close(torch.autograd.grad(terms.sum(), logits)[0], torch.zeros(4))
    logits = torch.zeros(1, 3, 4, requires_grad=True)
    labels[1, 1] = 0.
    g = torch.autograd.grad(conditional_bce(logits, labels[None]).sum(), logits)[0]
    assert g[0, 0, 0] > 0 and not g[0, 0, 1:].any()
    assert g[0, 1, 1] > 0 and not g[0, 1, 2:].any()
    assert g[0, 2].abs().min() > 0
    assert torch.isfinite(conditional_bce(logits, torch.zeros(1, 3, 5))).all()


def test_v6_teacher_frames_and_exact_footprint():
    # Corners of BEV descend in x and y. Rotating a narrow rectangle swaps its cell extents.
    boxes = torch.tensor([[[[.5, .5, 0., 1.2, .2], [float("nan"), 0., 0., 1., 1.]]]])
    occ = rasterize_obb(boxes, torch.ones(1, 1, 2), (8, 8), (-4, 4), 4)
    assert occ.sum() == 3 and occ[0, 0, 2:5, 3].all()
    boxes[..., 2] = torch.pi / 2
    rot = rasterize_obb(boxes, torch.ones(1, 1, 2), (8, 8), (-4, 4), 4)
    assert torch.equal(occ.transpose(-1, -2), rot)
    future = torch.zeros(1, 2, 8, 3)
    future[0, 0, :, 0] = torch.arange(8) * 4.
    future[0, 0, :, 1:] = torch.tensor([6.2, .6])
    future[0, 1, :, 0] = -23.
    cur = torch.zeros(1, 2, 11)
    cur[..., 6:8] = torch.tensor([2., .8])
    mask = torch.tensor([[1, 0]])
    target = teacher_occupancy(future, cur, mask, (56, 36))
    assert target.shape == (1, 8, 56, 36) and target[:, :, 40:].sum() == 0
    assert not torch.equal(target[:, 0], target[:, -1])
    assert not teacher_occupancy(future, cur, mask * 0, (56, 36)).any()
    batch = dict(teacher_future=future, agent_cur=cur, geo_bev_hist=torch.zeros(1, 3, 1, 2),
                 ego_hist=torch.zeros(1, 3, 13), rel_poses=torch.zeros(1, 3, 3),
                 candidates=torch.zeros(1, 2, 8, 3), boxes=boxes, drivable=torch.zeros(1, 120, 100))
    torch.manual_seed(0)
    mirrored, flip = apply_lr_flip_batch(batch, torch.tensor([0]))
    assert flip.all()
    other = teacher_occupancy(mirrored["teacher_future"], mirrored["agent_cur"], mask, (56, 36))
    assert torch.equal(other, target.flip(-1))
    gt = torch.zeros(1, 9, 1, 5)
    gt[0, :, 0, 0] = torch.arange(9)
    hits, counts = moving_center_counts(torch.ones(1, 9, 56, 36), gt, torch.ones(1, 9, 1))
    assert torch.equal(hits, counts) and int(hits.sum()) == 8


def test_v6_independent_online_history_ema_and_interventions(tmp_path):
    model = make_model()
    assert model.independent_scoring and model.ep_head is None
    assert not hasattr(model, "step_hazard_head")
    geo = torch.randn(2, 3, model.num_vis, 384)
    ego = torch.randn(2, 3, 13)
    rel = torch.zeros(2, 3, 3)
    paths = torch.randn(2, 4, 8, 3)
    with torch.inference_mode():
        out = model(geo, ego, rel, paths, return_aux=True)
        assert out["conditional_logits"].shape == (2, 4, 4)
        p = out["phys_probs"]
        torch.testing.assert_close(out["expected_value"], composite_physical_score(p))
        yaw = paths[..., 2]
        xy = paths[..., :2] + EGO_R2C * torch.stack((yaw.cos(), yaw.sin()), dim=-1)
        torch.testing.assert_close(p[..., 4], trajectory_comfort(xy, yaw))
        with pytest.raises(ValueError, match="base_logits"):
            model(geo, ego, rel, paths, torch.zeros(2, 4, 5))
        fn = tmp_path / "synthetic.ckpt"
        raw = dict(model.state_dict())
        raw["value_decoder.value.bias"] = torch.full((4,), -100.)
        torch.save(dict(state_dict=raw, ema_state_dict=model.state_dict(), scorer_config=model.config.to_dict()), fn)
        loaded, _ = load_distilled_scorer(fn, device="cpu")
        assert not any(k.startswith("aux_") for k in loaded.state_dict())
        h = torch.stack([loaded.encode_frame(geo[:, i], ego[:, i]) for i in range(3)], 1)
        online = loaded.score_from_bev_history(h, rel, paths, ego=ego[:, -1])
        torch.testing.assert_close(online["phys_probs"], p, atol=1e-5, rtol=1e-5)
        flip = loaded.score_from_bev_history(h, rel, paths.flip(1), ego=ego[:, -1])
        torch.testing.assert_close(flip["phys_probs"], p.flip(1), atol=1e-5, rtol=1e-5)
        changed = ego[:, -1].clone()
        changed[:, 11:13] += 15
        assert not torch.allclose(loaded.score_from_bev_history(h, rel, paths, ego=changed)["phys_probs"], p)
        for action in ("freeze", "shuffle"):
            alt = loaded(geo, ego, rel, paths, future_ablation=action)["phys_probs"]
            assert not torch.allclose(alt[..., :4], p[..., :4])
            assert torch.equal(alt[..., 4], p[..., 4])
        with pytest.raises(ValueError, match="Unknown"):
            loaded(geo, ego, rel, paths, future_ablation="invalid")


def test_v6_cumulative_supervision_and_gradient_isolation():
    model = make_model()
    ego = torch.randn(2, 3, 13)
    paths = torch.randn(2, 4, 8, 3)
    geo = torch.randn(2, 3, model.num_vis, 384)
    out = model(geo, ego, torch.zeros(2, 3, 3), paths, return_aux=True)
    cur = torch.zeros(2, 2, 11)
    cur[..., 6:8] = torch.tensor([2., 1.])
    mask = torch.ones(2, 2)
    boxes = torch.zeros(2, 9, 2, 5)
    boxes[..., 3:] = 1.
    targets = build_ext_bev_targets(boxes, torch.ones(2, 9, 2), cur, mask, torch.ones(2, 120, 100), exact_obb=True)
    plain = dict(gt_orig_5=torch.ones(2, 4, 5), agent_cur=cur, agent_mask=mask)
    teachers = dict(teacher_bev_f16=torch.randn(2, 192, 16, 16, requires_grad=True),
                    teacher_future=torch.randn(2, 2, 8, 3, requires_grad=True),
                    teacher_logits_5=torch.randn(2, 4, 5, requires_grad=True),
                    teacher_risk=torch.rand(2, 4, 4, requires_grad=True))
    for group, signals in V6_GROUPS.items():
        loss, metrics = compute_v6_loss(out, dict(plain, **teachers), group, targets)
        assert torch.isfinite(loss)
        for name in ("scene", "future", "consequence"):
            assert bool(metrics["loss_" + name] > 0) == (name in signals)
        required = ["teacher_bev_f16", "teacher_future", "teacher_logits_5", "teacher_risk"]
        subset = required[:{"A": 0, "B": 1, "C": 2, "D": 4}[group]]
        batch = dict(plain, **{k: teachers[k] for k in subset})
        exact, _ = compute_v6_loss(out, batch, group, targets)
        torch.testing.assert_close(loss, exact, atol=0, rtol=0)
    # All derivatives are evaluated at fixed parameters, without an optimizer.
    params = [model.value_decoder.value.weight, model.fut_bev_proj[0].weight,
              model.temporal_reduce[0].weight, model.aux_teacher_occ[0].weight,
              model.aux_consequence.weight, model.aux_bev_f16.weight]
    grads = torch.autograd.grad(loss, [*params, *teachers.values()], allow_unused=True)
    assert all(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads[:len(params)])
    assert all(g is None for g in grads[len(params):])
    assert all(g.abs().sum() > 0 for g in grads[0])


def test_v6_group_cli_and_cache_boundaries(tmp_path):
    paths = ["--patch-cache-dir", ".", "--s1-cache-dir", ".", "--oracle-dir", ".",
             "--processed-root", ".", "--out-dir", ".", "--version", "6"]
    assert parse_args(paths).v6_group == "D"
    assert parse_args(paths + ["--distill-mode", "gt_only"]).v6_group == "A"
    for extra in (["--fusion-mode", "solo"], ["--v6-group", "B", "--distill-mode", "gt_only"],
                  ["--hr-v3-mix", ".5"], ["--ep-teacher-mix", ".1"]):
        with pytest.raises(SystemExit):
            parse_args(paths + extra)
    with pytest.raises(ValueError):
        GeoSTBEVConfig(version=6, fusion_mode="bl_sdac")
    arrays = dict(sample_idx=[2, 0], is_val=[False, True], prev_cache_idx=[-1, -1],
                  geo_bev_28x18=np.zeros((2, 444, 384)), candidates=np.zeros((2, 4, 8, 3)),
                  orig_phys=np.ones((2, 4, 5)), rel_poses_3f=np.zeros((2, 3, 3)), ego=np.zeros((2, 13)),
                  cur=np.zeros((2, 1, 11)), mask=np.zeros((2, 1)), drivable_sidecar=np.zeros((3, 120, 100)),
                  phys_probs=np.ones((2, 4, 5)))
    for name, arr in arrays.items():
        np.save(tmp_path / (name + ".npy"), arr)
    np.savez(tmp_path / "boxes_sidecar.npz", boxes=np.zeros((3, 9, 1, 5)), bmask=np.zeros((3, 9, 1)))
    digest = hashlib.sha256((tmp_path / "sample_idx.npy").read_bytes()).hexdigest()
    (tmp_path / "meta.json").write_text(json.dumps(dict(
        ckpt_sha256="x", stage1_sha256="x", s1_sample_idx_sha256=digest)))

    def dataset(group, val=False):
        return GeoSTBEVDataset(*([tmp_path] * 4), version=6, v6_group=group, val=val, use_coarse=False)

    assert not any(k.startswith("teacher_") for k in dataset("A")[0])
    assert not any(k.startswith("teacher_") for k in dataset("D", True)[0])
    (tmp_path / "complete.json").write_text(json.dumps(dict(stage1="x")))
    np.save(tmp_path / "paths.npy", arrays["candidates"])
    np.save(tmp_path / "bev.npy", np.zeros((2, 192, 16, 16)))
    assert "teacher_future" not in dataset("B")[0]
    np.save(tmp_path / "future.npy", np.ones((2, 1, 8, 3)))
    assert dataset("C")[0]["teacher_future"].shape == (1, 8, 3)
    np.save(tmp_path / "risk.npy", np.zeros((2, 4, 4)))
    np.save(tmp_path / "logits.npy", np.zeros((2, 4, 6)))
    assert "teacher_risk" in dataset("D")[0]
    np.save(tmp_path / "paths.npy", arrays["candidates"] + 1.)
    with pytest.raises(ValueError, match="candidate order"):
        dataset("D")


def test_v6_validation_and_paired_cli(tmp_path, monkeypatch):
    from agent.dino_drift_hr.distilled_scorer import eval_independent
    from agent.dino_drift_hr.physical_metrics import label_candidates_physical

    model = make_model()
    n = 4
    # One static near collision, one dynamic far collision and two safe proposals.
    boxes = torch.zeros(n, 9, 2, 5)
    boxes[..., 3:] = .5
    boxes[:, :, 0, 0] = 5. + EGO_R2C
    boxes[:, :, 1, 0] = torch.arange(8, -1, -1) * 1.5 + 15. + EGO_R2C
    valid = torch.ones(n, 9, 2, dtype=torch.bool)
    poses = torch.zeros(n, 4, 8, 3)
    poses[:, :, :, 0] = torch.tensor([0., 5., 15., 35.]).view(1, 4, 1)
    drive = torch.ones(n, 120, 100)
    gt = label_candidates_physical(poses, boxes, valid, poses[:, 2], drive)
    labels = torch.stack([gt[k] for k in ("no_at_fault_collisions", "drivable_area_compliance",
                                          "time_to_collision_within_bound", "ego_progress", "comfort")], -1)
    ego = np.zeros((n, 13), dtype="f")
    ego[:, 11] = 20.
    np.savez(tmp_path / "sidecar_route_tp.npz", ego=ego)
    np.savez(tmp_path / "boxes_sidecar.npz", boxes=boxes, bmask=valid)
    arrays = dict(sample_idx=np.arange(n), is_val=[False, True, True, True], prev_cache_idx=[-1, -1, 1, 2],
                  geo_bev_28x18=torch.randn(n, model.num_vis, 384), candidates=poses,
                  orig_phys=labels, rel_poses_3f=np.zeros((n, 3, 3)), ego=ego, cur=np.zeros((n, 2, 11)),
                  mask=np.ones((n, 2)), drivable_sidecar=drive, phys_probs=torch.rand_like(labels))
    for k, v in arrays.items():
        np.save(tmp_path / f"{k}.npy", v)
    (tmp_path / "samples.jsonl").write_text("".join(json.dumps(dict(clip=f"Route{i}_Weather")) + "\n" for i in range(n)))
    digest = hashlib.sha256((tmp_path / "sample_idx.npy").read_bytes()).hexdigest()
    (tmp_path / "meta.json").write_text(json.dumps(dict(
        ckpt_sha256="x", stage1_sha256="x", s1_sample_idx_sha256=digest)))
    ds = GeoSTBEVDataset(*([tmp_path] * 4), version=6, v6_group="C", val=True, use_coarse=False)
    validation = run_validation(model, torch.utils.data.DataLoader(ds, batch_size=2),
                                torch.device("cpu"), torch.float32, False)
    assert len(validation["future_iou"]) == 8 and validation["moving_center_count"] == [3] * 8
    assert validation["regret"] >= 0 and np.isfinite(validation["gt_joint_loss"])
    for group in ("B", "C"):
        torch.save(dict(state_dict=model.state_dict(), scorer_config=model.config.to_dict(), v6_group=group),
                   tmp_path / f"{group}.ckpt")
    out_dir = tmp_path / "report"
    monkeypatch.setattr(sys, "argv", ["eval_independent", "--checkpoint", str(tmp_path / "C.ckpt"),
        "--v6-control", str(tmp_path / "B.ckpt"), "--future-ablations", "--world-metrics",
        "--s1-cache-dir", str(tmp_path), "--patch-cache-dir", str(tmp_path), "--processed-root", str(tmp_path),
        "--out-dir", str(out_dir), "--device", "cpu", "--batch-size", "2"])
    eval_independent.main()
    report = json.loads((out_dir / "paired_report.json").read_text())
    assert report["v6_group"] == "C" and report["comfort_match"] == 1.
    assert report["paired"]["v6_minus_v6_B"]["changed"] == 0
    assert "v6_shuffle_minus_v6" in report["paired"] and "v6_freeze_minus_v6" in report["paired"]
    assert report["world_metrics"]["v6"]["future_iou"] == validation["future_iou"]
    assert report["world_metrics"]["v6"]["moving_center_recall"] == validation["moving_center_recall"]
    assert report["summary"]["v6"]["regret"] == validation["regret"]
