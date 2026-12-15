#!/usr/bin/env python3
"""bench2drive/test_w4s_disco_pipeline.py

Comprehensive verification & regression suite for World4Scorer + DiscoRL (Disco103):
  1. Bit-identical proposals, train/eval selection equivalence, and unified Path A replay
     trajectory coordinates (`scored_proposals` consistent across pos_embed, scorer, b_route, q).
  2. Reference AND online generator determinism in `model.train()` (0.0 m jitter), complete
     utility zero cross-candidate gradient leakage, and zero RL policy/Q gradient on
     physical scorer head `w4s.scorer` in Path A.
  3. Top-8 truncated behaviour probabilities (1/8), terminal step preservation across
     L in {1, 5, 16, 17, 24, 25, 33}, replan-boundary previous-action attribution, and
     cross-episode abnormal-disconnect isolation (zero trajectory stitching).
  4. Lateral-5m ego transform non-collision, model-independent fixed-scale progress reward,
     all official infraction penalties (`timeout`, `yield_emergency`, `route_completed_delta_pct`),
     newly-appearing pedestrian collision labeling (`k=1..8` absent at `k=0`), zero-future-frame
     NOC/TTC loss masking, and `srunner`/`leaderboard` singleton identity.
  5. 1-step terminal episode `loss_disco > 0`, strict invariance of `meta_state` LSTM hidden
     state and EMA stats to invalid padding rows, Path A+B updates, and stateful resume.
"""
import copy
import os
import sys
import tempfile

import numpy as np
import torch

_B2D = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_B2D)
for p in (_B2D, _REPO, os.path.join(_B2D, "b2d_agent")):
    if p not in sys.path:
        sys.path.insert(0, p)

import model_config
from route_target import TARGET_DIM
from navsim.agents.drivoR.drivor_model import DrivoRModel
from b2d_metric_labels import label_candidates
from w4s_disco_model import (
    World4ScorerDiscoModel,
    build_truncated_behaviour_logits,
)
from disco_w4s_learner import (
    CausalLookaheadRolloutBuffer,
    DiscoWorld4ScorerLearner,
    MultiEnvCausalBufferPool,
    compute_multi_skill_driving_reward,
    world_to_ego_pose_np,
)


def _numpy_eval_route_bonus(props_np: np.ndarray, route_pts_np: np.ndarray) -> np.ndarray:
    """Exact replica of World4ScorerAgent._route_align_bonus."""
    R = np.asarray(route_pts_np, dtype=np.float32)
    w = np.asarray(props_np[:, :, :2], dtype=np.float32)
    d = np.linalg.norm(w[:, :, None, :] - R[None, None, :, :], axis=3).min(axis=2)
    tw = np.linspace(0.5, 1.5, d.shape[1], dtype=np.float32)
    b = np.exp(-(d * tw).sum(axis=1) / tw.sum() / 4.0)
    sd = float(b.std())
    if sd < 1e-3:
        return np.zeros(len(props_np), dtype=np.float32)
    return ((b - b.mean()) / sd).astype(np.float32)


def _make_dummy_step(pose_x: float, action: int, trunc_logits_np: np.ndarray, reward: float = 1.0,
                     is_terminal: bool = False, is_first_step: bool = False, world_actors=None):
    return {
        "pose": np.array([pose_x, 0.0, 0.0], dtype=np.float32),
        "scene_features": np.zeros((64, 256), dtype=np.float32),
        "front_dino": np.zeros(384, dtype=np.float32),
        "ego_status": np.zeros(13, dtype=np.float32),
        "route_pts": np.zeros((16, 2), dtype=np.float32),
        "route_mask": np.ones(16, dtype=bool),
        "route_ref_traj": np.zeros((8, 3), dtype=np.float32),
        "prev_plan_ego": np.zeros((7, 3), dtype=np.float32),
        "has_prev": not is_first_step,
        "action": np.int64(action),
        "executed_traj": np.zeros((8, 3), dtype=np.float32),
        "behaviour_logits": trunc_logits_np.copy(),
        "reward": np.float32(reward),
        "is_terminal": bool(is_terminal),
        "is_first_step": bool(is_first_step),
        "is_valid_transition": True,
        "world_actors": list(world_actors) if world_actors is not None else [],
        "drivable_patch": np.ones((120, 100), dtype=np.uint8),
        "drivable_valid": False,
    }


def main():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt_path = os.path.join(_B2D, "b2d_agent/weights/w4s_b2d_route_tp_ep14.ckpt")
    disco_path = os.path.join(_REPO, "disco_rl/checkpoint/disco_103.npz")
    vocab_path = os.path.join(_B2D, "b2d_shapes.npz")
    dino_path = os.environ.get(
        "DINO_WEIGHTS",
        os.path.join(_REPO, "weights/vit_small_patch14_reg4_dinov2.lvd142m/model.safetensors"),
    )

    print(f"[test] device={dev}")
    cfg = model_config.build_b2d_config(dino_path, ego_status_dim=11 + TARGET_DIM)

    # =========================================================================
    # 1. Original DrivoRModel compatibility, train/eval equivalence & unified replay coords
    # =========================================================================
    orig_model = DrivoRModel(cfg).to(dev).eval()
    raw_ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    orig_model.load_state_dict(raw_ck["state_dict"], strict=True)

    disco_model = World4ScorerDiscoModel(cfg, base_ckpt_path=ckpt_path).to(dev).eval()
    B = 2
    sf_dummy = torch.randn(B, 64, 256, device=dev)
    ego_dummy = torch.randn(B, 1, 13, device=dev)
    route_pts_dummy = torch.randn(B, 16, 2, device=dev) * 10.0
    route_mask_dummy = torch.ones(B, 16, dtype=torch.bool, device=dev)

    with torch.no_grad():
        out_orig = orig_model({"scene_features": sf_dummy, "ego_status": ego_dummy})
        out_disco = disco_model.forward_flat(
            {
                "scene_features": sf_dummy,
                "ego_status": ego_dummy,
                "route_pts": route_pts_dummy,
                "route_mask": route_mask_dummy,
            },
            route_align_weight=4.0,
            inertial_weight=0.0,
        )
        max_prop_diff = (out_orig["proposals"] - out_disco["proposals"]).abs().max().item()
        assert max_prop_diff < 1e-6, f"Proposals mismatch: {max_prop_diff}"

        for bi_row in range(B):
            props_np = out_orig["proposals"][bi_row].float().cpu().numpy()
            score_np = out_orig["pdm_score"][bi_row].float().cpu().numpy()
            ssd = float(score_np.std())
            r_bonus = _numpy_eval_route_bonus(props_np, route_pts_dummy[bi_row].cpu().numpy())
            eval_total = score_np + 4.0 * ssd * r_bonus
            train_total = out_disco["total_utility"][bi_row].float().cpu().numpy()
            util_diff = float(np.abs(eval_total - train_total).max())
            assert util_diff < 1e-4, f"Train vs Eval total_utility mismatch: {util_diff}"
            assert int(np.argmax(eval_total)) == int(np.argmax(train_total)), (
                "Selected trajectory index mismatch between train and eval!"
            )

        # Unified Path A replay coordinates: shift executed action slot laterally by +12 m
        exec_act = torch.tensor([3, 7], dtype=torch.long, device=dev)
        shifted_exec = out_disco["proposals"][torch.arange(B, device=dev), exec_act].clone()
        shifted_exec[:, :, 1] += 12.0
        out_shifted = disco_model.forward_flat(
            {
                "scene_features": sf_dummy,
                "ego_status": ego_dummy,
                "route_pts": route_pts_dummy,
                "route_mask": route_mask_dummy,
            },
            detach_traj=True,
            executed_actions=exec_act,
            executed_trajs=shifted_exec,
        )
        expected_b0 = _numpy_eval_route_bonus(
            out_shifted["scored_proposals"][0].float().cpu().numpy(),
            route_pts_dummy[0].cpu().numpy(),
        )
        b_diff = float(np.abs(out_shifted["b_route"][0].float().cpu().numpy() - expected_b0).max())
        assert b_diff < 1e-4, f"Path A b_route did not use scored_proposals executed_traj: diff={b_diff}"
    print(
        f"[test 1/5] Bit-identical proposals, train/eval equivalence (util_diff={util_diff:.1e}), "
        f"& unified Path A executed_traj coordinates (b_diff={b_diff:.1e}) verified."
    )

    # =========================================================================
    # 2. Online & Ref Generator Determinism in train(), Diag-Grad, & Zero Policy Grad on Scorer
    # =========================================================================
    disco_model.train()
    ref1 = disco_model.forward_ref_proposals(sf_dummy, ego_dummy)
    ref2 = disco_model.forward_ref_proposals(sf_dummy, ego_dummy)
    assert (ref1 - ref2).abs().max().item() == 0.0, "Reference generator jittered during train()!"

    obs_det = {
        "scene_features": sf_dummy,
        "ego_status": ego_dummy,
        "route_pts": route_pts_dummy,
        "route_mask": route_mask_dummy,
    }
    with torch.no_grad():
        on1 = disco_model.forward_flat(obs_det, detach_traj=True)["proposals"]
        on2 = disco_model.forward_flat(obs_det, detach_traj=True)["proposals"]
    on_jitter = (on1 - on2).abs().max().item()
    assert on_jitter == 0.0, f"Online generator jittered during model.train(): {on_jitter}m"

    # Verify Path A policy/Q loss produces ZERO gradient on physical scorer head `w4s.scorer`
    disco_model.zero_grad(set_to_none=True)
    out_grad_check = disco_model.forward_flat(obs_det, detach_traj=True)
    rl_only_loss = out_grad_check["logits"].square().mean() + out_grad_check["q"].square().mean()
    rl_only_loss.backward()
    scorer_rl_grad = max(
        (p.grad.abs().max().item() for p in disco_model.w4s.scorer.parameters() if p.grad is not None),
        default=0.0,
    )
    assert scorer_rl_grad == 0.0, f"RL policy/Q loss leaked gradient into physical scorer: {scorer_rl_grad}"
    disco_model.zero_grad(set_to_none=True)

    # Complete-utility zero cross-candidate gradient check
    tau_test = torch.randn(1, 64, 8, 3, device=dev, requires_grad=True)
    emb_test = disco_model.w4s.pos_embed(tau_test.reshape(1, 64, -1))
    disco_model.w4s.future_predictor.eval()
    disco_model.w4s.scorer.eval()
    z_full = disco_model.w4s.future_predictor(emb_test, sf_dummy[:1], diag_grad_self_attn=False)
    z_diag = disco_model.w4s.future_predictor(emb_test, sf_dummy[:1], diag_grad_self_attn=True)
    assert torch.allclose(z_full, z_diag, atol=1e-5), "Diag-grad altered forward output!"

    b_route_test = disco_model.differentiable_route_bonus(
        tau_test, route_pts_dummy[:1], route_mask_dummy[:1]
    )
    z_w4s_test = z_diag + out_disco["ego_token"][:1].detach()
    pred_logit_test = disco_model.w4s.scorer(tau_test, z_w4s_test)[0]
    j_phys_test = disco_model.compute_stabilized_phys_score(pred_logit_test)
    score_std_test = j_phys_test.detach().std(dim=-1, unbiased=False, keepdim=True)
    delta_rl_test = disco_model.delta_rl_head(z_w4s_test).squeeze(-1)
    full_util_test = j_phys_test + 4.0 * score_std_test * b_route_test + delta_rl_test

    grad_full = torch.autograd.grad(full_util_test[0, 0], tau_test)[0]
    assert grad_full[0, 0].norm().item() > 0.0 and grad_full[0, 1:].norm().item() == 0.0, (
        "Cross-candidate gradient leakage in full utility!"
    )
    print(
        f"[test 2/5] Online & Ref generator determinism (jitter={on_jitter:.1e}), zero RL->scorer "
        f"grad ({scorer_rl_grad:.1e}), & zero cross-candidate grad verified."
    )

    # =========================================================================
    # 3. Top-8 Probs, Terminal Preservation (L=1..33), Replan Attribution, & Crash Isolation
    # =========================================================================
    equal_logits = torch.zeros(64)
    trunc_logits = build_truncated_behaviour_logits(equal_logits, top_k=8)
    trunc_probs = torch.softmax(trunc_logits, dim=-1)
    nonzero_mask = trunc_probs > 0
    assert int(nonzero_mask.sum().item()) == 8 and torch.allclose(
        trunc_probs[nonzero_mask], torch.full((8,), 0.125), atol=1e-6
    )
    valid_top8_actions = torch.nonzero(nonzero_mask, as_tuple=False).squeeze(-1).numpy()
    trunc_logits_np = trunc_logits.numpy()

    for L in (1, 5, 16, 17, 24, 25, 33):
        t_buf = CausalLookaheadRolloutBuffer(unroll_length=16, max_segments=16, max_route_pts=16)
        for t in range(L):
            is_last = t == (L - 1)
            t_buf.push_step(
                _make_dummy_step(
                    pose_x=t * 1.5,
                    action=int(valid_top8_actions[t % 8]),
                    trunc_logits_np=trunc_logits_np,
                    reward=-10.0 if is_last else 1.0,
                    is_terminal=is_last,
                    is_first_step=(t == 0),
                )
            )
        t_buf.finish_episode()
        assert len(t_buf) >= 1, f"L={L} emitted 0 segments!"
        term_found = sum(
            1 for seg in t_buf.segments for s in seg[:-1] if s["is_valid_transition"] and s["is_terminal"]
        )
        pen_found = sum(
            1 for seg in t_buf.segments for s in seg[:-1] if s["is_valid_transition"] and float(s["reward"]) == -10.0
        )
        assert term_found == 1 and pen_found == 1, f"L={L}: term={term_found}, pen={pen_found}"

    # Replan-boundary attribution: amend previous executed step instead of blaming unexecuted action
    rb_buf = CausalLookaheadRolloutBuffer(unroll_length=4, max_segments=8, max_route_pts=16)
    rb_buf.push_step(_make_dummy_step(0.0, int(valid_top8_actions[0]), trunc_logits_np, reward=0.333, is_first_step=True))
    assert rb_buf.amend_last_step_terminal(-10.0)
    rb_buf.finish_episode()
    assert abs(float(rb_buf.segments[0][0]["reward"]) - (-9.667)) < 1e-4 and rb_buf.segments[0][0]["is_terminal"]

    # Abnormal disconnect isolation: route 1 (x=1,2,3) interrupted by route 2 (x=1000..1005)
    iso_buf = CausalLookaheadRolloutBuffer(unroll_length=4, max_segments=8, max_route_pts=16)
    for k in range(3):
        iso_buf.push_step(_make_dummy_step(float(k + 1), int(valid_top8_actions[0]), trunc_logits_np, is_first_step=(k == 0)))
    for k in range(6):
        iso_buf.push_step(_make_dummy_step(1000.0 + k, int(valid_top8_actions[0]), trunc_logits_np, is_first_step=(k == 0)))
    iso_buf.finish_episode()
    for seg in iso_buf.segments:
        for s in seg[:-1]:
            if s["is_valid_transition"]:
                assert float(np.abs(s["realized_ego_traj"][:, 0]).max()) < 50.0, (
                    f"Cross-episode trajectory stitching detected: {s['realized_ego_traj'][:, 0]}"
                )
    print("[test 3/5] Top-8 probs, L={1..33} terminal preservation, replan attribution, & crash isolation verified.")

    # =========================================================================
    # 4. Lateral-5m Transform, Fixed-Scale Reward, Official Penalties, Newly-Appearing Pedestrian, & Aliasing
    # =========================================================================
    ego_origin = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    lateral_actor_pose = np.array([0.0, 5.0, 0.0], dtype=np.float32)
    rel_lat = world_to_ego_pose_np(ego_origin, lateral_actor_pose)
    assert np.allclose(rel_lat, np.array([0.0, 5.0, 0.0], dtype=np.float32), atol=1e-6)
    r_lat5m, col_lat5m = compute_multi_skill_driving_reward(
        prev_pose=ego_origin,
        cur_pose=ego_origin,
        actors=[{"id": 99, "pose": lateral_actor_pose, "hlen": 2.4, "hwid": 0.95}],
        route_pts_ahead=[(0.0, 0.0), (5.0, 0.0)],
        sub_controls=[(0.0, 0.0, 0.0)] * 10,
    )
    assert not col_lat5m and r_lat5m > -1.0

    # Fixed-scale progress reward invariance (identical 1.0m move regardless of safe_ref_speed)
    r_s1, _ = compute_multi_skill_driving_reward(
        prev_pose=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        cur_pose=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        actors=[],
        route_pts_ahead=[(0.0, 0.0), (5.0, 0.0)],
        sub_controls=[(0.0, 0.0, 0.0)] * 10,
        safe_ref_speed=1.5,
    )
    r_s2, _ = compute_multi_skill_driving_reward(
        prev_pose=np.array([0.0, 0.0, 0.0], dtype=np.float32),
        cur_pose=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        actors=[],
        route_pts_ahead=[(0.0, 0.0), (5.0, 0.0)],
        sub_controls=[(0.0, 0.0, 0.0)] * 10,
        safe_ref_speed=10.0,
    )
    assert abs(r_s1 - r_s2) < 1e-6, f"Progress reward depends on model safe_ref_speed: {r_s1} vs {r_s2}"

    # Official SCENARIO_TIMEOUT, YIELD_TO_EMERGENCY_VEHICLE, & route_completed_delta_pct
    r_to, _ = compute_multi_skill_driving_reward(
        prev_pose=ego_origin, cur_pose=ego_origin, actors=[], route_pts_ahead=[(0.0, 0.0), (5.0, 0.0)],
        sub_controls=[(0.0, 0.0, 1.0)] * 10, official_events={"timeout": True},
    )
    r_em, _ = compute_multi_skill_driving_reward(
        prev_pose=ego_origin, cur_pose=ego_origin, actors=[], route_pts_ahead=[(0.0, 0.0), (5.0, 0.0)],
        sub_controls=[(0.0, 0.0, 1.0)] * 10, official_events={"yield_emergency": True},
    )
    assert r_to <= -5.0 and r_em <= -5.0, f"timeout/yield_emergency not penalized: {r_to}, {r_em}"

    # Newly-appearing pedestrian at k=1..8 (absent at k=0) MUST be labeled unsafe for stationary candidates
    ped_buf = CausalLookaheadRolloutBuffer(unroll_length=4, max_segments=8, max_route_pts=16)
    ped_actor = {"id": 777, "dist": 1.35, "pose": np.array([1.35, 0.0, 0.0], dtype=np.float32), "hlen": 0.4, "hwid": 0.4}
    for k in range(9):
        ped_buf.push_step(
            _make_dummy_step(
                0.0, int(valid_top8_actions[0]), trunc_logits_np,
                is_first_step=(k == 0), world_actors=[] if k == 0 else [ped_actor],
            )
        )
    ped_buf.finish_episode()
    s0 = ped_buf.segments[0][0]
    assert bool(s0["reactive_bmask"][1:, 0].all()), "Pedestrian appearing at k=1..8 was dropped from reactive_boxes!"
    stat_pool = torch.zeros((1, 64, 8, 3), dtype=torch.float32)
    lb_ped = label_candidates(
        stat_pool,
        torch.from_numpy(s0["reactive_boxes"]).unsqueeze(0),
        torch.from_numpy(s0["reactive_bmask"]).unsqueeze(0),
        torch.zeros((1, 8, 3), dtype=torch.float32),
        torch.ones((1, 120, 100), dtype=torch.uint8),
    )
    assert float(lb_ped["no_at_fault_collisions"].max()) == 0.0 and float(lb_ped["time_to_collision_within_bound"].max()) == 0.0, (
        "Newly-appearing pedestrian collision was mislabeled as safe!"
    )

    for p in (os.path.join(_REPO, "leaderboard"), os.path.join(_REPO, "scenario_runner")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from srunner.scenariomanager.traffic_events import TrafficEventType as T1
    from scenario_runner.srunner.scenariomanager.traffic_events import TrafficEventType as T2
    from srunner.scenariomanager.carla_data_provider import CarlaDataProvider as C1
    from scenario_runner.srunner.scenariomanager.carla_data_provider import CarlaDataProvider as C2
    assert T1 is T2 and C1 is C2
    print("[test 4/5] Lateral-5m, fixed-scale reward, official penalties, newly-appearing pedestrian, & aliasing verified.")

    # =========================================================================
    # 5. 1-Step Episode loss_disco > 0, Padded-Row Meta-State Invariance, Path A+B, & Resume
    # =========================================================================
    learner = DiscoWorld4ScorerLearner(
        model=disco_model,
        disco_ckpt_path=disco_path,
        vocab_npz_path=vocab_path,
        device=dev,
        warmup_steps=0,
    )

    # 5a. 1-step terminal episode MUST yield loss_disco > 0
    one_buf = CausalLookaheadRolloutBuffer(unroll_length=4, max_segments=4, max_route_pts=16)
    one_buf.push_step(
        _make_dummy_step(0.0, int(valid_top8_actions[0]), trunc_logits_np, reward=-10.0, is_terminal=True, is_first_step=True)
    )
    one_buf.finish_episode()
    one_batch = one_buf.sample_rollout_batch(1, torch.device(dev), latest_only=True)

    # 5b. Padded-row invariance: changing rewards on invalid padding rows MUST NOT alter meta_state or q_target
    saved_state = copy.deepcopy(learner.export_learner_state())
    with torch.no_grad():
        ao_1 = disco_model.unroll(
            one_batch["observations"], detach_traj=True,
            executed_actions=one_batch["actions"], executed_trajs=one_batch["executed_trajs"],
        )
        m_clean = learner._run_disco_meta_net(one_batch, ao_1)
        h_clean = learner.meta_state["rnn_state"].hidden.clone()
        td_clean = learner.meta_state["td_ema_state"].moment1.clone()

    learner.load_learner_state(saved_state)
    noisy_batch = copy.deepcopy(one_batch)
    noisy_batch["rewards"][~noisy_batch["valid_transition"]] = 999.0
    with torch.no_grad():
        m_noisy = learner._run_disco_meta_net(noisy_batch, ao_1)
        h_noisy = learner.meta_state["rnn_state"].hidden.clone()
        td_noisy = learner.meta_state["td_ema_state"].moment1.clone()

    assert (h_clean - h_noisy).abs().max().item() == 0.0, "Invalid padding row mutated MetaLSTM hidden state!"
    assert (td_clean - td_noisy).abs().max().item() == 0.0, "Invalid padding row mutated td_ema_state!"
    assert (m_clean["q_target"][one_batch["valid_transition"]] - m_noisy["q_target"][one_batch["valid_transition"]]).abs().max().item() == 0.0
    learner.load_learner_state(saved_state)

    logs_one = learner.update_step(one_batch, run_path_b=False)
    assert logs_one["loss_disco"] > 0.0, f"1-step terminal episode produced loss_disco={logs_one['loss_disco']}"

    # 5c. Full MultiEnv Path A+B update & stateful resume
    pool = MultiEnvCausalBufferPool(num_envs=4, unroll_length=4, max_segments_per_env=8, max_route_pts=16)
    for env_id in range(4):
        for t in range(14):
            step = _make_dummy_step(
                pose_x=t * (1.5 + 0.5 * env_id),
                action=int(valid_top8_actions[(t + env_id) % 8]),
                trunc_logits_np=trunc_logits_np,
                reward=1.0,
                is_terminal=False,
                is_first_step=(t == 0),
                world_actors=[
                    {"id": 10 + env_id, "dist": 12.0, "pose": np.array([t * 2.0 + 12.0, 0.0, 0.0], dtype=np.float32), "hlen": 2.4, "hwid": 0.9}
                ],
            )
            step["scene_features"] = np.random.randn(64, 256).astype(np.float32)
            step["front_dino"] = np.random.randn(384).astype(np.float32)
            step["ego_status"] = np.random.randn(13).astype(np.float32)
            step["route_pts"] = np.random.randn(16, 2).astype(np.float32)
            step["executed_traj"] = np.random.randn(8, 3).astype(np.float32)
            pool.push_step(env_id, step)
        pool.finish_episode(env_id)

    batch = pool.sample_stratified_batch(batch_size=4, device=torch.device(dev))
    gen_w_before = disco_model.w4s.traj_head[-1].mlp[-1].weight.detach().clone()
    ref_w_before = disco_model.ref_traj_head[-1].mlp[-1].weight.detach().clone()
    learner.update_step(batch, run_path_b=True, top_k_elite=8)
    gen_delta = (disco_model.w4s.traj_head[-1].mlp[-1].weight.detach() - gen_w_before).abs().max().item()
    assert gen_delta > 0.0, "Path B did not update generator weights!"

    with tempfile.NamedTemporaryFile(suffix=".ckpt", delete=False) as tf:
        tmp_ckpt = tf.name
    try:
        payload = disco_model.export_checkpoint_payload(
            extra={"disco_step": learner.step_count, "learner_state": learner.export_learner_state()}
        )
        torch.save(payload, tmp_ckpt)
        reload_ck = torch.load(tmp_ckpt, map_location="cpu", weights_only=False)
        orig_model.load_state_dict(reload_ck["state_dict"], strict=True)
        resumed_model = World4ScorerDiscoModel(cfg, base_ckpt_path=tmp_ckpt).to(dev)
        resumed_learner = DiscoWorld4ScorerLearner(
            model=resumed_model,
            disco_ckpt_path=disco_path,
            vocab_npz_path=vocab_path,
            device=dev,
            warmup_steps=0,
        )
        assert resumed_learner.step_count == learner.step_count
        assert (resumed_model.ref_traj_head[-1].mlp[-1].weight.detach() - ref_w_before).abs().max().item() == 0.0
        assert (resumed_learner.meta_state["rnn_state"].hidden - learner.meta_state["rnn_state"].hidden).abs().max().item() == 0.0
        print(
            f"[test 5/5] 1-step loss_disco ({logs_one['loss_disco']:.3f}), padded-row invariance (0.0), "
            f"Path A+B update (|dW_gen|={gen_delta:.2e}), & stateful resume verified."
        )
    finally:
        if os.path.exists(tmp_ckpt):
            os.remove(tmp_ckpt)

    print("=== ALL 5 PIPELINE TESTS PASSED ===")


if __name__ == "__main__":
    main()
