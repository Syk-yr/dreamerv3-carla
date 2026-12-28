"""Comprehensive offline unit tests for HR-v2.5 and Phase 0 Latent Constrained MPC."""
import json
import pathlib
import sys
import time
from types import SimpleNamespace

import gym
import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent.dreamer_agent import Dreamer
from dreamer import get_cfg
from net.b2d import configure as configure_b2d
from net.latent_mpc import LatentConstrainedMPC
from utils.train_state import restore_training, save_training


def _make_spaces():
    obs_space = gym.spaces.Dict({
        "image": gym.spaces.Box(0, 255, shape=(128, 128, 18), dtype=np.uint8),
        "state": gym.spaces.Box(-np.inf, np.inf, shape=(10,), dtype=np.float32),
    })
    act_space = gym.spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
    return obs_space, act_space


def _make_fake_batch(B=4, T=40):
    rng = np.random.default_rng(42)
    img = np.zeros((B, T, 128, 128, 18), dtype=np.uint8)
    # Populate road, route, static cones, vehicles, walkers, red light
    img[..., 0] = 255
    img[:, :, 20:100, 60:68, 1] = 255
    img[:, :, 50:56, 62:66, 4] = 255   # static cone
    img[:, :, 40:44, 62:66, 17] = 255  # walker
    img[:, :, 30:34, 58:70, 5] = 255   # red TL
    img[:, :, 70:78, 60:66, 13] = 255  # vehicle
    b2d = np.zeros((B, T, 4, 10), dtype=np.float32)
    b2d[..., -1] = np.array([5, 10, 15, 30], dtype=np.float32)
    b2d[:, :10, :, 0] = 1.0  # collision event
    b2d[:, 10:20, :, 1] = 1.0  # red light event
    b2d[..., 5] = 0.6  # progress
    b2d[..., 8] = 0.8  # comfort
    is_first = np.zeros((B, T), dtype=np.float32)
    is_first[:, 0] = 1.0
    return {
        "image": img,
        "state": rng.normal(size=(B, T, 10)).astype(np.float32),
        "action": rng.uniform(-1, 1, size=(B, T, 2)).astype(np.float32),
        "reward": rng.uniform(-2, 5, size=(B, T)).astype(np.float32),
        "discount": np.ones((B, T), dtype=np.float32),
        "is_first": is_first,
        "is_terminal": np.zeros((B, T), dtype=np.float32),
        "risk": np.full((B, T), 25.0, dtype=np.float32),
        "risk_valid": np.ones((B, T), dtype=np.float32),
        "b2d": b2d,
    }


def test_hr_v25_config_and_training_step():
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg, _ = get_cfg(["--configs", "hr_v25", "--device", device, "--batch_size", "4", "--batch_length", "40"])
    assert cfg.r2_rssm is True
    assert cfg.ra_simsr is True
    assert cfg.sparse_sem_scale == 0.5
    assert cfg.cmdp_pid_lag is True
    assert cfg.imag_horizon == 25
    assert cfg.actor_smooth_scale == 0.02
    assert cfg.actor_auto_entropy is True
    assert abs(cfg.encoder_tau - 0.01) < 1e-9
    configure_b2d(cfg.b2d_horizons, cfg.b2d_weights)

    obs_space, act_space = _make_spaces()
    cfg.num_actions = 2
    agent = Dreamer(obs_space, act_space, cfg, SimpleNamespace(step=0), None).to(device)
    agent.requires_grad_(False)

    assert "sparse_sem" in agent._wm.heads
    assert hasattr(agent._task_behavior, "lag_lambda")
    assert hasattr(agent._task_behavior, "log_actor_ent_coef")

    batch = _make_fake_batch(B=4, T=40)
    lam_before = agent._task_behavior.lag_lambda.clone()
    ent_before = agent._task_behavior.log_actor_ent_coef.detach().clone()

    for _ in range(3):
        agent._train(batch)

    # Check all metrics are finite & healthy
    for k in ("mbr_loss", "mbr_diag", "mbr_offdiag", "mbr_std", "simsr_loss",
              "sparse_sem_loss", "b2d_loss", "actor_smooth_loss", "actor_ent_coef",
              "cmdp_coll", "cmdp_rule", "cmdp_lane", "cmdp_disc",
              "lag_coll", "lag_rule", "lag_lane", "lag_disc"):
        assert k in agent._metrics, f"Missing metric {k}"
        val = float(np.mean(agent._metrics[k]))
        assert np.isfinite(val), f"Non-finite metric {k}={val}"

    assert float(np.mean(agent._metrics["mbr_loss"])) > 0.01, "R2-RSSM loss collapsed!"
    assert not torch.allclose(lam_before, agent._task_behavior.lag_lambda), "PID lambdas did not update!"
    assert not torch.allclose(ent_before, agent._task_behavior.log_actor_ent_coef), "Auto-entropy did not update!"
    print(
        f"[PASS] HR-v2.5 train step: mbr={np.mean(agent._metrics['mbr_loss']):.4f} "
        f"diag={np.mean(agent._metrics['mbr_diag']):.3f} offdiag={np.mean(agent._metrics['mbr_offdiag']):.4f} "
        f"sparse_sem={np.mean(agent._metrics['sparse_sem_loss']):.4f} "
        f"ent_coef={np.mean(agent._metrics['actor_ent_coef']):.5f} "
        f"lag={agent._task_behavior.lag_lambda.tolist()}"
    )

    # Verify save_training / restore_training round-trip + strict reload
    tmp_dir = pathlib.Path("/tmp/test_hr_v25_ckpt")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    agent._step = 100
    save_training(agent, tmp_dir, save_milestone=True)
    agent2 = Dreamer(obs_space, act_space, cfg, SimpleNamespace(step=100), None).to(device)
    agent2.load_state_dict(torch.load(tmp_dir / "100.pt", map_location="cpu", weights_only=True), strict=True)
    state = torch.load(tmp_dir / "training_state.pt", map_location="cpu", weights_only=True)
    restore_training(agent2, state)
    assert torch.allclose(agent2._task_behavior.lag_lambda, agent._task_behavior.lag_lambda)
    print("[PASS] HR-v2.5 save/restore & strict=True reload")


def test_warmstart_from_real_hr_v2_and_phase0_mpc():
    ckpt_dir = pathlib.Path("/home/syk/b2d_eval_220_local/assets/HR-v2-multitown")
    ckpt_path = ckpt_dir / "1000000.pt"
    cfg_path = ckpt_dir / "config.json"
    if not ckpt_path.is_file():
        print("[SKIP] Real HR-v2 1000000.pt not present locally")
        return

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    obs_space, act_space = _make_spaces()

    # 1. Backward compatibility: load HR-v2 1000000.pt with strict=True under its own config.json
    old_cfg = SimpleNamespace(**json.loads(cfg_path.read_text()))
    old_cfg.device = device
    old_cfg.compile = False
    old_cfg.num_actions = 2
    configure_b2d(getattr(old_cfg, "b2d_horizons", (5, 10, 15)), getattr(old_cfg, "b2d_weights", None))
    old_agent = Dreamer(obs_space, act_space, old_cfg, SimpleNamespace(step=1000000), None).to(device)
    old_agent.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True), strict=True)
    old_agent.eval().requires_grad_(False)
    print("[PASS] Backward compatibility: HR-v2 1000000.pt strict=True reload")

    # 2. Phase 0 Latent Constrained MPC speed & validity benchmark on real 1000000.pt
    mpc = LatentConstrainedMPC(old_agent, num_candidates=32, horizon=30)
    mpc.reset()
    latent = old_agent._wm.dynamics.initial(1)
    # Warm up CUDA
    _ = mpc.plan(latent, ego_speed=5.0)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        act = mpc.plan(latent, ego_speed=5.0)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    assert act.shape == (1, 2) and torch.isfinite(act).all() and act.abs().max() <= 1.0001
    print(f"[PASS] Phase 0 LatentConstrainedMPC (N=32, H=30): action={act[0].tolist()} latency={dt_ms:.2f} ms/step")

    # 3. Warm-start HR-v2.5 from HR-v2 1000000.pt + Actor-Critic Shrink-and-Perturb
    v25_cfg, _ = get_cfg(["--configs", "hr_v25", "--device", device, "--batch_size", "4", "--batch_length", "40"])
    v25_cfg.num_actions = 2
    configure_b2d(v25_cfg.b2d_horizons, v25_cfg.b2d_weights)
    v25_agent = Dreamer(obs_space, act_space, v25_cfg, SimpleNamespace(step=0), None).to(device)
    ws_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    missing, unexpected = v25_agent.load_state_dict(ws_ckpt, strict=False)
    assert len(unexpected) == 0, f"Unexpected keys on warm-start: {unexpected}"
    assert all(
        ("heads.sparse_sem." in k) or (".lag_" in k) or k.endswith(".log_actor_ent_coef")
        for k in missing
    ), f"Unexpected missing keys: {missing}"
    print(f"[PASS] HR-v2.5 warm-start from 1000000.pt: unexpected=0, expected_new_keys={len(missing)}")


if __name__ == "__main__":
    test_hr_v25_config_and_training_step()
    test_warmstart_from_real_hr_v2_and_phase0_mpc()
    print("ALL_HR_V25_TESTS_PASSED")
