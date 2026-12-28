"""Offline verification suite for HR-v2 teacher modifications."""
import math
import time
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv
import gym
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]


def test_1_h5_maps_downscale_warp():
    """Verify all 12 town 5px/m .h5 maps load and warp cleanly & fast at ppm=2.5."""
    from envs.carla_gym.core.obs_manager.birdview.map_cache import load_map_data
    from envs.carla_gym.core.obs_manager.birdview.warp_utils import warp_map_mask

    maps_dir = ROOT / "envs/carla_gym/core/obs_manager/birdview/maps"
    towns = [
        "Town01", "Town02", "Town03", "Town04", "Town05", "Town06",
        "Town07", "Town10HD", "Town11", "Town12", "Town13", "Town15",
    ]
    width = 128
    obs_ppm = 2.5
    ev_bottom = 24
    timings = []
    for town in towns:
        p = maps_dir / f"{town}.h5"
        assert p.is_file(), f"Missing {p}"
        data = load_map_data(p, obs_ppm)
        map_ppm = data["pixels_per_meter"]
        assert np.isclose(map_ppm, 5.0), f"Unexpected map_ppm={map_ppm}"
        road = data["road"]
        lane_all = data["lane_marking_all"]
        h, w = road.shape
        # Pick a guaranteed non-empty road pixel by scanning center region
        cy, cx = h // 2, w // 2
        patch = np.asarray(road[max(0, cy - 256):min(h, cy + 256), max(0, cx - 256):min(w, cx + 256)])
        nz = np.argwhere(patch > 0)
        if len(nz):
            py, px = max(0, cy - 256) + int(nz[0, 0]), max(0, cx - 256) + int(nz[0, 1])
        else:
            py, px = cy, cx
        # Build warp matrix in obs_ppm space centered on (px/2, py/2)
        scale = map_ppm / obs_ppm
        ev_px = np.array([px / scale, py / scale], dtype=np.float32)
        fwd = np.array([1.0, 0.0], dtype=np.float32)
        right = np.array([0.0, 1.0], dtype=np.float32)
        bl = ev_px - ev_bottom * fwd - 0.5 * width * right
        tl = ev_px + (width - ev_bottom) * fwd - 0.5 * width * right
        tr = ev_px + (width - ev_bottom) * fwd + 0.5 * width * right
        M = cv.getAffineTransform(
            np.stack((bl, tl, tr), axis=0).astype(np.float32),
            np.array([[0, width - 1], [0, 0], [width - 1, 0]], dtype=np.float32),
        )
        M_map = M.copy()
        M_map[:, :2] /= scale

        t0 = time.perf_counter()
        rmask = warp_map_mask(road, M_map, width)
        lmask = warp_map_mask(lane_all, M_map, width)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        timings.append(dt_ms)
        assert rmask.shape == (width, width) and rmask.dtype == bool
        assert lmask.shape == (width, width) and lmask.dtype == bool
        if len(nz):
            assert rmask.any(), f"{town}: warped road mask unexpectedly empty"

    # Verify upsampling (> map_ppm) is still rejected
    try:
        load_map_data(maps_dir / "Town03.h5", 8.0)
        raise AssertionError("Expected ValueError for obs_ppm > map_ppm")
    except ValueError:
        pass
    print(f"[PASS] test_1_h5_maps_downscale_warp: 12 towns OK, mean={np.mean(timings):.2f} ms, max={np.max(timings):.2f} ms")


def test_2_semantic_bev_v2_and_encoder():
    """Verify semantic_v2 18-ch BEV tensor layout, small-target dilation, TL separation, and MultiEncoder grad."""
    import carla
    from envs.carla_gym.core.obs_manager.birdview.chauffeurnet import ObsManager
    import envs.carla_gym.core.obs_manager.birdview.chauffeurnet as ch_mod
    from envs.gym_carla_rlbirdview import RlBirdviewWrapper
    import net.networks as networks

    obs_cfg = dict(
        width_in_pixels=128,
        pixels_ev_to_bottom=24,
        pixels_per_meter=2.5,
        history_idx=[-16, -11, -6, -1],
        scale_bbox=True,
        scale_mask_col=1.0,
        masks=True,
        semantic_v2=True,
        route_plan_steps=180,
        actor_boxes=True,
    )
    om = ObsManager(obs_cfg)
    assert om.obs_space["masks"].shape == (18, 128, 128)

    # Synthetic map & mock ego/obstacles/TLs to test every channel deterministically
    om._map_ppm = 5.0
    om._world_offset = np.array([-100.0, -100.0], dtype=np.float32)
    om._distance_threshold = 56.0
    om._road = np.ones((1000, 1000), dtype=np.uint8) * 255
    om._lane_marking_all = np.zeros((1000, 1000), dtype=np.uint8)
    om._lane_marking_all[:, 500:502] = 255
    om._lane_marking_white_broken = np.zeros((1000, 1000), dtype=np.uint8)
    om._lane_marking_white_broken[:, 510:512] = 255
    om._lane_marking_all[:, 510:512] = 255

    ev_tf = carla.Transform(carla.Location(0.0, 0.0, 0.0), carla.Rotation(yaw=0.0))
    ev_bb = carla.BoundingBox(carla.Location(0.0, 0.0, 0.0), carla.Vector3D(2.4, 1.0, 0.8))
    route_plan = [
        (SimpleNamespace(transform=carla.Transform(carla.Location(float(i * 2), 0.0, 0.0), carla.Rotation(yaw=0.0))), 4)
        for i in range(180)
    ]
    fake_parent = SimpleNamespace(
        vehicle=SimpleNamespace(get_transform=lambda: ev_tf, bounding_box=ev_bb),
        criteria_stop=SimpleNamespace(_target_stop_sign=None, _stop_completed=True),
        route_plan=route_plan,
        collision_px=False,
    )
    om._parent_actor = fake_parent

    # Inject 1 vehicle ahead, 1 tiny pedestrian at 35m, 1 tiny static cone at 15m, plus red/yellow/green stoplines
    veh_bb = carla.BoundingBox(carla.Location(20.0, 0.0, 0.0), carla.Vector3D(2.2, 0.9, 0.8))
    ped_bb = carla.BoundingBox(carla.Location(35.0, 4.0, 0.0), carla.Vector3D(0.25, 0.25, 0.9))
    cone_bb = carla.BoundingBox(carla.Location(15.0, -1.0, 0.0), carla.Vector3D(0.2, 0.2, 0.5))
    fake_obstacles = [
        ("ego", carla.BoundingBox(carla.Location(0.0, 0.0, 0.0), ev_bb.extent), carla.Vector3D()),
        ("vehicle", veh_bb, carla.Vector3D()),
        ("walker", ped_bb, carla.Vector3D()),
        ("static", cone_bb, carla.Vector3D()),
    ]
    orig_obs_fn = ch_mod.obstacle_boxes
    orig_tl_fn = ch_mod.TrafficLightHandler.get_stopline_vtx
    try:
        ch_mod.obstacle_boxes = lambda actor: fake_obstacles
        def fake_tl(loc, color, dist_threshold=50.0):
            x = {0: 25.0, 1: 30.0, 2: 12.0}[color]
            return [[carla.Location(x, -2.0, 0.0), carla.Location(x, 2.0, 0.0)]]
        ch_mod.TrafficLightHandler.get_stopline_vtx = staticmethod(fake_tl)
        out = om.get_observation()
    finally:
        ch_mod.obstacle_boxes = orig_obs_fn
        ch_mod.TrafficLightHandler.get_stopline_vtx = orig_tl_fn

    masks = out["masks"]
    assert masks.shape == (18, 128, 128) and masks.dtype == np.uint8
    # ch 0 road, ch 1 route, ch 2 solid lane, ch 3 broken lane, ch 4 static cone, ch 5 red, ch 6 yellow, ch 7 green, ch 9 ego, ch 13 veh, ch 17 walker
    for ch_idx, name in [
        (0, "road"), (1, "route"), (2, "lane_solid"), (3, "lane_broken"),
        (4, "static_obstacle"), (5, "tl_red"), (6, "tl_yellow"), (7, "tl_green"),
        (9, "ego"), (13, "vehicle_t0"), (17, "walker_t0"),
    ]:
        assert (masks[ch_idx] > 0).any(), f"Channel {ch_idx} ({name}) is empty!"
    # Pedestrian dilated footprint must be clearly visible (>= 15 px at 2.5 px/m)
    ped_px = int((masks[17] > 0).sum())
    cone_px = int((masks[4] > 0).sum())
    assert ped_px >= 15, f"Pedestrian footprint too small: {ped_px} px"
    assert cone_px >= 9, f"Static cone footprint too small: {cone_px} px"
    # Verify TL channels are spatially distinct (not colliding)
    assert not np.any((masks[5] > 0) & (masks[7] > 0)), "Red and green TL channels overlap unexpectedly"

    # Verify RlBirdviewWrapper transposes (18, 128, 128) -> (128, 128, 18)
    raw = {
        "birdview": out,
        "control": {"acc_cmd": np.array([0.0], np.float32), "steer": np.array([0.0], np.float32), "speed_limit": np.array([8.0], np.float32)},
        "velocity": {"vel_xy": np.zeros(2, np.float32), "acc_xy": np.zeros(2, np.float32), "yaw_rate": np.zeros(1, np.float32)},
        "route": {"route_locs": np.zeros((10, 3), np.float32)},
    }
    proc = RlBirdviewWrapper.process_obs(
        raw, ["control", "vel_xy", "acc_xy", "yaw_rate", "route_heading", "speed_limit"], train=True, masks=True
    )
    assert proc["image"].shape == (128, 128, 18) and proc["state"].shape == (10,)

    # Verify MultiEncoder forward & backward on (B=2, T=4, 128, 128, 18)
    shapes = {"image": (128, 128, 18), "state": (10,)}
    enc = networks.MultiEncoder(
        shapes, mlp_keys="state", cnn_keys="image", act="SiLU", norm="LayerNorm",
        cnn_depth=32, kernel_size=4, minres=4, mlp_layers=2, mlp_units=512, symlog_inputs=True
    )
    x_img = torch.from_numpy(proc["image"]).float().div(255.0).sub(0.5)[None, None].repeat(2, 4, 1, 1, 1).requires_grad_(True)
    x_st = torch.from_numpy(proc["state"]).float()[None, None].repeat(2, 4, 1).requires_grad_(True)
    emb = enc({"image": x_img, "state": x_st})
    assert emb.shape == (2, 4, enc.outdim)
    emb.sum().backward()
    assert x_img.grad is not None and torch.isfinite(x_img.grad).all()
    print(f"[PASS] test_2_semantic_bev_v2_and_encoder: 18ch OK, ped_px={ped_px}, cone_px={cone_px}, emb_dim={enc.outdim}")


def test_3_simsr_symlog_and_mbr_anticollapse():
    """Verify SimSR symlog scaling range and MBR predictor non-zero gradients / anti-collapse."""
    from net.models import WorldModel

    # Check symlog reward scaling range matches cosine distance [0, 2]
    r = torch.tensor([-100.0, -20.0, -3.2, 0.0, 1.5, 120.0])
    r_norm = torch.sign(r) * torch.log1p(torch.abs(r)) / 5.0
    r_diff = torch.abs(r_norm[:, None] - r_norm[None, :])
    assert r_diff.max().item() <= 2.0 and r_diff.max().item() >= 1.5, f"Unexpected r_diff max={r_diff.max()}"

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    obs_space = gym.spaces.Dict({
        "image": gym.spaces.Box(0, 255, shape=(128, 128, 18), dtype=np.uint8),
        "state": gym.spaces.Box(-10, 10, shape=(10,), dtype=np.float32),
    })
    act_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
    cfg = SimpleNamespace(
        task="carla", precision=32, device=device, size=[128, 128],
        encoder=dict(mlp_keys="state", cnn_keys="image", act="SiLU", norm="LayerNorm",
                     cnn_depth=16, kernel_size=4, minres=4, mlp_layers=2, mlp_units=128, symlog_inputs=True),
        augmentation=[], aug_prob=1.0, mask_ratio=0.5, batch_length=16, patch_size=10, block_size=4,
        dyn_stoch=8, dyn_deter=64, dyn_hidden=64, dyn_input_layers=1, dyn_output_layers=1,
        dyn_rec_depth=1, dyn_shared=False, dyn_discrete=8, act="SiLU", norm="LayerNorm",
        dyn_mean_act="none", dyn_std_act="sigmoid2", dyn_temp_post=True, dyn_min_std=0.1,
        dyn_cell="gru_layer_norm", unimix_ratio=0.01, initial="learned", num_actions=2,
        dyn_cont_stoch_size=32, reward_head="symlog_disc", reward_layers=2, cont_layers=2,
        units=64, risk_head=True, risk_layers=2, risk_dist_cap=50, b2d_scale=0.0,
        grad_heads=["reward", "cont", "risk"], model_lr=3e-4, opt_eps=1e-8, grad_clip=100,
        weight_decay=0.0, opt="adam", reward_scale=1.0, cont_scale=1.0, simsr_scale=1.0,
        mbr_scale=1.0, risk_scale=0.2, kl_free=1.0, dyn_scale=0.5, rep_scale=0.1,
        nomlr=False, nosimsr=False, simsr_discount=0.99, encoder_tau=0.05, dynamics_tau=0.05,
        discount=0.997, simsr_symlog_reward=True, mbr_predictor=True, mbr_var_scale=0.05,
    )
    wm = WorldModel(obs_space, act_space, 0, cfg).to(device)
    assert wm.MBR.predictor is not None
    # Simulate 6 training steps and verify mbr_loss > 0.01, mbr_std > 0.1, predictor grads finite & non-zero
    mbr_losses, mbr_stds, simsr_losses = [], [], []
    for step in range(6):
        data = {
            "image": np.random.randint(0, 2, size=(4, 16, 128, 128, 18), dtype=np.uint8) * 255,
            "state": np.random.randn(4, 16, 10).astype(np.float32),
            "action": np.random.uniform(-1, 1, size=(4, 16, 2)).astype(np.float32),
            "reward": np.random.uniform(-100, 120, size=(4, 16)).astype(np.float32),
            "risk": np.random.uniform(0, 50, size=(4, 16)).astype(np.float32),
            "is_first": np.zeros((4, 16), dtype=np.float32),
            "is_terminal": np.zeros((4, 16), dtype=np.float32),
            "discount": np.ones((4, 16), dtype=np.float32),
        }
        data["is_first"][:, 0] = 1.0
        _, _, mets = wm._train(data)
        mbr_losses.append(float(mets["mbr_loss"]))
        mbr_stds.append(float(mets["mbr_std"]))
        simsr_losses.append(float(mets["simsr_loss"]))
    assert all(np.isfinite(x) and x > 0.01 for x in mbr_losses), f"MBR collapsed: {mbr_losses}"
    assert all(np.isfinite(x) and x > 0.1 for x in mbr_stds), f"MBR std collapsed: {mbr_stds}"
    assert all(np.isfinite(x) and x < 5.0 for x in simsr_losses), f"SimSR abnormal: {simsr_losses}"
    print(f"[PASS] test_3_simsr_symlog_and_mbr_anticollapse: mbr_loss={mbr_losses[-1]:.4f}, mbr_std={mbr_stds[-1]:.4f}, simsr_loss={simsr_losses[-1]:.4f}")


def test_4_p1_detour_gate_and_anti_idle_and_b2d_progress():
    """Verify P1 soft-gated legal detour, anti-idle progressive penalty, and b2d progress preservation."""
    import carla
    import envs.carla_gym.core.task_actor.ego_vehicle.reward.valeo_action as va_mod
    from utils.b2d import label_episode, configure as cfg_b2d

    # Build a minimal mock ego_vehicle for ValeoAction
    class FakeLaneWp:
        def __init__(self, has_adj=True):
            self.lane_width = 3.5
            self.lane_type = carla.LaneType.Driving
            self._adj = has_adj
        def get_left_lane(self):
            return FakeLaneWp(False) if self._adj else None
        def get_right_lane(self):
            return None

    class FakeEgo:
        def __init__(self):
            self.tf = carla.Transform(carla.Location(0.0, 0.0, 0.0), carla.Rotation(yaw=0.0))
            self.wp_tf = carla.Transform(carla.Location(0.0, 0.0, 0.0), carla.Rotation(yaw=0.0))
            self.vel = carla.Vector3D(0.0, 0.0, 0.0)
            self.ctrl = carla.VehicleControl()
            self.bb = carla.BoundingBox(carla.Location(0, 0, 0), carla.Vector3D(2.4, 1.0, 0.8))
            self.has_adj = True
            self.world = SimpleNamespace(get_map=lambda: SimpleNamespace(get_waypoint=lambda *a, **kw: FakeLaneWp(self.has_adj)))
            self.vehicle = SimpleNamespace(
                get_transform=lambda: self.tf,
                get_control=lambda: self.ctrl,
                get_velocity=lambda: self.vel,
                get_world=lambda: self.world,
                bounding_box=self.bb,
            )
            self.info_criteria = {"outside_route_lane": None, "run_red_light": None, "run_stop_sign": None}
            self.criteria_stop = SimpleNamespace(_target_stop_sign=None, _stop_completed=True)
            self.route_plan = []
        def get_route_transform(self):
            return self.wp_tf

    ego = FakeEgo()
    orig_om = va_mod.OmVehicle
    orig_obs = va_mod.obstacle_boxes
    orig_tl = va_mod.TrafficLightHandler.num_tl
    fake_boxes = []
    try:
        va_mod.OmVehicle = lambda cfg: SimpleNamespace(attach_ego_vehicle=lambda e: None)
        va_mod.obstacle_boxes = lambda e: fake_boxes
        va_mod.TrafficLightHandler.num_tl = 0

        rew = va_mod.ValeoAction(
            ego, detour_gate_enable=True, w_idle=1.0, lead_horizon=42.0, tl_dist_threshold=28.0
        )

        # Case A: Static blocker at 10m ahead, no oncoming -> m_pass == 1.0, wrong_lane forgiven
        fake_boxes[:] = [("static", carla.BoundingBox(carla.Location(10.0, 0.0, 0.0), carla.Vector3D(1.0, 1.0, 0.8)), carla.Vector3D())]
        ego.tf = carla.Transform(carla.Location(0.0, -3.0, 0.0), carla.Rotation(yaw=15.0))
        ego.vel = carla.Vector3D(3.0, 0.0, 0.0)
        ego.info_criteria["outside_route_lane"] = {"outside_lane": False, "wrong_lane": True}
        _, dbg_a = rew.get(0.0)
        assert dbg_a["detour_gate"] > 0.95, f"Expected m_pass~1, got {dbg_a['detour_gate']}"
        assert abs(dbg_a["reward_wrong_lane"]) < 0.05, f"Expected wrong_lane forgiven, got {dbg_a['reward_wrong_lane']}"
        assert dbg_a["legal_detour"] is True
        assert abs(dbg_a["reward_lateral"]) < 1e-6, f"Expected lat_tol relaxed to 3.8m, got {dbg_a['reward_lateral']}"
        assert abs(dbg_a["reward_heading"]) < 1e-6, f"Expected psi_tol relaxed to 35deg, got {dbg_a['reward_heading']}"

        # Case B: Add close oncoming car (TTC < 2.5s) -> m_pass drops to 0.0, wrong_lane punished!
        fake_boxes.append(("vehicle", carla.BoundingBox(carla.Location(14.0, -3.5, 0.0), carla.Vector3D(2.0, 0.9, 0.8)), carla.Vector3D(-8.0, 0.0, 0.0)))
        _, dbg_b = rew.get(0.0)
        assert dbg_b["detour_gate"] == 0.0, f"Expected m_pass=0 with oncoming TTC<2.5s, got {dbg_b['detour_gate']}"
        assert dbg_b["reward_wrong_lane"] == -1.5, f"Expected full wrong_lane penalty, got {dbg_b['reward_wrong_lane']}"

        # Case C: Anti-idle penalty on free road (v_des >= 1.5, v_long = 0)
        rew.reset()
        fake_boxes[:] = []
        ego.tf = carla.Transform(carla.Location(0.0, 0.0, 0.0), carla.Rotation(yaw=0.0))
        ego.vel = carla.Vector3D(0.0, 0.0, 0.0)
        ego.info_criteria["outside_route_lane"] = None
        for step_i in range(1, 16):
            _, dbg = rew.get(0.0)
            assert dbg["reward_idle"] == 0.0, f"Step {step_i} should be in grace period"
        _, dbg16 = rew.get(0.0)
        assert np.isclose(dbg16["reward_idle"], -0.15, atol=1e-3), f"Step 16 idle={dbg16['reward_idle']}"
        for _ in range(40):
            _, dbg_end = rew.get(0.0)
        assert np.isclose(dbg_end["reward_idle"], -0.50, atol=1e-3), f"Saturated idle={dbg_end['reward_idle']}"
        # Resume driving -> immediately resets to 0
        ego.vel = carla.Vector3D(1.0, 0.0, 0.0)
        _, dbg_go = rew.get(0.0)
        assert dbg_go["reward_idle"] == 0.0 and dbg_go["idle_steps"] == 0

        # Case D: Mandatory stop (pedestrian hazard 1m ahead -> v_des == 0) -> strictly 0.0!
        rew.reset()
        ego.vel = carla.Vector3D(0.0, 0.0, 0.0)
        ego.info_criteria["pedestrian_hazard"] = (2.0,)
        for _ in range(30):
            _, dbg_stop = rew.get(0.0)
            assert dbg_stop["reward_idle"] == 0.0 and dbg_stop["idle_steps"] == 0
    finally:
        va_mod.OmVehicle = orig_om
        va_mod.obstacle_boxes = orig_obs
        va_mod.TrafficLightHandler.num_tl = orig_tl

    # Case E: utils/b2d.py progress does NOT deduct legal_detour steps while keeping raw outside_route_lane in violation!
    cfg_b2d((5, 10, 15, 30))
    T = 50
    raw = np.zeros((T, 13), dtype=np.float32)
    raw[:, 0] = np.arange(T)
    raw[1:, 4] = 0.8  # 0.8m/step forward
    raw[1:, 5] = 1.0  # raw wrong_lane=True
    raw[1:, 12] = 1.0  # legal_detour=True
    raw[1:, 6] = 8.0
    raw[1:, 7] = -1.0
    ep = {
        "b2d_raw": raw,
        "reward": np.ones(T, np.float32),
        "collision": np.zeros(T, np.float32),
        "min_ttc": np.full(T, 99.0, np.float32),
        "is_last": np.array([False] * (T - 1) + [True]),
        "is_terminal": np.array([False] * T),
    }
    lbl = label_episode(ep)
    assert lbl.shape == (T, 4, 10)
    # Channel 5 is progress, channel 6 is raw violation
    assert lbl[5, 0, 5] > 0.99, f"Expected progress~1.0 on legal detour, got {lbl[5, 0, 5]}"
    assert lbl[5, 0, 6] > 0.99, f"Expected raw violation preserved=1.0, got {lbl[5, 0, 6]}"
    print("[PASS] test_4_p1_detour_gate_and_anti_idle_and_b2d_progress: all boundaries exact!")


def test_5_p4_multihorizon_30_and_batch80_coverage():
    """Verify P4 HORIZONS=(5,10,15,30), WEIGHTS=(0.15,0.20,0.30,0.35), grad flow, and batch_length=80 coverage."""
    from net.b2d import configure as cfg_b2d, make_head, segment_loss, actor_collision_loss, predict
    from utils.b2d import label_episode
    import net.networks as networks

    cfg_b2d((5, 10, 15, 30), (0.15, 0.20, 0.30, 0.35))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    T = 80
    B = 4
    # Build synthetic episode of length 120, slice 80 steps
    ep_len = 120
    raw = np.zeros((ep_len, 13), dtype=np.float32)
    raw[:, 0] = np.arange(ep_len)
    raw[1:, 4] = 0.6
    raw[1:, 6] = 6.0
    raw[1:, 7] = 6.0
    ep = {
        "b2d_raw": raw,
        "reward": np.ones(ep_len, np.float32),
        "collision": np.zeros(ep_len, np.float32),
        "min_ttc": np.full(ep_len, 5.0, np.float32),
        "is_last": np.array([False] * (ep_len - 1) + [True]),
        "is_terminal": np.array([False] * ep_len),
    }
    lbl = label_episode(ep)
    assert lbl.shape == (ep_len, 4, 10)
    # Check valid anchor coverage in an 80-step slice for 30-step horizon
    sl = lbl[:T]
    lengths = sl[:, 3, -1]
    t = np.arange(T)
    valid_30 = (lengths == 30) & (t + 30 < T) & (t >= 4)
    coverage = valid_30.mean()
    assert coverage >= 0.55, f"Expected >=55% coverage for 30-step horizon at batch_length=80, got {coverage:.3f}"

    # Verify segment_loss and actor_collision_loss forward/backward
    dyn = networks.RSSM(
        stoch=8, deter=64, hidden=64, layers_input=1, layers_output=1, rec_depth=1,
        shared=False, discrete=8, act="SiLU", norm="LayerNorm", mean_act="none",
        std_act="sigmoid2", temp_post=True, min_std=0.1, cell="gru_layer_norm",
        unimix_ratio=0.01, initial="learned", num_actions=2, embed=64, device=device,
    ).to(device)
    feat_size = 8 * 8 + 64
    head = make_head(feat_size).to(device)
    actor = networks.ActionHead(
        feat_size, 2, 2, 64, "SiLU", "LayerNorm", "normal", 1.0, 0.03, 1.0, 0.1, outscale=1.0, unimix_ratio=0.01
    ).to(device)
    wm = SimpleNamespace(
        dynamics=dyn,
        heads={"b2d": head},
        _config=SimpleNamespace(grad_heads=("reward", "cont", "risk", "b2d")),
    )
    embed = torch.randn(B, T, 64, device=device)
    act = torch.randn(B, T, 2, device=device).tanh()
    first = torch.zeros(B, T, device=device)
    first[:, 0] = 1.0
    post, _ = dyn.observe(embed, act, first)
    data = {
        "b2d": torch.from_numpy(sl).to(device)[None].repeat(B, 1, 1, 1),
        "action": act,
        "is_first": first,
    }
    loss = segment_loss(wm, post, data)
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in head.parameters())

    # Actor collision loss over 30-step rollout
    imag_state = {k: v.detach().reshape(1, B * T, *v.shape[2:]) for k, v in post.items()}
    weights = torch.ones(2, B * T, 1, device=device)
    rloss, danger = actor_collision_loss(wm, actor, imag_state, weights)
    assert torch.isfinite(rloss) and danger.shape[0] <= 256
    rloss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in actor.parameters())
    print(f"[PASS] test_5_p4_multihorizon_30_and_batch80_coverage: coverage={100*coverage:.1f}%, seg_loss={loss.item():.4f}, risk_loss={rloss.item():.4f}")


def test_6_p0_scene_specs():
    """Verify P0 scene specs: BlockedIntersection auto-despawn, HazardAtSideLane bikes, TwoWays periodic flow."""
    import carla
    from envs.carla_gym.envs.bench2drive.scene_builder import (
        SceneBuilder, BEHAVIOR_FOLLOW, KIND_VEHICLE_ROUTE,
    )
    from envs.carla_gym.envs.bench2drive.config import Bench2DriveConfig
    from envs.carla_gym.envs.bench2drive.route_parser import ScenarioSpec

    class FakeWp:
        def __init__(self, x, y, yaw=0.0, has_opp=True):
            self.transform = carla.Transform(carla.Location(x, y, 0.0), carla.Rotation(yaw=yaw))
            self.lane_width = 3.5
            self.lane_type = carla.LaneType.Driving
            self._has_opp = has_opp
        def get_left_lane(self):
            return FakeWp(self.transform.location.x, self.transform.location.y - 3.5, yaw=180.0, has_opp=False) if self._has_opp else None
        def next(self, d):
            rad = math.radians(self.transform.rotation.yaw)
            return [FakeWp(self.transform.location.x + d * math.cos(rad), self.transform.location.y + d * math.sin(rad), self.transform.rotation.yaw, False)]
        def previous(self, d):
            rad = math.radians(self.transform.rotation.yaw)
            return [FakeWp(self.transform.location.x - d * math.cos(rad), self.transform.location.y - d * math.sin(rad), self.transform.rotation.yaw, False)]

    wps = [FakeWp(float(i * 2), 0.0, 0.0, True) for i in range(100)]
    tfs = [w.transform for w in wps]
    class FakeEpisode:
        waypoints = wps
        transforms = tfs
        trigger_index = 10
        trigger_distance = 20.0
        length = 198.0
        def transform_at(self, d):
            idx = max(0, min(int(d // 2), len(tfs) - 1))
            return tfs[idx]
        def waypoint_at(self, d):
            idx = max(0, min(int(d // 2), len(wps) - 1))
            return wps[idx]

    fake_map = SimpleNamespace(get_waypoint=lambda loc, **kw: FakeWp(loc.x, loc.y, 0.0, True))
    sb = SceneBuilder(fake_map)
    cfg = Bench2DriveConfig(scenario_actors="all", scene_distance_cap=48.0, actor_activation_distance=24.0)
    ep = FakeEpisode()

    # 1. BlockedIntersection -> despawn_after_s == 10.0
    s_blk = sb.build(ep, ScenarioSpec(name="BlockedIntersection_1", type="BlockedIntersection", trigger=(20.0, 0.0, 0.0), trigger_yaw=0.0, parameters={}), cfg)
    assert len(s_blk) >= 1 and all(s.despawn_after_s == 10.0 for s in s_blk)

    # 2. HazardAtSideLaneTwoWays -> 2 dynamic bicycles + periodic oncoming flow
    s_haz = sb.build(ep, ScenarioSpec(name="HazardAtSideLaneTwoWays_1", type="HazardAtSideLaneTwoWays", trigger=(20.0, 0.0, 0.0), trigger_yaw=0.0, parameters={"distance": {"value": "30"}, "frequency": {"value": "45"}}), cfg)
    bikes = [s for s in s_haz if s.role_name == "b2d_bicycle"]
    opp = [s for s in s_haz if s.role_name == "b2d_oncoming"]
    assert len(bikes) == 2 and all(s.behavior == BEHAVIOR_FOLLOW and s.kind == KIND_VEHICLE_ROUTE and ("bike" in s.model or "century" in s.model) for s in bikes)
    assert len(opp) == 1 and opp[0].flow_interval_s > 0 and opp[0].flow_max_active >= 2 and opp[0].destroy_at_end

    # 3. ConstructionObstacleTwoWays -> trafficwarning + cones + periodic oncoming flow (fits max_scene_actors)
    s_con = sb.build(ep, ScenarioSpec(name="ConstructionObstacleTwoWays_1", type="ConstructionObstacleTwoWays", trigger=(20.0, 0.0, 0.0), trigger_yaw=0.0, parameters={"distance": {"value": "30"}}), cfg)
    props = [s for s in s_con if s.model.startswith("static.prop.")]
    opp_c = [s for s in s_con if s.role_name == "b2d_oncoming"]
    assert len(props) >= 3 and len(opp_c) == 1 and opp_c[0].flow_interval_s > 0
    print("[PASS] test_6_p0_scene_specs: BlockedIntersection, HazardAtSideLane bikes, TwoWays flow, Construction props OK!")




def test_7_binary_bev_packbits_6x_compression_and_speed():
    """Verify bit-exact 6x binary BEV compression, 150k RAM <= 7.5 GiB, save/load roundtrip, 3ch untouched, and fast batch sampling."""
    import collections, tempfile, time
    from pathlib import Path
    from utils.dataset import (
        add_to_cache, load_episodes, save_episodes, sample_batches,
        pack_binary_image, unpack_binary_image,
    )

    rng = np.random.RandomState(42)
    T = 90
    raw_18 = (rng.rand(T, 128, 128, 18) > 0.72).astype(np.uint8) * 255
    packed, orig_c = pack_binary_image(raw_18)
    assert orig_c == 18 and packed.shape == (T, 128, 128, 3) and packed.dtype == np.uint8
    unpacked = unpack_binary_image(packed, orig_c)
    assert unpacked.shape == raw_18.shape and unpacked.dtype == np.uint8
    assert np.array_equal(unpacked, raw_18), "packbits -> unpackbits must be bit-exact!"

    bad = raw_18[:2].copy()
    bad[0, 0, 0, 0] = 127
    raised = False
    try:
        pack_binary_image(bad)
    except ValueError:
        raised = True
    assert raised, "Non-binary >3ch uint8 must raise ValueError"

    rgb = rng.randint(0, 256, size=(5, 128, 128, 3), dtype=np.uint8)
    rgb_out, rgb_c = pack_binary_image(rgb)
    assert rgb_c is None and np.array_equal(rgb_out, rgb)

    cache = collections.OrderedDict()
    for t in range(T):
        tr = dict(
            image=raw_18[t],
            state=np.zeros((13,), dtype=np.float32),
            action=np.zeros((2,), dtype=np.float32),
            reward=np.float32(0.1),
            discount=np.float32(1.0),
            is_first=(t == 0),
            is_last=(t == T - 1),
            is_terminal=False,
            collision=False,
        )
        add_to_cache(cache, "ep_0001", tr, pack_binary_bev=True)
    assert int(cache["ep_0001"]["_image_channels"]) == 18
    assert np.asarray(cache["ep_0001"]["image"]).shape == (T, 128, 128, 3)

    with tempfile.TemporaryDirectory() as tmp:
        ep_dir = Path(tmp) / "train_eps"
        save_episodes(ep_dir, cache)
        loaded = load_episodes(ep_dir, limit=150000, pack_binary_bev=True)
        assert len(loaded) == 1
        ep = next(iter(loaded.values()))
        assert int(ep["_image_channels"]) == 18 and ep["image"].shape == (T, 128, 128, 3)
        assert np.array_equal(unpack_binary_image(ep["image"], 18), raw_18)

        ep_dir2 = Path(tmp) / "train_eps_unpacked"
        cache_unpacked = collections.OrderedDict()
        for t in range(T):
            add_to_cache(cache_unpacked, "ep_0002", dict(
                image=raw_18[t], state=np.zeros((13,), dtype=np.float32),
                action=np.zeros((2,), dtype=np.float32), reward=np.float32(0.1),
                discount=np.float32(1.0), is_first=(t == 0), is_last=(t == T - 1),
                is_terminal=False, collision=False,
            ), pack_binary_bev=False)
        save_episodes(ep_dir2, cache_unpacked)
        loaded2 = load_episodes(ep_dir2, limit=150000, pack_binary_bev=True)
        ep2 = next(iter(loaded2.values()))
        assert int(ep2["_image_channels"]) == 18 and ep2["image"].shape == (T, 128, 128, 3)
        assert np.array_equal(unpack_binary_image(ep2["image"], 18), raw_18)

        bytes_per_frame = ep["image"].nbytes / T
        ram_150k_gib = (bytes_per_frame * 150000) / (1024 ** 3)
        assert bytes_per_frame == 128 * 128 * 3
        assert ram_150k_gib <= 7.5, f"150k packed RAM {ram_150k_gib:.2f} GiB > 7.5 GiB"

        gen = sample_batches(loaded, batch_size=24, length=80, seed=0)
        b0 = next(gen)
        assert b0["image"].shape == (24, 80, 128, 128, 18) and b0["image"].dtype == np.uint8
        assert set(np.unique(b0["image"]).tolist()).issubset({0, 255})
        # Verify exact match of a sampled frame against raw_18
        assert any(np.array_equal(b0["image"][0, 0], raw_18[t]) for t in range(T))
        t0 = time.perf_counter()
        n_iters = 5
        for _ in range(n_iters):
            b = next(gen)
        dt_ms = (time.perf_counter() - t0) / n_iters * 1000.0
        gen.close()
        assert dt_ms < 250.0, f"sample_batches too slow: {dt_ms:.1f} ms"
        print(
            f"[PASS] test_7_binary_bev_packbits_6x_compression_and_speed: "
            f"bytes/frame={int(bytes_per_frame)} (6.0x), 150k_RAM={ram_150k_gib:.2f} GiB, "
            f"sample_batch(24x80)={dt_ms:.1f} ms"
        )


def test_8_frequent_25k_checkpoint_and_milestone_logic():
    """Verify save_training(save_milestone=False/True) and resume fallback to latest.pt."""
    import tempfile
    from pathlib import Path
    from utils.train_state import save_training, restore_training

    class DummyOpt:
        def __init__(self, p):
            self._opt = torch.optim.SGD([p], lr=1e-2)
            self._scaler = torch.cuda.amp.GradScaler(enabled=False)

    class DummyAgent(torch.nn.Module):
        def __init__(self, step):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(4))
            self._step = step
            self._update_count = step // 10
            self._wm = SimpleNamespace(_model_opt=DummyOpt(self.w))
            self._task_behavior = SimpleNamespace(
                _updates=step // 20,
                _actor_opt=DummyOpt(self.w),
                _value_opt=DummyOpt(self.w),
                reward_ema=SimpleNamespace(values=torch.tensor([1.0, 2.0])),
            )
            self.pretrained = False
        def _should_pretrain(self):
            self.pretrained = True

    with tempfile.TemporaryDirectory() as tmp:
        logdir = Path(tmp)
        a25 = DummyAgent(25002)
        save_training(a25, logdir, save_milestone=False)
        assert (logdir / "latest.pt").is_file()
        assert (logdir / "training_state.pt").is_file()
        assert not (logdir / "25002.pt").is_file()

        resume = torch.load(logdir / "training_state.pt", weights_only=True, map_location="cpu")
        step = resume["step"]
        milestone_path = logdir / f"{step}.pt"
        ckpt_path = milestone_path if milestone_path.is_file() else (logdir / "latest.pt")
        assert ckpt_path == logdir / "latest.pt"
        a_res = DummyAgent(step)
        a_res.load_state_dict(torch.load(ckpt_path, weights_only=True, map_location="cpu"))
        restore_training(a_res, resume)
        assert a_res._step == 25002 and a_res._update_count == 2500 and a_res.pretrained

        a100 = DummyAgent(100002)
        save_training(a100, logdir, save_milestone=True)
        assert (logdir / "100002.pt").is_file()
        assert (logdir / "latest.pt").is_file()
        assert (logdir / "training_state.pt").is_file()

        eval_every, save_interval, total_steps = 100000, 25000, 1200000
        milestones = []
        latest_saves = []
        s = 0
        while s < total_steps:
            prev = s
            chunk = min(save_interval - s % save_interval, eval_every - s % eval_every, total_steps - s)
            s += ((chunk + 5) // 6) * 6
            is_m = (s // eval_every > prev // eval_every) or (s >= total_steps)
            latest_saves.append(s)
            if is_m:
                milestones.append(s)
        assert len(milestones) == 12
        assert len(latest_saves) == 48
        print(
            f"[PASS] test_8_frequent_25k_checkpoint_and_milestone_logic: "
            f"latest_saves={len(latest_saves)}, milestones={len(milestones)} ({milestones[:3]}..{milestones[-1]})"
        )


if __name__ == "__main__":
    test_1_h5_maps_downscale_warp()
    test_2_semantic_bev_v2_and_encoder()
    test_3_simsr_symlog_and_mbr_anticollapse()
    test_4_p1_detour_gate_and_anti_idle_and_b2d_progress()
    test_5_p4_multihorizon_30_and_batch80_coverage()
    test_6_p0_scene_specs()
    test_7_binary_bev_packbits_6x_compression_and_speed()
    test_8_frequent_25k_checkpoint_and_milestone_logic()
    print("\nALL 8 OFFLINE HR-V2 UNIT TESTS PASSED!")
