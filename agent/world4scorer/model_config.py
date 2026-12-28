"""World4Scorer model configuration and ego-status input for Bench2Drive.

build_b2d_config() is the configuration of the Bench2Drive models (the NAVSIM
architecture with its 4-camera, 1148x672 input). build_ego_status() builds the ego
vector exactly as the NAVSIM feature builder does, optionally with the route target
point appended.
"""
from omegaconf import OmegaConf

from discorl.cameras import build_ego_status, _command_to_onehot


def build_b2d_config(dino_weights_path: str, realized_future_emb_path: str = "",
                     ego_status_dim: int = 11) -> OmegaConf:
    """ego_status_dim 11 = route-blind model, 13 = route-point model."""
    cfg = {
        # ---- sensor channels (4-cam, no lidar) ----
        "cam_f0": [3],
        "cam_l0": [3],
        "cam_l1": [],
        "cam_l2": [],
        "cam_r0": [3],
        "cam_r1": [],
        "cam_r2": [],
        "cam_b0": [3],
        "lidar_pc": [],

        # ---- image ----
        "image_size": [1148, 672],   # (width, height) — must match ckpt training size
        "lidar_image_size": [518, 518],

        # ---- model arch ----
        "num_scene_tokens": 16,
        "tf_d_model": 256,
        "tf_d_ffn": 1024,
        "num_poses": 8,
        "proposal_num": 64,
        "ref_num": 4,
        "scorer_ref_num": 4,

        # ---- trajectory flags ----
        "one_token_per_traj": True,
        "full_history_status": False,
        "long_trajectory_additional_poses": 2,   # training-only target; does not touch proposals

        # ---- image backbone ----
        "image_backbone": {
            "model_name": "timm/vit_small_patch14_reg4_dinov2.lvd142m",
            "model_weights": dino_weights_path,
            "use_lora": True,
            "lora_rank": 32,
            "finetune": False,
            "use_feature_pooling": False,
            "focus_front_cam": False,
            "compress_fc": False,
        },
        "lidar_backbone": {
            "model_name": "timm/vit_small_patch14_reg4_dinov2.lvd142m",
            "model_weights": dino_weights_path,
            "use_lora": False,
            "lora_rank": 0,
            "finetune": False,
            "use_feature_pooling": False,
            "focus_front_cam": False,
            "compress_fc": False,
        },

        # ---- lidar geometry (unused but required by config schema) ----
        "lidar_min_x": -35, "lidar_max_x": 35,
        "lidar_min_y": -35, "lidar_max_y": 35,
        "lidar_max_height": 100.0, "lidar_split_height": 0.2,
        "lidar_use_ground_plane": True, "lidar_hist_max_per_pixel": 5,

        # ---- selection weights ----
        "noc": 1.0, "dac": 1.0, "ddc": 0.0,
        "ttc": 5.0, "ep": 5.0, "comfort": 2.0,

        # ---- scorer aux (all off) ----
        "double_score": False,
        "agent_pred": False,
        "area_pred": False,
        "bev_map": False,
        "bev_agent": False,
        "refiner_num_heads": 1,
        "refiner_ls_values": 0.0,

        # ---- DrivoR flags (not used in forward) ----
        "b2d": False,

        # ---- future loss (training only): weight and gradient scale into the predictor ----
        "realized_future_emb_path": realized_future_emb_path,
        "realized_emb_dim": 384,
        "realized_weight": 0.1,
        "realized_lambda": 0.05,
        "ego_status_dim": int(ego_status_dim),

        # ---- trajectory sampling ----
        "trajectory_sampling": {
            "num_poses": 8,
            "time_horizon": 4.0,
            "interval_length": 0.5,
        },
    }
    return OmegaConf.create(cfg)
