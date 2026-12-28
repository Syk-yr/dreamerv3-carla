"""Configuration dataclass for DinoDrift-HR (zero World4Scorer dependency)."""
from dataclasses import dataclass, field
from typing import Optional, Tuple


B2D_CAMERA_ORDER: Tuple[str, ...] = (
    "rgb_front",
    "rgb_back",
    "rgb_front_left",
    "rgb_front_right",
)
B2D_RAW_SIZE: Tuple[int, int] = (1600, 900)       # (W, H)
B2D_MODEL_SIZE: Tuple[int, int] = (1148, 672)     # (W, H) = (82*14, 48*14)
B2D_XY_NORM_BOUNDS: Tuple[float, float, float, float] = (-1.1505, 46.6161, -24.3427, 49.5481)

HR_BEV_CHANNELS: int = 18
HR_BEV_SIZE: int = 128
HR_BEV_PPM: float = 2.5
HR_BEV_EV_TO_BOTTOM: int = 24
HR_BEV_HISTORY_IDX: Tuple[int, ...] = (-16, -11, -6, -1)
HR_STATE_DIM: int = 10
HR_EMBED_CNN_DIM: int = 8192   # 512 * 4 * 4 from ConvEncoder(depth=32, minres=4, 128x128)
HR_EMBED_MLP_DIM: int = 512
HR_EMBED_DIM: int = HR_EMBED_CNN_DIM + HR_EMBED_MLP_DIM  # 8704
HR_DETER_DIM: int = 512
HR_STOCH_DIM: int = 32
HR_DISCRETE_DIM: int = 32
HR_FEAT_DIM: int = HR_STOCH_DIM * HR_DISCRETE_DIM + HR_DETER_DIM  # 1536
HR_B2D_HORIZONS: Tuple[int, ...] = (5, 10, 15, 30)
HR_B2D_WEIGHTS: Tuple[float, ...] = (0.15, 0.20, 0.30, 0.35)


@dataclass
class DinoDriftHRConfig:
    # Camera & visual encoder (FourViewEncoder: DINOv2-S/14 + LoRA -> 64 scene tokens)
    camera_names: Tuple[str, ...] = B2D_CAMERA_ORDER
    backbone_name: str = "vit_small_patch14_reg4_dinov2.lvd142m"
    image_size: Tuple[int, int] = B2D_MODEL_SIZE  # (width, height)
    use_lora: bool = True
    lora_rank: int = 32
    num_scene_tokens_per_cam: int = 16            # 4 * 16 = 64 scene tokens
    scene_dim: int = 256
    use_grid_mask: bool = False
    normalize_clamp: Optional[float] = 5.0
    grad_checkpointing: bool = False
    visual_warmstart_path: Optional[str] = None
    dino_weights_path: Optional[str] = None

    # Planner head (DinoDriftHead: 20 modes x 8 poses @ 2Hz = 4.0s)
    ego_dim: int = 13
    num_modes: int = 20
    hidden_dim: int = 192
    decoder_depth: int = 3
    num_heads: int = 6
    is_seg_decoder: bool = True
    action_len: int = 4
    action_overlap: int = 2
    prior_context_type: str = "scene_attn"
    xy_norm_bounds: Tuple[float, float, float, float] = B2D_XY_NORM_BOUNDS
    anchor_path: Optional[str] = None
    condition_on_belief: bool = True

    # HR-v2 Teacher World Model specs
    hr_ckpt_path: Optional[str] = None
    hr_config_path: Optional[str] = None
    hr_bev_channels: int = HR_BEV_CHANNELS
    hr_bev_size: int = HR_BEV_SIZE
    hr_state_dim: int = HR_STATE_DIM
    hr_embed_cnn_dim: int = HR_EMBED_CNN_DIM
    hr_embed_mlp_dim: int = HR_EMBED_MLP_DIM
    hr_deter_dim: int = HR_DETER_DIM
    hr_stoch_dim: int = HR_STOCH_DIM
    hr_discrete_dim: int = HR_DISCRETE_DIM
    hr_feat_dim: int = HR_FEAT_DIM
    hr_discount: float = 0.997
    hr_b2d_horizons: Tuple[int, ...] = HR_B2D_HORIZONS
    hr_b2d_weights: Tuple[float, ...] = HR_B2D_WEIGHTS

    # Innovation 1: MR-CMBD (Camera-to-Belief Adapter + Multi-Rate Bayesian Filter)
    belief_num_layers: int = 2
    belief_num_heads: int = 8
    belief_dim: int = 256
    belief_num_spatial_queries: int = 16          # 4x4 grid matching ConvEncoder output
    belief_dropout: float = 0.05
    multirate_substeps: int = 5                   # 5 x 10Hz actions per 2Hz visual frame
    use_aux_bev_head: bool = True                 # Training-only 32x32 BEV semantic decoder
    aux_bev_channels: Tuple[int, ...] = (0, 1, 4, 5, 13, 17)
    # (0: road, 1: route, 4: static, 5: tl_red, 13: vehicles_t, 17: walkers_t)
    aux_bev_res: int = 32
    kl_free_nats: float = 0.5
    loss_kl_weight: float = 1.0
    loss_deter_weight: float = 1.0
    loss_embed_weight: float = 0.5
    loss_aux_bev_weight: float = 0.5
    seq_inter_weight: float = 0.35                # Weight for intermediate-step MR-CMBD alignment when seq_len > 2
    scene_noise_std: float = 0.0                  # Optional train-only Gaussian jitter on frozen scene tokens

    # Innovation 2: CLIV-Scorer (Counterfactual Latent Imagination Value Scorer)
    cliv_horizon: int = 30                        # H in [15, 30], default 30 (3.0s @ 10Hz)
    cliv_beta_epist: float = 0.25                 # Epistemic uncertainty penalty beta
    cliv_wheelbase: float = 2.875                 # Lincoln MKZ 2020 wheelbase (m)
    cliv_max_steer_rad: float = 1.22              # ~70 deg CARLA max wheel steer angle
    cliv_max_accel: float = 4.0                   # m/s^2 for acc_cmd = +1
    cliv_max_decel: float = 6.0                   # m/s^2 for acc_cmd = -1
    cliv_use_kinematic_residual: bool = False
    cliv_value_shift: float = 10.0                # Ensures shifted Bellman utility > 0 before S_safe gating
    cliv_imag_loss_weight: float = 1.0
    cliv_imag_latent_weight: float = 1.0
    cliv_imag_q_weight: float = 0.25
    cliv_imag_b2d_weight: float = 0.15            # Down-weighted from 0.5 to prevent noisy teacher B2D risk leakage
    cliv_safety_anchor_weight: float = 1.5        # Strengthened physical safety conjugate anchoring
    cliv_anchor_ped_static_weight: float = 2.0    # Extra weight for pedestrian/cyclist & static-object negatives
    cliv_ranking_weight: float = 0.5
    cliv_use_dual_safety_gate: bool = True        # Conservative fusion with Stage-1 PhysSafetyScorerHead gate
    cliv_dual_gate_mode: str = "min"              # "min" or "geom"
    cliv_use_bev_route_compliance: bool = True    # Use BEV ch1 route mask in non-borrowing/junction scenes for gt_offroad
    cliv_bev_route_gt_thresh: float = 0.85
    cliv_bev_route_cand_thresh: float = 0.85

    # Stage-1 (zero-W4S) generator training weights
    stage1_rec_weight: float = 1.0
    stage1_drift_weight: float = 0.05
    stage1_overlap_weight: float = 0.1
    stage1_future_dino_weight: float = 0.25
    stage1_embed_align_weight: float = 0.25
    stage1_temperatures: Tuple[float, ...] = (0.02, 0.05, 0.2)
    future_dino_dim: int = 384

    def validate(self) -> None:
        if not (15 <= int(self.cliv_horizon) <= 30):
            raise ValueError(f"cliv_horizon must be in [15, 30], got {self.cliv_horizon}")
        if self.belief_num_spatial_queries != 16:
            raise ValueError("belief_num_spatial_queries must be 16 (4x4 spatial BEV grid)")
        if self.hr_embed_cnn_dim != 16 * 512:
            raise ValueError(f"Expected hr_embed_cnn_dim=8192, got {self.hr_embed_cnn_dim}")
