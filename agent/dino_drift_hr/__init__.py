"""DinoDrift-HR: Vision-only multi-modal planner with MR-CMBD and CLIV-Scorer.

Zero World4Scorer dependency. Designed to drop directly into ``/root/HR/agent/dino_drift_hr/``.
"""
from .config import DinoDriftHRConfig
from .encoder import FourViewEncoder, load_visual_backbone_weights, preprocess_four_view_rgb
from .planner import DinoDriftHead
from .hr_teacher import HRv2WorldModelCore, load_hr_v2_teacher
from .belief_adapter import CameraToBeliefAdapter, MultiRateBeliefFilter, MRCMBDLoss
from .cliv_scorer import DifferentiableKinematicBridge, CLIVScorer
from .model import DinoDriftHRModel

__all__ = [
    "DinoDriftHRConfig",
    "FourViewEncoder",
    "load_visual_backbone_weights",
    "preprocess_four_view_rgb",
    "DinoDriftHead",
    "HRv2WorldModelCore",
    "load_hr_v2_teacher",
    "CameraToBeliefAdapter",
    "MultiRateBeliefFilter",
    "MRCMBDLoss",
    "DifferentiableKinematicBridge",
    "CLIVScorer",
    "DinoDriftHRModel",
]
