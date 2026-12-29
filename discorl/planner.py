"""Contract between an HR driving planner and the Disco103 learner.

All trajectories use metres, ego x forward, y left and yaw in radians.
The first knot is one interval ahead. A batch contains decisions, never
camera frames from different times mixed into the same observation.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from importlib import import_module
from typing import Mapping

from torch import Tensor, nn

Cache = dict[str, Tensor]


@dataclass
class Plans:
    means: Tensor       # [N, K, H, 3], continuous differentiable generator output
    reference: Tensor   # [N, K, H, 3], frozen base in the same mode slots
    prior: Tensor       # [N, K], base utility on the CURRENT proposals
    scene: Tensor       # [N, D], deterministic state representation
    candidates: Tensor  # [N, K, D], features of the current proposals

    # Optional predictions from the planner itself. No HR reward or simulator labels.
    safety: Tensor | None = None    # [N, K], estimated probability of a safe proposal
    progress: Tensor | None = None  # [N, K], normalized progress
    alignment: Tensor | None = None # [N, K], route score

    patches: Tensor | None = None   # [N, P, F], optional camera field for maneuver exploration

    execution: tuple | None = None  # optional history and changed-path scores

    source_slots: Tensor | None = None  # immutable discrete identities for sampled proposals
    world_features: Tensor | None = None  # [N, K, W], optional world-model candidate channels

    def check(self, planner):
        n = len(self.means)
        k, h, d = planner.modes, planner.horizon, planner.width
        if (self.means.shape != (n, k, h, 3) or self.reference.shape != self.means.shape
                or self.prior.shape != (n, k) or self.scene.shape != (n, d)
                or self.candidates.shape != (n, k, d)):
            raise ValueError(f"Invalid planner outputs for K={k}, H={h}, D={d}")
        for extra in (self.safety, self.progress, self.alignment):
            if extra is not None and extra.shape != self.prior.shape:
                raise ValueError("Planner score shape must match the candidate logits")
        if self.world_features is not None and self.world_features.shape[:2] != self.prior.shape:
            raise ValueError("World-model feature shape must match the candidate logits")
        if self.reference.requires_grad:
            raise ValueError("The reference generator must be frozen")


class Planner(nn.Module, ABC):
    """Adapters expose only trainable generator weights as requires_grad=True.

    Cache tensors have a leading dimension of 1. Cache all random seeds or
    latent noise needed to reconstruct the same mode slots in forward().
    Frozen encoders can be cached. Trainable operations belong in forward().
    """
    # Set to True only for a classifier / black-box prior with no coordinate Jacobian.
    patch_width: int = 0
    world_width: int = 0
    need_patches: bool = False
    sampled_credit: bool = False
    xy_only: bool = False  # the controller ignores heading
    modes: int
    horizon: int
    width: int
    interval: float

    @abstractmethod
    def encode(self, frame: Mapping) -> Cache:
        """Convert one raw HR observation to detached replayable tensors."""

    @abstractmethod
    def forward(self, cache: Cache) -> Plans:
        """Recompute current proposals, features and utility for N decisions."""


def build_planner(cfg, device) -> Planner:
    module, name = cfg.entry_point.split(":")
    planner = getattr(import_module(module), name)(**cfg.kwargs)
    if not isinstance(planner, Planner):
        raise TypeError(f"{cfg.entry_point} must implement discorl.planner.Planner")
    if min(planner.width, planner.modes, planner.horizon) < 2 or planner.interval <= 0:
        raise ValueError("Planner requires at least two modes, two poses and a positive dt")
    if not any(p.requires_grad for p in planner.parameters()):
        raise ValueError("No trajectory generator parameters were enabled")
    return planner.to(device).eval()
