"""Anchor-Gaussian-2 prior in the 10 Hz increment representation for 20-mode Bench2Drive trajectories."""
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F


class AnchorPrior(nn.Module):
    def __init__(self, num_modes: int = 20, asset_path: Optional[str] = None):
        super().__init__()
        if asset_path is None:
            default_local = Path(__file__).resolve().parents[1] / "assets" / "anchor_traj_20_b2d.pt"
            asset_path = str(default_local)
        payload = torch.load(asset_path, map_location="cpu", weights_only=True)
        bank = payload["anchors"][:num_modes, :40].float()
        std = payload["anchor_std"][:num_modes, :40].float()
        if bank.shape != (num_modes, 40, 4) or std.shape != bank.shape:
            raise ValueError(f"Expected a 10 Hz increment anchor bank [{num_modes}, 40, 4], got {tuple(bank.shape)}")
        if not torch.isfinite(bank).all() or not torch.isfinite(std).all() or (std < 0).any():
            raise ValueError("Invalid anchor asset")
        self.register_buffer("mode_bank", bank.contiguous())
        self.register_buffer("mode_bank_std", std.clamp_min(1e-6).contiguous())
        self.register_buffer("state_mean", torch.as_tensor(payload["state_mean"]).float())
        self.register_buffer("state_std", torch.as_tensor(payload["state_std"]).float())
        noise = torch.randn(1, num_modes, 3, 3, generator=torch.Generator().manual_seed(0))
        self.register_buffer("eval_noise", noise, persistent=False)

    def integrate_xy(self, increments: torch.Tensor) -> torch.Tensor:
        xy = increments[..., :2].float() * self.state_std[:2] + self.state_mean[:2]
        return xy.cumsum(dim=-2)[..., 4:40:5, :]

    def forward(self, batch: int) -> torch.Tensor:
        modes = self.mode_bank.unsqueeze(0).expand(batch, -1, -1, -1)
        return self.integrate_xy(self._sample_anchor_gaussian_prior(modes))

    def sample_poses(self, batch: int) -> torch.Tensor:
        xy = self(batch)
        cs = self.mode_bank[:, 4:40:5, 2:4] * self.state_std[2:4] + self.state_mean[2:4]
        cs = F.normalize(cs, dim=-1)
        yaw = torch.atan2(cs[..., 1], cs[..., 0])
        return torch.cat((xy, yaw[None, ..., None].expand(batch, -1, -1, -1)), dim=-1)

    def _sample_anchor_gaussian_prior(self, mode_all: torch.Tensor) -> torch.Tensor:
        B, M, T, _ = mode_all.shape
        sigma_all = self.mode_bank_std[None].expand(B, -1, -1, -1).to(device=mode_all.device, dtype=mode_all.dtype)
        calc_dtype = torch.float32 if mode_all.dtype in (torch.float16, torch.bfloat16) else mode_all.dtype
        anchor_xy = mode_all[..., :2].to(calc_dtype)
        sigma_xy = sigma_all[..., :2].to(calc_dtype).clamp_min(0.0)

        K = min(3, T)
        t = torch.arange(T, device=mode_all.device, dtype=calc_dtype)
        k = torch.arange(K, device=mode_all.device, dtype=calc_dtype)
        basis = torch.cos(torch.pi * k[:, None] * (t[None, :] + 0.5) / T)
        basis = basis / basis.square().sum(dim=0, keepdim=True).sqrt().clamp_min(1e-6)

        eps = (
            torch.randn(B, M, 3, K, device=mode_all.device, dtype=calc_dtype)
            if self.training
            else self.eval_noise.to(device=mode_all.device, dtype=calc_dtype).expand(B, -1, -1, -1)
        )
        z = torch.einsum("bmdk,kt->bmtd", eps, basis)
        z_mul, z_add = z[..., 0], z[..., 1:3]

        anchor_power = anchor_xy.square().sum(dim=-1)
        target_power = sigma_xy.square().sum(dim=-1)
        q_energy = (target_power / anchor_power.clamp_min(1e-8)).sqrt()
        axis_limit = torch.where(
            anchor_xy.abs() > 1e-6,
            sigma_xy / anchor_xy.abs().clamp_min(1e-6),
            torch.full_like(sigma_xy, float("inf")),
        )
        q = torch.minimum(q_energy, axis_limit.min(dim=-1).values).clamp(0.0, 0.25)
        mul_std_xy = q[..., None] * anchor_xy
        add_std_xy = (sigma_xy.square() - mul_std_xy.square()).clamp_min(0.0).sqrt()

        scale = (1.0 + q * z_mul).clamp(0.25, 1.75)
        delta_xy = anchor_xy * (scale[..., None] - 1.0) + add_std_xy * z_add
        prior_all = mode_all.clone()
        prior_all[..., :2] = (anchor_xy + delta_xy).to(mode_all.dtype)
        return torch.cat([prior_all[..., :2], F.normalize(prior_all[..., 2:4], dim=-1, eps=1e-6)], dim=-1)
