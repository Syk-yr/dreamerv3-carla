"""Four-view DINOv2-S/14 + LoRA visual encoder (64 scene tokens) with pure visual warm-start.

Strictly visual-only: extracts only DINOv2 backbone, Q/V LoRA, register scene tokens, and neck
projection weights. Zero external planner/scorer dependencies.
"""
import logging
import math
import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
from torch import nn
from torch.nn import functional as F

LOG = logging.getLogger(__name__)

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


def preprocess_four_view_rgb(
    images: torch.Tensor,
    image_size: Tuple[int, int] = (1148, 672),
    clamp_val: Optional[float] = 5.0,
) -> torch.Tensor:
    """Unified 4-view RGB resize + ImageNet normalization for training and closed-loop inference.

    Args:
        images: ``[B, 4, 3, H, W]`` or ``[4, 3, H, W]`` RGB tensor in uint8 ``[0, 255]``
            or float ``[0, 1]`` (or float ``[0, 255]`` when max > 1.5).
        image_size: Target ``(width, height)`` tuple (default ``(1148, 672)``).
        clamp_val: Optional symmetric clamp on normalized values (default ``5.0``).
    """
    squeeze = images.ndim == 4
    if squeeze:
        images = images.unsqueeze(0)
    if images.ndim != 5 or images.shape[1:3] != (4, 3):
        raise ValueError(f"Expected [B, 4, 3, H, W] or [4, 3, H, W] RGB tensor, got {tuple(images.shape)}")
    width, height = int(image_size[0]), int(image_size[1])
    flat = images.flatten(0, 1)
    if flat.dtype == torch.uint8:
        x = flat.float() / 255.0
    else:
        x = flat.float()
        if x.numel() and x.max() > 1.5:
            x = x / 255.0
    if x.shape[-2:] != (height, width):
        x = F.interpolate(x, size=(height, width), mode="bicubic", align_corners=False, antialias=True)
    mean = x.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    x = (x - mean) / std
    if clamp_val is not None:
        x = x.clamp(-float(clamp_val), float(clamp_val))
    out = x.reshape(images.shape[0], 4, 3, height, width)
    return out.squeeze(0) if squeeze else out


class LoRAQKV(nn.Module):
    """Low-rank Q/V adaptation wrapping a frozen ViT attention QKV projection."""

    def __init__(self, qkv: nn.Linear, rank: int):
        super().__init__()
        self.qkv = qkv
        dim = qkv.in_features
        self.linear_a_q = nn.Linear(dim, rank, bias=False)
        self.linear_b_q = nn.Linear(rank, dim, bias=False)
        self.linear_a_v = nn.Linear(dim, rank, bias=False)
        self.linear_b_v = nn.Linear(rank, dim, bias=False)
        for a, b in ((self.linear_a_q, self.linear_b_q), (self.linear_a_v, self.linear_b_v)):
            nn.init.kaiming_uniform_(a.weight, a=math.sqrt(5))
            nn.init.zeros_(b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        return torch.cat(
            (q + self.linear_b_q(self.linear_a_q(x)), k, v + self.linear_b_v(self.linear_a_v(x))),
            dim=-1,
        )


def grid_mask(images: torch.Tensor) -> torch.Tensor:
    """Training-only GridMask with shared stripes (ratio=0.5, mode=1, rotation=0)."""
    height, width = images.shape[-2:]
    if torch.rand(()).item() >= 0.7:
        return images
    spacing = torch.randint(2, height, ()).item()
    offsets = torch.randint(spacing, (2,)).tolist()
    thickness = min(max(int(0.5 * spacing + 0.5), 1), spacing - 1)

    def stripes(length: int, offset: int) -> torch.Tensor:
        extent = int(1.5 * length)
        coord = torch.arange(length, device=images.device) + (extent - length) // 2 - offset
        return (coord >= 0) & (coord < extent // spacing * spacing) & (coord.remainder(spacing) < thickness)

    keep = stripes(height, offsets[0])[:, None] | stripes(width, offsets[1])[None, :]
    return images * keep


class FourViewEncoder(nn.Module):
    """Four-view DINOv2-S/14 (+ optional Q/V LoRA) emitting 64 register scene tokens."""

    def __init__(self, config, *, official_pretrained: bool = False):
        super().__init__()
        import timm

        size = tuple(reversed(config.image_size))  # (H, W)
        kwargs = {}
        if official_pretrained and getattr(config, "dino_weights_path", None):
            if not Path(config.dino_weights_path).is_file():
                raise FileNotFoundError(config.dino_weights_path)
            kwargs["pretrained_cfg_overlay"] = {"file": str(config.dino_weights_path)}
        self.backbone = timm.create_model(
            config.backbone_name.removeprefix("timm/"),
            pretrained=official_pretrained,
            num_classes=0,
            img_size=size,
            **kwargs,
        )
        self.backbone.requires_grad_(False)
        self.grad_checkpointing = bool(getattr(config, "grad_checkpointing", False))
        self.use_lora = bool(getattr(config, "use_lora", True))
        if self.use_lora:
            for block in self.backbone.blocks:
                block.attn.qkv = LoRAQKV(block.attn.qkv, int(config.lora_rank))
        self.scene_embeds = nn.Parameter(
            torch.randn(1, 4, int(config.num_scene_tokens_per_cam), 384) * 1e-6
        )
        self.neck = nn.Linear(384, int(config.scene_dim))
        self.use_grid_mask = bool(getattr(config, "use_grid_mask", False))
        self.normalize_clamp = getattr(config, "normalize_clamp", None)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(
        self,
        image: torch.Tensor,
        *,
        return_front: bool = False,
        patch_pool_size: Optional[Tuple[int, int]] = None,
        geo_bev_projector: Optional[nn.Module] = None,
    ):
        if image.ndim != 5 or image.shape[1:3] != (4, 3):
            raise ValueError("FourViewEncoder expects [B, 4, 3, H, W] in F0,B0,L0,R0 order")
        batch = image.shape[0]
        if image.dtype == torch.uint8:
            pixels = (image.flatten(0, 1).float() / 255.0 - self.mean) / self.std
            if self.normalize_clamp is not None:
                pixels = pixels.clamp(-float(self.normalize_clamp), float(self.normalize_clamp))
        elif image.is_floating_point():
            pixels = image.flatten(0, 1)
        else:
            raise ValueError("FourViewEncoder expects uint8 or pre-normalized floating-point [B, 4, 3, H, W]")
        if self.training and self.use_grid_mask:
            pixels = grid_mask(pixels)
        vit = self.backbone
        backbone_trainable = self.scene_embeds.requires_grad or any(p.requires_grad for p in vit.parameters())
        front = None
        pooled_patches = None
        geo_bev_vis = None
        with torch.set_grad_enabled(torch.is_grad_enabled() and backbone_trainable):
            tokens = vit._pos_embed(vit.patch_embed(pixels))
            registers = self.scene_embeds.expand(batch, -1, -1, -1).flatten(0, 1).to(tokens.dtype)
            tokens = vit.norm_pre(vit.patch_drop(torch.cat((registers, tokens), dim=1)))
            if self.grad_checkpointing and self.training and torch.is_grad_enabled() and backbone_trainable:
                from torch.utils.checkpoint import checkpoint

                for block in vit.blocks:
                    tokens = checkpoint(block, tokens, use_reentrant=False)
            else:
                tokens = vit.blocks(tokens)
            registers = vit.norm(tokens[:, : registers.shape[1]])
            if return_front or patch_pool_size is not None or geo_bev_projector is not None:
                h, w = vit.patch_embed.grid_size
                patch_norm = vit.norm(tokens[:, -h * w:]).reshape(batch * 4, h, w, -1)
                if return_front:
                    # F0 is the first of each four consecutive views. Exclude all prefix tokens.
                    front = patch_norm[0::4]
                if patch_pool_size is not None:
                    ph, pw = int(patch_pool_size[0]), int(patch_pool_size[1])
                    pooled = F.adaptive_avg_pool2d(patch_norm.permute(0, 3, 1, 2), (ph, pw))
                    pooled_patches = pooled.flatten(2).transpose(1, 2).reshape(batch, 4 * ph * pw, -1)
                if geo_bev_projector is not None:
                    geo_bev_vis = geo_bev_projector(patch_norm)
        scene = self.neck(registers).reshape(batch, -1, self.neck.out_features)
        if geo_bev_projector is not None:
            if return_front and patch_pool_size is not None:
                return scene, front, pooled_patches, geo_bev_vis
            if return_front:
                return scene, front, geo_bev_vis
            if patch_pool_size is not None:
                return scene, pooled_patches, geo_bev_vis
            return scene, geo_bev_vis
        if return_front and patch_pool_size is not None:
            return scene, front, pooled_patches
        if return_front:
            return scene, front
        if patch_pool_size is not None:
            return scene, pooled_patches
        return scene


def _read_raw_state_dict(ckpt_path: str) -> Dict[str, torch.Tensor]:
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(f"Visual warm-start checkpoint not found: {ckpt_path}")
    if path.suffix == ".safetensors":
        import safetensors.torch as st

        raw = st.load_file(str(path), device="cpu")
    else:
        try:
            payload = torch.load(str(path), map_location="cpu", weights_only=True)
        except (pickle.UnpicklingError, RuntimeError):
            payload = torch.load(str(path), map_location="cpu", weights_only=False)
        raw = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    cleaned: Dict[str, torch.Tensor] = {}
    for k, v in raw.items():
        if not isinstance(v, torch.Tensor):
            continue
        while k.startswith(("module.", "agent.", "_model.", "_drivor_model.")):
            k = k.split(".", 1)[1]
        cleaned[k] = v
    return cleaned


def _resample_pos_embed_if_needed(
    encoder: FourViewEncoder, visual: Dict[str, torch.Tensor]
) -> None:
    pos = visual.get("backbone.pos_embed")
    if pos is None:
        return
    target_grid = tuple(encoder.backbone.patch_embed.grid_size)
    prefixes = 0 if encoder.backbone.no_embed_class else encoder.backbone.num_prefix_tokens
    n_patches = pos.shape[1] - prefixes
    if n_patches == math.prod(target_grid):
        return
    # Infer old_size from common DINOv2 grids (48x82 for 672x1148, or square e.g. 37x37 for 518x518).
    if n_patches == 48 * 82:
        old_size = (48, 82)
    else:
        side = int(round(math.sqrt(n_patches)))
        if side * side != n_patches:
            return
        old_size = (side, side)
    from timm.layers import resample_abs_pos_embed

    visual["backbone.pos_embed"] = resample_abs_pos_embed(
        pos, new_size=target_grid, old_size=old_size, num_prefix_tokens=prefixes
    )


def load_visual_backbone_weights(
    encoder: FourViewEncoder,
    ckpt_path: str,
    *,
    strict: bool = False,
) -> Dict[str, int]:
    """Extract ONLY visual DINOv2 + LoRA + scene_embeds + neck tensors into ``FourViewEncoder``.

    Supports:
      1. ``dino_drift_hr`` / ``vision.*`` / ``encoder.*`` checkpoints,
      2. Image-backbone checkpoints storing ``image_backbone.model.*`` / ``image_backbone.neck.*``,
      3. Pure timm DINOv2 ``.safetensors`` / ``.pt`` checkpoints (auto-maps ``attn.qkv`` into LoRA base).

    Explicitly ignores every non-visual key (planner, scorer, critic, head, etc.).
    """
    raw = _read_raw_state_dict(ckpt_path)
    target_keys = set(encoder.state_dict().keys())
    visual: Dict[str, torch.Tensor] = {}

    for k, v in raw.items():
        mapped: Optional[str] = None
        if k in target_keys:
            mapped = k
        elif k.startswith("vision."):
            sub = k[len("vision.") :]
            if sub in target_keys:
                mapped = sub
        elif k.startswith("encoder."):
            sub = k[len("encoder.") :]
            if sub in target_keys:
                mapped = sub
        elif k == "scene_embeds" and "scene_embeds" in target_keys:
            mapped = "scene_embeds"
        elif k.startswith("image_backbone.neck."):
            sub = k[len("image_backbone.") :]
            if sub in target_keys:
                mapped = sub
        elif k.startswith("image_backbone.model."):
            sub = k[len("image_backbone.model.") :].removeprefix("lora_vit.")
            cand = "backbone." + sub
            if cand in target_keys:
                mapped = cand
        elif ("backbone." + k) in target_keys:
            mapped = "backbone." + k
        elif encoder.use_lora and ".attn.qkv." in k and ".attn.qkv.qkv." not in k:
            sub = k.removeprefix("backbone.").removeprefix("vision.backbone.")
            cand = "backbone." + sub.replace(".attn.qkv.", ".attn.qkv.qkv.")
            if cand in target_keys:
                mapped = cand

        if mapped is not None:
            visual[mapped] = v

    if not visual:
        raise ValueError(f"No compatible DINOv2 visual weights found in {ckpt_path}")

    _resample_pos_embed_if_needed(encoder, visual)
    missing, unexpected = encoder.load_state_dict(visual, strict=strict)
    LOG.info(
        "Warm-started FourViewEncoder from %s: loaded=%d missing=%d unexpected=%d",
        ckpt_path,
        len(visual),
        len(missing),
        len(unexpected),
    )
    return {"loaded": len(visual), "missing": len(missing), "unexpected": len(unexpected)}
