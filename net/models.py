import copy
import math
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
# from PIL import ImageColor, Image, ImageDraw, ImageFont
from net.masking_generator import CubeMaskGenerator
from kornia.augmentation import CenterCrop, RandomAffine, RandomCrop, RandomResizedCrop
from kornia.filters import GaussianBlur2d

import net.networks as networks
from net.b2d import actor_cmdp_loss, actor_collision_loss, make_head as make_b2d_head, segment_loss
from net.utils import *

to_np = lambda x: x.detach().cpu().numpy()


class SparseSemHead(nn.Module):
    """Lightweight 64x64x4 decoder for sparse safety-critical BEV semantics.

    Predicts logits for:
      ch 0: static construction props / cones (BEV ch 4)
      ch 1: current pedestrians & cyclists    (BEV ch 17)
      ch 2: red/yellow TL + stop signs        (BEV max(5, 6, 8))
      ch 3: current vehicles                  (BEV ch 13)
    """

    def __init__(self, feat_size: int, out_channels: int = 4, hidden: int = 32):
        super().__init__()
        self.hidden = int(hidden)
        self.fc = nn.Sequential(
            nn.Linear(feat_size, self.hidden * 4 * 4, bias=False),
            nn.LayerNorm(self.hidden * 4 * 4, eps=1e-3),
            nn.SiLU(),
        )
        self.deconv = nn.Sequential(
            nn.ConvTranspose2d(self.hidden, self.hidden, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(self.hidden, self.hidden // 2, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(self.hidden // 2, self.hidden // 2, 4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(self.hidden // 2, out_channels, 4, stride=2, padding=1),
        )
        with torch.no_grad():
            self.deconv[-1].bias.fill_(-3.0)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        lead = feat.shape[:-1]
        x = self.fc(feat.reshape(-1, feat.shape[-1]))
        x = x.view(-1, self.hidden, 4, 4)
        logits = self.deconv(x)  # (N, 4, 64, 64)
        return logits.view(*lead, *logits.shape[1:])


def extract_sparse_sem_targets(clean_image: torch.Tensor) -> torch.Tensor:
    """Extract 64x64x4 binary targets via 2x2 max-pooling from 18ch BEV in [-0.5, 0.5]."""
    # clean_image: (B, T, H, W, C)
    if clean_image.shape[-1] < 18:
        raise ValueError(f"SparseSemHead requires 18ch semantic_v2 BEV, got C={clean_image.shape[-1]}")
    pos = (clean_image > 0.0).float()
    c_static = pos[..., 4]
    c_walker = pos[..., 17]
    c_tl_stop = torch.maximum(torch.maximum(pos[..., 5], pos[..., 6]), pos[..., 8])
    c_vehicle = pos[..., 13]
    target = torch.stack((c_static, c_walker, c_tl_stop, c_vehicle), dim=-3)  # (B, T, 4, 128, 128)
    lead = target.shape[:-3]
    flat = target.reshape(-1, 4, target.shape[-2], target.shape[-1])
    pooled = F.max_pool2d(flat, kernel_size=2, stride=2)  # (N, 4, 64, 64)
    return pooled.view(*lead, 4, pooled.shape[-2], pooled.shape[-1])


def sparse_sem_loss(logits: torch.Tensor, clean_image: torch.Tensor) -> torch.Tensor:
    """Focal-BCE (gamma=2, alpha=0.75) + Soft-Dice loss over the 4 sparse channels."""
    target = extract_sparse_sem_targets(clean_image).to(device=logits.device, dtype=torch.float32)
    logits_f = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits_f, target, reduction="none")
    prob = torch.sigmoid(logits_f)
    pt = torch.where(target > 0.5, prob, 1.0 - prob)
    alpha_t = torch.where(target > 0.5, 0.75, 0.25)
    focal = (alpha_t * (1.0 - pt).pow(2.0) * bce).mean()

    # Soft-Dice computed per channel across the full (B, T, H, W) batch
    p_flat = prob.permute(2, 0, 1, 3, 4).reshape(4, -1)
    t_flat = target.permute(2, 0, 1, 3, 4).reshape(4, -1)
    inter = (p_flat * t_flat).sum(dim=-1)
    denom = p_flat.sum(dim=-1) + t_flat.sum(dim=-1)
    dice = (1.0 - (2.0 * inter + 1.0) / (denom + 1.0)).mean()
    return focal + 0.5 * dice

class Intensity(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        r = torch.randn((x.size(0), 1, 1, 1), device=x.device)
        noise = 1.0 + (self.scale * r.clamp(-2.0, 2.0))
        return x * noise

class MBR(nn.Module):
    def __init__(
        self,
        encoder,
        img_size,
        augmentation,
        aug_prob,
        mask_ratio,
        jumps,
        patch_size,
        block_size,
        device,
        use_predictor=False,
        pred_dim=32,
        var_scale=0.05,
        r2_rssm=False,
        r2_off_diag_weight=0.005,
    ):
        super().__init__()
        self.aug_prob = aug_prob
        self.device = device
        self.jumps = jumps
        self.var_scale = float(var_scale)
        self.r2_rssm = bool(r2_rssm)
        self.r2_off_diag_weight = float(r2_off_diag_weight)
        self.last_diag = 0.0
        self.last_offdiag = 0.0

        self.img_size = img_size
        input_size = img_size // patch_size
        # print('jumps', self.jumps)
        self.masker = CubeMaskGenerator(
            input_size=input_size,
            image_size=img_size,
            clip_size=self.jumps + 1,
            block_size=block_size,
            mask_ratio=mask_ratio,
        )  # 1 for mask, num_grid=input_size

        self.encoder = encoder
        self.target_encoder = copy.deepcopy(encoder)
        if use_predictor:
            hidden_dim = max(128, int(pred_dim) * 4)
            self.predictor = nn.Sequential(
                nn.Linear(int(pred_dim), hidden_dim, bias=False),
                nn.LayerNorm(hidden_dim, eps=1e-3),
                nn.SiLU(),
                nn.Linear(hidden_dim, int(pred_dim)),
            )
        else:
            self.predictor = None

        """ Data augmentation """
        self.intensity = Intensity(scale=0.05)
        self.transforms = []
        self.eval_transforms = []
        self.uses_augmentation = True
        for aug in augmentation:
            if aug == "affine":
                transformation = RandomAffine(5, (0.14, 0.14), (0.9, 1.1), (-5, 5))
                eval_transformation = nn.Identity()
                self.uses_augmentation = True
            elif aug == "crop":
                transformation = RandomCrop((84, 84))
                # Crashes if aug-prob not 1: use CenterCrop((84, 84)) or Resize((84, 84)) in that case.
                eval_transformation = CenterCrop((84, 84))
                self.uses_augmentation = True
                imagesize = 84
            elif aug == "rrc":
                transformation = RandomResizedCrop((100, 100), (0.8, 1))
                eval_transformation = nn.Identity()
                self.uses_augmentation = True
            elif aug == "blur":
                transformation = GaussianBlur2d((5, 5), (1.5, 1.5))
                eval_transformation = nn.Identity()
                self.uses_augmentation = True
            elif aug == "shift":
                transformation = nn.Sequential(
                    nn.ReplicationPad2d(4), RandomCrop((84, 84))
                )
                eval_transformation = nn.Identity()
            elif aug == "intensity":
                transformation = Intensity(scale=0.05)
                eval_transformation = nn.Identity()
            elif aug == "none":
                transformation = eval_transformation = nn.Identity()
            else:
                raise NotImplementedError()
            self.transforms.append(transformation)
            self.eval_transforms.append(eval_transformation)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def apply_transforms(self, transforms, eval_transforms, image):
        if eval_transforms is None:
            for transform in transforms:
                image = transform(image)
        else:
            for transform, eval_transform in zip(transforms, eval_transforms):
                image = maybe_transform(
                    image, transform, eval_transform, p=self.aug_prob
                )
        return image

    @torch.no_grad()
    def transform(self, images, augment=False):
        images = images.float() / 255.0 if images.dtype == torch.uint8 else images
        flat_images = images.reshape(-1, *images.shape[-3:])
        if augment:
            processed_images = self.apply_transforms(
                self.transforms, self.eval_transforms, flat_images
            )
        else:
            processed_images = self.apply_transforms(
                self.eval_transforms, None, flat_images
            )
        processed_images = processed_images.view(
            *images.shape[:-3], *processed_images.shape[1:]
        )
        return processed_images

    def spr_loss(self, latents, target_latents, no_grad=False):
        pred = self.predictor(latents) if self.predictor is not None else latents
        if no_grad:
            with torch.no_grad():
                global_latents = pred
        else:
            global_latents = pred

        with torch.no_grad():
            global_targets = target_latents

        if self.r2_rssm:
            # R2-RSSM Barlow-Twins redundancy-reduction objective across latent dims
            z1 = global_latents.float().reshape(-1, global_latents.shape[-1])
            z2 = global_targets.float().reshape(-1, global_targets.shape[-1])
            n, d = z1.shape
            z1_norm = (z1 - z1.mean(dim=0, keepdim=True)) / (z1.std(dim=0, unbiased=False, keepdim=True) + 1e-4)
            z2_norm = (z2 - z2.mean(dim=0, keepdim=True)) / (z2.std(dim=0, unbiased=False, keepdim=True) + 1e-4)
            c = (z1_norm.T @ z2_norm) / max(n, 1)  # (D, D)
            diag = torch.diagonal(c)
            on_diag = (1.0 - diag).pow(2).mean()
            off_mask = ~torch.eye(d, dtype=torch.bool, device=c.device)
            off_diag = c[off_mask].pow(2).mean() if d > 1 else c.new_tensor(0.0)
            self.last_diag = float(diag.detach().mean().item())
            self.last_offdiag = float(off_diag.detach().item())
            loss = on_diag + self.r2_off_diag_weight * float(d) * off_diag
            if self.var_scale > 0.0:
                flat = latents.float().reshape(-1, latents.shape[-1])
                std = torch.sqrt(flat.var(dim=0, unbiased=False) + 1e-4)
                loss = loss + self.var_scale * F.relu(1.0 - std).mean()
            return loss

        loss = self.norm_mse_loss(global_latents, global_targets, mean=False).mean()
        if self.predictor is not None and self.var_scale > 0.0:
            flat = latents.float().reshape(-1, latents.shape[-1])
            std = torch.sqrt(flat.var(dim=0, unbiased=False) + 1e-4)
            loss = loss + self.var_scale * F.relu(1.0 - std).mean()
        return loss

    def norm_mse_loss(self, f_x1s, f_x2s, mean=True):
        f_x1 = F.normalize(
            f_x1s.float(), p=2.0, dim=-1, eps=1e-3
        )  # (bs*(1+jumps), 512)
        f_x2 = F.normalize(f_x2s.float(), p=2.0, dim=-1, eps=1e-3)
        loss = F.mse_loss(f_x1, f_x2, reduction="none").sum(-1)
        loss = loss.mean(0) if mean else loss
        return loss

class RewardEMA(object):
    """running mean and std"""

    def __init__(self, device, alpha=1e-2):
        self.device = device
        self.values = torch.zeros((2,)).to(device)
        self.alpha = alpha
        self.range = torch.tensor([0.05, 0.95]).to(device)

    def __call__(self, x):
        flat_x = torch.flatten(x.detach())
        x_quantile = torch.quantile(input=flat_x, q=self.range)
        self.values = self.alpha * x_quantile + (1 - self.alpha) * self.values
        scale = torch.clip(self.values[1] - self.values[0], min=1.0)
        offset = self.values[0]
        return offset.detach(), scale.detach()


def _init_risk_head_bias(head, cap=50.0, bins=255, low=-20.0, high=20.0):
    """Bias a two-hot head so its *initial prediction* equals `cap`.

    A constant bias over all bins is a uniform distribution whose mean is the
    bin-range midpoint (0) -> symexp(0) = 0 steps -> "collision now" for every
    state, which would make the imagined risk penalty fire on every step.  The
    right prior is a Gaussian bump around the bucket of `symlog(cap)`.
    """
    with torch.no_grad():
        buckets = torch.linspace(low, high, bins)
        center = torch.log1p(torch.as_tensor(float(cap)))
        width = (buckets[-1] - buckets[0]) / bins
        head.mean_layer.bias.copy_(
            -0.5 * ((buckets - center) / (2.0 * width)) ** 2
        )


class WorldModel(nn.Module):
    def __init__(self, obs_space, act_space, step, config):
        super(WorldModel, self).__init__()
        self._step = step
        self._use_amp = True if config.precision == 16 else False
        self._config = config
        shapes = {k: tuple(v.shape) for k, v in obs_space.spaces.items()}
        self.encoder = networks.MultiEncoder(shapes, **config.encoder)
        self.embed_size = self.encoder.outdim
        self.MBR = MBR(
            encoder=self.encoder,
            img_size=config.size[0],
            augmentation=config.augmentation,
            aug_prob=config.aug_prob,
            mask_ratio=config.mask_ratio,
            jumps=config.batch_length-1, # TODO ???
            patch_size=config.patch_size,
            block_size=config.block_size,
            device=config.device,
            use_predictor=bool(getattr(config, "mbr_predictor", False)),
            pred_dim=int(config.dyn_cont_stoch_size),
            var_scale=float(getattr(config, "mbr_var_scale", 0.05)),
            r2_rssm=bool(getattr(config, "r2_rssm", False)),
            r2_off_diag_weight=float(getattr(config, "r2_off_diag_weight", 0.005)),
        ).to(config.device)
        self.dynamics = networks.RSSM(
            config.dyn_stoch,
            config.dyn_deter,
            config.dyn_hidden,
            config.dyn_input_layers,
            config.dyn_output_layers,
            config.dyn_rec_depth,
            config.dyn_shared,
            config.dyn_discrete,
            config.act,
            config.norm,
            config.dyn_mean_act,
            config.dyn_std_act,
            config.dyn_temp_post,
            config.dyn_min_std,
            config.dyn_cell,
            config.unimix_ratio,
            config.initial,
            config.num_actions,
            self.embed_size,
            config.device,
            config.dyn_cont_stoch_size,
        )
        self.target_dynamics = copy.deepcopy(self.dynamics)
        self.heads = nn.ModuleDict()
        if config.dyn_discrete:
            feat_size = config.dyn_stoch * config.dyn_discrete + config.dyn_deter
        else:
            feat_size = config.dyn_stoch + config.dyn_deter
        if config.reward_head == "symlog_disc":
            self.heads["reward"] = networks.MLP(
                feat_size,  # pytorch version
                (255,),
                config.reward_layers,
                config.units,
                config.act,
                config.norm,
                dist=config.reward_head,
                outscale=0.0,
                device=config.device,
            )
        else:
            self.heads["reward"] = networks.MLP(
                feat_size,  # pytorch version
                [],
                config.reward_layers,
                config.units,
                config.act,
                config.norm,
                dist=config.reward_head,
                outscale=0.0,
                device=config.device,
            )
        self.heads["cont"] = networks.MLP(
            feat_size,  # pytorch version
            [],
            config.cont_layers,
            config.units,
            config.act,
            config.norm,
            dist="binary",
            device=config.device,
        )
        # --- collision risk head ------------------------------------------
        # Regresses "steps to danger" (utils/risk.annotate_episode): the same
        # two-hot head type as `reward`, so the generic
        # `pred.log_prob(data[name])` loop trains it unchanged.  Control derives
        # the score as exp(-distance / tau).
        if getattr(config, "risk_head", True):
            self.heads["risk"] = networks.MLP(
                feat_size,
                (255,),
                getattr(config, "risk_layers", 2),
                config.units,
                config.act,
                config.norm,
                dist="symlog_disc",
                outscale=0.0,
                device=config.device,
            )
            _init_risk_head_bias(
                self.heads["risk"], getattr(config, "risk_dist_cap", 50.0)
            )
        if getattr(config, "b2d_scale", 0) > 0:
            self.heads["b2d"] = make_b2d_head(feat_size)
        if float(getattr(config, "sparse_sem_scale", 0.0)) > 0.0:
            self.heads["sparse_sem"] = SparseSemHead(feat_size, out_channels=4, hidden=32)
        for name in config.grad_heads:
            assert name in self.heads, name
            
        # self.decoder = networks.MultiDecoder(
        #     self.embed_size, shapes, **config.decoder
        # )
        self._model_opt = Optimizer(
            "model",
            self.parameters(),
            config.model_lr,
            config.opt_eps,
            config.grad_clip,
            config.weight_decay,
            opt=config.opt,
            use_amp=self._use_amp,
        )
        self._scales = dict(
            reward=config.reward_scale,
            cont=config.cont_scale,
            simsr=config.simsr_scale,
            mbr=config.mbr_scale,
            risk=float(getattr(config, "risk_scale", 1.0)),
        )
        
    def update_SimSR(self, mask_post_feat, true_post_feat, mask_prior_feat, true_prior_feat, data):
        l2_norm = lambda x: nn.functional.normalize(x, dim=-1, p=2)
        # (batch_size, batch_length, ...)
        
        z_a = l2_norm(mask_post_feat[:, :-1])
        z_b = l2_norm(true_post_feat[:, :-1])
        pred_a = l2_norm(mask_prior_feat[:, 1:])
        pred_b = l2_norm(true_prior_feat[:, 1:])
        # Keep HRSSM's state-associated reward convention. Transitions across
        # replay episode boundaries are excluded below.
        reward = data["reward"][:, :-1]
        if self._config.task == "rms_push_cube":
            reward = reward / 6.5 * 2
        elif self._config.task == "rms_lift_cube":
            reward = reward / 6.5 * 2
        elif self._config.task == "rms_turn_faucet":
            reward = reward / 10 * 2
        elif self._config.task == "rms_peg_insertion_side":
            reward = reward / 25 * 2
        elif self._config.task == "rms_assembling_kits":
            reward = reward / 10 * 2
        elif self._config.task == "rms_plug_charger":
            reward = reward / 50 * 2
        elif self._config.task == "rms_panda_avoid_obstacles":
            reward = reward / 10 * 2
        elif self._config.task == "carla" and getattr(self._config, "simsr_symlog_reward", False):
            reward = torch.sign(reward) * torch.log1p(torch.abs(reward)) / 5.0
        # if not reward.min() >= 0 and reward.max() <= 2:
        #     print(f"Reward range out of [0, 2], min reward = {reward.min()}, max reward = {reward.max()}")
        
        valid = ~data["is_first"][:, 1:].bool()
        z_a, pred_a, reward = z_a[valid], pred_a[valid], reward[valid].unsqueeze(-1)
        z_b, pred_b = z_b[valid], pred_b[valid]
        if not len(reward):
            return mask_post_feat.sum() * 0.0
        
        def compute_dis(features_a, features_b):
            similarity_matrix = torch.matmul(features_a, features_b.T)
            dis = 1-similarity_matrix
            return dis
        
        r_diff = torch.abs(reward.T - reward)
        next_diff = compute_dis(pred_a, pred_b)
        z_diff = compute_dis(z_a, z_b)
        bisimilarity = r_diff + self._config.simsr_discount * next_diff
        if getattr(self._config, "ra_simsr", False) and "b2d" in data:
            # Risk-Aware SimSR: separate states that look reward-similar but differ in 4D safety risk
            b2d = data["b2d"][:, :-1]  # (B, T-1, K, 10)
            b2d_valid = (b2d[..., -1:] > 0).float()  # (B, T-1, K, 1)
            c_step = (b2d[..., :4].clamp(0.0, 1.0) * b2d_valid).sum(dim=2) / b2d_valid.sum(dim=2).clamp_min(1.0)
            c_vec = c_step[valid].float()  # (N, 4)
            cost_diff = torch.cdist(c_vec, c_vec, p=1) / 4.0
            cost_w = float(getattr(self._config, "ra_simsr_cost_weight", 0.5))
            bisimilarity = bisimilarity + cost_w * cost_diff
        loss = torch.nn.HuberLoss()(z_diff, bisimilarity.detach())
        return loss

    def _train(self, data):
        # action (batch_size, batch_length, act_dim)
        # image (batch_size, batch_length, h, w, ch)
        # reward (batch_size, batch_length)
        # discount (batch_size, batch_length)
        data = self.preprocess(data)
        clean_image = data["image"]
        with torch.no_grad():
            true_embed = self.MBR.target_encoder(data)

        if self.MBR.r2_rssm:
            # Preserve full crisp BEV (no 4m x 4m block masking that erases small walkers/cones/stoplines)
            data["image"] = self.MBR.transform(clean_image, augment=True)
        else:
            mask = self.MBR.masker()
            mask = mask[:, None].expand(mask.size(0), clean_image.shape[0], *mask.size()[1:]).transpose(-3, -1).transpose(0, 1)
            masked_image = clean_image * (1 - mask.float().to(self._config.device))
            masked_image = self.MBR.transform(masked_image, augment=True)
            data["image"] = masked_image

        with RequiresGrad(self):
            with torch.amp.autocast('cuda', enabled=self._use_amp):
                embed = self.MBR.encoder(data)
                post, prior = self.dynamics.observe(
                    embed, data["action"], data["is_first"]
                )
                kl_free = self._config.kl_free
                dyn_scale = self._config.dyn_scale
                rep_scale = self._config.rep_scale
                kl_loss, kl_value, dyn_loss, rep_loss = self.dynamics.kl_loss(
                    post, prior, kl_free, dyn_scale, rep_scale
                )
                feat = self.dynamics.get_feat(post)
                preds = {}
                for name, head in self.heads.items():
                    if name in ("b2d", "sparse_sem"):
                        continue  # Trained separately below.
                    grad_head = name in self._config.grad_heads
                    inp = feat if grad_head else feat.detach()
                    pred = head(inp)
                    if type(pred) is dict:
                        preds.update(pred)
                    else:
                        preds[name] = pred
                # preds.update(self.decoder(embed))
                losses = {}
                for name, pred in preds.items():
                    if not self._config.dyn_discrete and name == 'reward':
                        like = pred.log_prob(data[name].unsqueeze(-1))
                    else:
                        like = pred.log_prob(data[name])
                    valid = data.get(f"{name}_valid")
                    if valid is None:
                        loss = -torch.mean(like)
                    else:
                        assert valid.shape == like.shape, (name, valid.shape, like.shape)
                        loss = -(like * valid).sum() / valid.sum().clamp_min(1.0)
                    losses[name] = loss * self._scales.get(name, 1.0)
                prior_feat = self.dynamics.get_feat(prior)
                post_cont_feat = self.dynamics.get_mlp_feat(feat)
                prior_cont_feat = self.dynamics.get_mlp_feat(prior_feat)
                with torch.no_grad():
                    init_state = self.target_dynamics.initial(data["action"].shape[0])
                    prev_post = {key : torch.cat([init_state[key].unsqueeze(1), value], dim=1)[:, :-1] for key, value in post.items()}
                    true_post, true_prior = self.target_dynamics.obs_step_by_prior(prev_post, prior, data["action"], true_embed, data["is_first"])
                    true_post_feat = self.target_dynamics.get_feat(true_post)
                    true_prior_feat = self.target_dynamics.get_feat(true_prior)
                    true_post_cont_feat = self.target_dynamics.get_mlp_feat(true_post_feat)
                if not self._config.nomlr:
                    losses["mbr"] = self.MBR.spr_loss(post_cont_feat, true_post_cont_feat) * self._scales.get("mbr", 1.0)
                if not self._config.nosimsr:
                    losses['simsr'] = self.update_SimSR(feat, true_post_feat, prior_feat, true_prior_feat, data) * self._scales.get("simsr", 1.0)
                if "b2d" in self.heads:
                    losses["b2d"] = self._config.b2d_scale * segment_loss(self, post, data)
                if "sparse_sem" in self.heads:
                    sem_logits = self.heads["sparse_sem"](feat)
                    losses["sparse_sem"] = float(getattr(self._config, "sparse_sem_scale", 0.5)) * sparse_sem_loss(
                        sem_logits, clean_image
                    )
                model_loss = sum(losses.values()) + kl_loss
            metrics = self._model_opt(model_loss, self.parameters())

        metrics.update({f"{name}_loss": to_np(loss) for name, loss in losses.items()})
        metrics.update({f"{name}_valid_fraction": to_np(data[f"{name}_valid"].mean())
                        for name in preds if f"{name}_valid" in data})
        metrics["kl_free"] = kl_free
        metrics["dyn_scale"] = dyn_scale
        metrics["rep_scale"] = rep_scale
        metrics["dyn_loss"] = to_np(dyn_loss)
        metrics["rep_loss"] = to_np(rep_loss)
        metrics["kl"] = to_np(torch.mean(kl_value))
        metrics["min_reward"] = to_np(data['reward'].min())
        metrics["max_reward"] = to_np(data['reward'].max())
        if self.MBR.predictor is not None or self.MBR.r2_rssm:
            with torch.no_grad():
                flat_cont = post_cont_feat.float().reshape(-1, post_cont_feat.shape[-1])
                metrics["mbr_std"] = to_np(torch.sqrt(flat_cont.var(dim=0, unbiased=False) + 1e-4).mean())
        if self.MBR.r2_rssm:
            metrics["mbr_diag"] = self.MBR.last_diag
            metrics["mbr_offdiag"] = self.MBR.last_offdiag
        with torch.amp.autocast('cuda', enabled=self._use_amp):
            # assert "update MRB encoder"
            soft_update_params(self.MBR.encoder, self.MBR.target_encoder, self._config.encoder_tau)
            soft_update_params(self.dynamics, self.target_dynamics, self._config.dynamics_tau)
            metrics["prior_ent"] = to_np(
                torch.mean(self.dynamics.get_dist(prior).entropy())
            )
            metrics["post_ent"] = to_np(
                torch.mean(self.dynamics.get_dist(post).entropy())
            )
            context = dict(
                embed=embed,
                feat=self.dynamics.get_feat(post),
                kl=kl_value,
                postent=self.dynamics.get_dist(post).entropy(),
            )
        true_post = {k: v.detach() for k, v in true_post.items()}
        return true_post, context, metrics

    # this function is called during both rollout and training
    def preprocess(self, obs):
        obs = obs.copy()
        if "image" in obs:
            # Transfer compact uint8 frames before normalization (50 MiB/batch
            # instead of materializing three 200 MiB CPU temporaries).
            image = torch.as_tensor(obs["image"], device=self._config.device)
            obs["image"] = image.float() / 255.0 - 0.5
        if "discount" in obs:
            obs["discount"] = torch.as_tensor(obs["discount"]).unsqueeze(-1) * self._config.discount
        # 'is_first' is necesarry to initialize hidden state at training
        assert "is_first" in obs
        # 'is_terminal' is necesarry to train cont_head
        assert "is_terminal" in obs
        obs["cont"] = torch.Tensor(1.0 - obs["is_terminal"]).unsqueeze(-1)
        obs = {k: torch.as_tensor(v, device=self._config.device, dtype=torch.float32) for k, v in obs.items()}
        return obs

    # def video_pred(self, data):
    #     data = self.preprocess(data)
    #     embed = self.encoder(data)

    #     model = self.decoder(embed[:6])["image"].mode()[
    #         :6
    #     ]

    #     truth = data["image"][:6] + 0.5
    #     model = model + 0.5
    #     error = (model - truth + 1.0) / 2.0

    #     return torch.cat([truth, model, error], 2)


class ImagBehavior(nn.Module):
    def __init__(self, config, world_model, stop_grad_actor=True, reward=None):
        super(ImagBehavior, self).__init__()
        self._use_amp = True if config.precision == 16 else False
        self._config = config
        self._world_model = world_model
        self._stop_grad_actor = stop_grad_actor
        self._reward = reward
        # >0: subtract risk_imagination_penalty * P(collision) from the imagined
        # reward, i.e. make the actor explicitly averse to predicted crashes
        self._risk_penalty = float(getattr(config, "risk_imagination_penalty", 0.0))
        self._risk_tau = max(1.0, float(getattr(config, "risk_horizon", 10)) / 2.0)
        self._actor_risk_scale = float(getattr(config, "actor_risk_scale", 0.0))
        if self._actor_risk_scale > 0 and (
            config.task != "carla" or config.num_actions != 2
            or not ("b2d" in world_model.heads or "risk" in world_model.heads)
        ):
            raise ValueError("actor_risk_scale requires CARLA [acc, steer] and a b2d or risk head")
        if config.dyn_discrete:
            feat_size = config.dyn_stoch * config.dyn_discrete + config.dyn_deter
        else:
            feat_size = config.dyn_stoch + config.dyn_deter
        self.actor = networks.ActionHead(
            feat_size,
            config.num_actions,
            config.actor_layers,
            config.units,
            config.act,
            config.norm,
            config.actor_dist,
            config.actor_init_std,
            config.actor_min_std,
            config.actor_max_std,
            config.actor_temp,
            outscale=1.0,
            unimix_ratio=config.action_unimix_ratio,
        )
        if config.value_head == "symlog_disc":
            self.value = networks.MLP(
                feat_size,
                (255,),
                config.value_layers,
                config.units,
                config.act,
                config.norm,
                config.value_head,
                outscale=0.0,
                device=config.device,
            )
        else:
            self.value = networks.MLP(
                feat_size,
                [],
                config.value_layers,
                config.units,
                config.act,
                config.norm,
                config.value_head,
                outscale=0.0,
                device=config.device,
            )
        if config.slow_value_target:
            self._slow_value = copy.deepcopy(self.value)
            self._updates = 0
        kw = dict(wd=config.weight_decay, opt=config.opt, use_amp=self._use_amp)
        self._actor_opt = Optimizer(
            "actor",
            self.actor.parameters(),
            config.actor_lr,
            config.ac_opt_eps,
            config.actor_grad_clip,
            **kw,
        )
        self._value_opt = Optimizer(
            "value",
            self.value.parameters(),
            config.value_lr,
            config.ac_opt_eps,
            config.value_grad_clip,
            **kw,
        )
        if self._config.reward_EMA:
            self.reward_ema = RewardEMA(device=self._config.device)

        # HR-v2.5: 4-channel CMDP + CVaR_alpha + Damped PID-Lagrangian
        self._cmdp_pid_lag = bool(getattr(config, "cmdp_pid_lag", False))
        self._cmdp_cvar_alpha = float(getattr(config, "cmdp_cvar_alpha", 0.85))
        self._cmdp_cvar_mix = float(getattr(config, "cmdp_cvar_mix", 0.5))
        if self._cmdp_pid_lag:
            init_lam = getattr(config, "cmdp_init_lambdas", [0.15, 0.10, 0.08, 0.03])
            budgets = getattr(config, "cmdp_budgets", [0.025, 0.015, 0.050, 0.180])
            self.register_buffer("lag_lambda", torch.tensor(init_lam, dtype=torch.float32, device=config.device))
            self.register_buffer("lag_integral", torch.zeros(4, dtype=torch.float32, device=config.device))
            self.register_buffer("lag_prev_err", torch.zeros(4, dtype=torch.float32, device=config.device))
            self.register_buffer("lag_budgets", torch.tensor(budgets, dtype=torch.float32, device=config.device))
            self._lag_kp = float(getattr(config, "cmdp_kp", 0.02))
            self._lag_ki = float(getattr(config, "cmdp_ki", 0.002))
            self._lag_kd = float(getattr(config, "cmdp_kd", 0.01))
            self._lag_min = float(getattr(config, "cmdp_lambda_min", 0.02))
            self._lag_max = float(getattr(config, "cmdp_lambda_max", 1.50))

        # HR-v2.5: Smoothness regularization & Auto-tuned entropy temperature
        self._actor_smooth_scale = float(getattr(config, "actor_smooth_scale", 0.0))
        self._actor_auto_entropy = bool(getattr(config, "actor_auto_entropy", False))
        self._actor_target_entropy = float(getattr(config, "actor_target_entropy", -1.8))
        if self._actor_auto_entropy:
            init_ent = max(float(getattr(config, "actor_entropy", 3e-4)), 1e-4)
            self.log_actor_ent_coef = nn.Parameter(
                torch.tensor(math.log(init_ent), dtype=torch.float32, device=config.device)
            )
            self._ent_opt = torch.optim.Adam([self.log_actor_ent_coef], lr=3e-4)
        else:
            self._ent_opt = None

    def _train(
        self,
        start,
        objective=None,
        action=None,
        reward=None,
        imagine=None,
        tape=None,
        repeats=None,
    ):
        objective = objective or self._reward
        self._update_slow_target()
        metrics = {}

        with RequiresGrad(self.actor):
            with torch.amp.autocast('cuda', enabled=self._use_amp):
                imag_feat, imag_state, imag_action = self._imagine(
                    start, self.actor, self._config.imag_horizon, repeats
                )
                reward = objective(imag_feat, imag_state, imag_action)
                if self._risk_penalty > 0.0 and "risk" in self._world_model.heads:
                    # the head predicts steps-to-danger; convert to a score
                    risk_steps = self._world_model.heads["risk"](imag_feat).mean()
                    risk_prob = torch.exp(-risk_steps.clamp_min(0.0) / self._risk_tau)
                    reward = reward - self._risk_penalty * risk_prob
                    metrics["imag_risk"] = to_np(risk_prob.detach().float().mean())
                actor_ent = self.actor(imag_feat).entropy()
                state_ent = self._world_model.dynamics.get_dist(imag_state).entropy()
                # this target is not scaled
                # slow is flag to indicate whether slow_target is used for lambda-return
                target, weights, base = self._compute_target(
                    imag_feat, imag_state, imag_action, reward, actor_ent, state_ent
                )
                actor_loss, mets = self._compute_actor_loss(
                    imag_feat,
                    imag_state,
                    imag_action,
                    target,
                    actor_ent,
                    state_ent,
                    weights,
                    base,
                )
                metrics.update(mets)
                value_input = imag_feat

        with RequiresGrad(self.value):
            with torch.amp.autocast('cuda', enabled=self._use_amp):
                value = self.value(value_input[:-1].detach())
                target = torch.stack(target, dim=1)
                # (time, batch, 1), (time, batch, 1) -> (time, batch)
                value_loss = -value.log_prob(target.detach())
                slow_target = self._slow_value(value_input[:-1].detach())
                if self._config.slow_value_target:
                    value_loss = value_loss - value.log_prob(
                        slow_target.mode().detach()
                    )
                if self._config.value_decay:
                    value_loss += self._config.value_decay * value.mode()
                # (time, batch, 1), (time, batch, 1) -> (1,)
                value_loss = torch.mean(weights[:-1] * value_loss[:, :, None])

        metrics.update(tensorstats(value.mode(), "value"))
        metrics.update(tensorstats(target, "target"))
        metrics.update(tensorstats(reward, "imag_reward"))
        if self._config.actor_dist in ["onehot"]:
            metrics.update(
                tensorstats(
                    torch.argmax(imag_action, dim=-1).float(), "imag_action"
                )
            )
        else:
            metrics.update(tensorstats(imag_action, "imag_action"))
        metrics["actor_entropy"] = to_np(torch.mean(actor_ent))
        with RequiresGrad(self):
            metrics.update(self._actor_opt(actor_loss, self.actor.parameters()))
            metrics.update(self._value_opt(value_loss, self.value.parameters()))
        return imag_feat, imag_state, imag_action, weights, metrics

    def _imagine(self, start, policy, horizon, repeats=None):
        dynamics = self._world_model.dynamics
        if repeats:
            raise NotImplemented("repeats is not implemented in this version")
        flatten = lambda x: x.reshape([-1] + list(x.shape[2:]))
        start = {k: flatten(v) for k, v in start.items()}

        def step(prev, _):
            state, _, _ = prev
            feat = dynamics.get_feat(state)
            inp = feat.detach() if self._stop_grad_actor else feat
            action = policy(inp).sample()
            succ = dynamics.img_step(state, action, sample=self._config.imag_sample)
            return succ, feat, action

        succ, feats, actions = static_scan(
            step, [torch.arange(horizon)], (start, None, None)
        )
        states = {k: torch.cat([start[k][None], v[:-1]], 0) for k, v in succ.items()}
        if repeats:
            raise NotImplemented("repeats is not implemented in this version")

        return feats, states, actions

    def _compute_target(
        self, imag_feat, imag_state, imag_action, reward, actor_ent, state_ent
    ):
        if "cont" in self._world_model.heads:
            inp = self._world_model.dynamics.get_feat(imag_state)
            discount = self._config.discount * self._world_model.heads["cont"](inp).mean
        else:
            discount = self._config.discount * torch.ones_like(reward)
        if self._config.future_entropy and self._config.actor_entropy > 0:
            reward += self._config.actor_entropy * actor_ent
        if self._config.future_entropy and self._config.actor_state_entropy > 0:
            reward += self._config.actor_state_entropy * state_ent
        value = self.value(imag_feat).mode()
        target = lambda_return(
            reward[1:],
            value[:-1],
            discount[1:],
            bootstrap=value[-1],
            lambda_=self._config.discount_lambda,
            axis=0,
        )
        weights = torch.cumprod(
            torch.cat([torch.ones_like(discount[:1]), discount[:-1]], 0), 0
        ).detach()
        return target, weights, value[:-1]

    def _compute_actor_loss(
        self,
        imag_feat,
        imag_state,
        imag_action,
        target,
        actor_ent,
        state_ent,
        weights,
        base,
    ):
        metrics = {}
        inp = imag_feat.detach() if self._stop_grad_actor else imag_feat
        policy = self.actor(inp)
        actor_ent = policy.entropy()
        # Q-val for actor is not transformed using symlog
        target = torch.stack(target, dim=1)
        if self._config.reward_EMA:
            offset, scale = self.reward_ema(target)
            normed_target = (target - offset) / scale
            normed_base = (base - offset) / scale
            adv = normed_target - normed_base
            metrics.update(tensorstats(normed_target, "normed_target"))
            values = self.reward_ema.values
            metrics["EMA_005"] = to_np(values[0])
            metrics["EMA_095"] = to_np(values[1])

        if self._config.imag_gradient == "dynamics":
            actor_target = adv
        elif self._config.imag_gradient == "reinforce":
            actor_target = (
                policy.log_prob(imag_action)[:-1][:, :, None]
                * (target - self.value(imag_feat[:-1]).mode()).detach()
            )
        elif self._config.imag_gradient == "both":
            actor_target = (
                policy.log_prob(imag_action)[:-1][:, :, None]
                * (target - self.value(imag_feat[:-1]).mode()).detach()
            )
            mix = self._config.imag_gradient_mix
            actor_target = mix * target + (1 - mix) * actor_target
            metrics["imag_gradient_mix"] = mix
        else:
            raise NotImplementedError(self._config.imag_gradient)
        if not self._config.future_entropy and (self._actor_auto_entropy or self._config.actor_entropy > 0):
            if self._actor_auto_entropy:
                ent_coef = self.log_actor_ent_coef.exp().clamp(1e-4, 2e-2).detach()
                metrics["actor_ent_coef"] = float(ent_coef.item())
            else:
                ent_coef = self._config.actor_entropy
            actor_entropy = ent_coef * actor_ent[:-1][:, :, None]
            actor_target += actor_entropy
        if not self._config.future_entropy and (self._config.actor_state_entropy > 0):
            state_entropy = self._config.actor_state_entropy * state_ent[:-1]
            actor_target += state_entropy
            metrics["actor_state_entropy"] = to_np(torch.mean(state_entropy))
        actor_loss = -torch.mean(weights[:-1] * actor_target)

        if self._actor_smooth_scale > 0.0 and policy.mode().shape[-1] >= 2:
            mu = policy.mode()  # (H, B, 2)
            diff = mu[1:] - mu[:-1]
            smooth_step = diff[..., :1].square() + 1.5 * diff[..., 1:2].square()
            smooth_loss = (weights[:-1] * smooth_step).mean()
            actor_loss = actor_loss + self._actor_smooth_scale * smooth_loss
            metrics["actor_smooth_loss"] = to_np(smooth_loss)

        if self._actor_auto_entropy and self._ent_opt is not None:
            self.log_actor_ent_coef.requires_grad_(True)
            ent_loss = self.log_actor_ent_coef * (actor_ent.detach().mean() - self._actor_target_entropy)
            self._ent_opt.zero_grad(set_to_none=True)
            ent_loss.backward()
            self._ent_opt.step()
            with torch.no_grad():
                self.log_actor_ent_coef.clamp_(math.log(1e-4), math.log(2e-2))
            self.log_actor_ent_coef.requires_grad_(False)

        if self._cmdp_pid_lag and "b2d" in self._world_model.heads:
            cmdp_loss, mean_costs, cvar_costs = actor_cmdp_loss(
                self._world_model,
                self.actor,
                imag_state,
                weights,
                self.lag_lambda,
                cvar_alpha=self._cmdp_cvar_alpha,
                cvar_mix=self._cmdp_cvar_mix,
            )
            actor_loss = actor_loss + cmdp_loss
            # Damped PID dual update on empirical mean costs vs target safety budgets
            with torch.no_grad():
                err = mean_costs.to(self.lag_budgets.device) - self.lag_budgets
                self.lag_integral.copy_((self.lag_integral + err).clamp(0.0, 50.0))
                deriv = F.relu(err - self.lag_prev_err)
                delta = self._lag_kp * err + self._lag_ki * self.lag_integral + self._lag_kd * deriv
                self.lag_lambda.copy_((self.lag_lambda + delta).clamp(self._lag_min, self._lag_max))
                self.lag_prev_err.copy_(err)
            names = ("coll", "rule", "lane", "disc")
            metrics["actor_risk_loss"] = to_np(cmdp_loss)
            metrics["actor_danger"] = float(mean_costs[0].item())
            for i, nm in enumerate(names):
                metrics[f"cmdp_{nm}"] = float(mean_costs[i].item())
                metrics[f"cmdp_cvar_{nm}"] = float(cvar_costs[i].item())
                metrics[f"lag_{nm}"] = float(self.lag_lambda[i].item())
        elif self._actor_risk_scale > 0:
            if "b2d" in self._world_model.heads:
                risk_loss, danger = actor_collision_loss(self._world_model, self.actor, imag_state, weights)
            else:
                # Preserve the original longitudinal constraint for non-B2D runs.
                # a[t] produces s[t+1]. Average danger over the two-hot bins so a
                # short time-to-collision is not hidden by the safe-distance tail.
                with torch.no_grad():
                    pred = self._world_model.heads["risk"](imag_feat[1:])
                    steps = pred.transbwd(pred.buckets).clamp_min(0)
                    danger = (pred.probs @ torch.exp(-steps / self._risk_tau)).unsqueeze(-1)
                    floor = np.exp(-self._config.risk_dist_cap / self._risk_tau)
                    danger = ((danger - floor) / (1 - floor)).clamp(0, 1)
                # Only push the longitudinal mean down to -danger. Leave stronger
                # braking, steering and the policy's exploration variance unconstrained.
                acc = policy.mode()[:-1, ..., :1]
                excess = F.relu(acc + danger) * 0.5
                risk_loss = (weights[:-1] * danger * excess.square()).mean()
            actor_loss = actor_loss + self._actor_risk_scale * risk_loss
            metrics["actor_risk_loss"] = to_np(risk_loss)
            metrics["actor_danger"] = to_np(danger.mean())
        return actor_loss, metrics

    def _update_slow_target(self):
        if self._config.slow_value_target:
            if self._updates % self._config.slow_target_update == 0:
                mix = self._config.slow_target_fraction
                for s, d in zip(self.value.parameters(), self._slow_value.parameters()):
                    d.data = mix * s.data + (1 - mix) * d.data
            self._updates += 1
