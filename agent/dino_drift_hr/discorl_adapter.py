"""DinoDrift-HR adapter. Stateful perception is isolated from pure, replayable policy updates."""
from copy import deepcopy

import torch
from torch import nn
from torch.nn.attention import sdpa_kernel, SDPBackend

from discorl.cameras import camera_tensor, differentiable_route_bonus, road_features, route_features
from discorl.planner import Cache, Planner, Plans
from .config import DinoDriftHRConfig
from .inference import load_inference_weights
from .model import DinoDriftHRModel
from .physical_metrics import composite_physical_score
from .planner.blocks import assemble_segments, segmentize_full_modes
from .planner.head import compose_pose_residual, normalize_xy


def route_scale(log_phys, robust=True):
    raw = log_phys.detach()
    spread = raw.std(-1, keepdim=True, unbiased=False)
    if not robust:
        return spread
    winsor = raw.clamp_min(raw.amax(-1, keepdim=True) - 2.)
    return torch.minimum(spread, winsor.std(-1, keepdim=True, unbiased=False)).clamp_max(.40)


class CLIVFusionPrior(nn.Module):
    """Zero at initialization. Risk coefficients have a one-sided derivative at zero."""
    def __init__(self, enabled=True):
        super().__init__()
        self.enabled = bool(enabled)
        for name in ("w_q", "w_col", "w_off", "w_epist"):
            self.register_parameter(name, nn.Parameter(torch.zeros(()), requires_grad=self.enabled))

    def forward(self, base_prior, cliv_q_adv, cliv_p_col, cliv_p_off, cliv_u_epist):
        if not self.enabled:
            return base_prior
        # clamp_min has derivative 1 at 0. ReLU at 0 would permanently disable all risk gates.
        delta = (.35 * self.w_q.tanh() * torch.tanh(cliv_q_adv / 2.)
                 + .45 * self.w_col.clamp_min(0.).tanh() * (1. - cliv_p_col).clamp_min(1e-4).log()
                 + .45 * self.w_off.clamp_min(0.).tanh() * (1. - cliv_p_off).clamp_min(1e-4).log()
                 - .25 * self.w_epist.clamp_min(0.).tanh() * cliv_u_epist)
        return base_prior + delta


class DinoDriftHR(Planner):
    modes, horizon, width, interval = 20, 8, 192, .5
    patch_width = 384
    world_width = 4
    sampled_credit = False

    def __init__(self, checkpoint, hr_ckpt_path, hr_config_path, anchor_path=None,
                 route_weight=4., robust_route_scale=True, use_cliv=True, cliv_horizon=30,
                 cliv_fusion=True, tune_scope="final_layer", vision_bf16=True):
        super().__init__()
        if tune_scope not in ("final_layer", "last_block"):
            raise ValueError(f"Unknown tune_scope {tune_scope}")
        self.tune_last = tune_scope == "last_block"
        self.route_weight = float(route_weight)
        self.robust_route_scale = bool(robust_route_scale)
        self.vision_bf16 = bool(vision_bf16)
        self.use_cliv = bool(use_cliv)
        self.world_width = 4 if self.use_cliv else 0
        self.v5_general = False
        if use_cliv and not (hr_ckpt_path and hr_config_path):
            raise ValueError("CLIV needs a pretrained HR teacher and configuration")
        cfg = DinoDriftHRConfig(
            condition_on_belief=False, use_aux_bev_head=False,
            hr_ckpt_path=hr_ckpt_path if use_cliv else None,
            hr_config_path=hr_config_path if use_cliv else None, anchor_path=anchor_path,
            cliv_horizon=int(cliv_horizon), cliv_use_dual_safety_gate=True, cliv_dual_gate_mode="min",
        )
        self.model = DinoDriftHRModel(cfg, use_hr_teacher=use_cliv)
        self.load_report = load_inference_weights(self.model, checkpoint)
        if use_cliv and not self.load_report["ema_keys"]:
            raise ValueError("Expected the partial Stage-2 EMA")
        gen = self.model.planner.generator
        self.reference_final = deepcopy(gen.final_layer)
        self.reference_last = deepcopy(gen.blocks[-1]) if self.tune_last else None
        gen.final_layer.requires_grad_(True)
        if self.tune_last:
            gen.blocks[-1].requires_grad_(True)
        self.cliv_fusion = CLIVFusionPrior(use_cliv and cliv_fusion)
        self.reset_episode()
        self.eval()

    def train(self, mode=True):
        # The anchors and dropout must stay deterministic, even during functional updates.
        return super().train(False)

    def reset_episode(self):
        self._belief_state = None
        self._last_frame = self._last_time = None

    @staticmethod
    def _actions(controls, like):
        if controls is None or not len(controls):
            return None
        raw = torch.as_tensor(controls, device=like.device, dtype=like.dtype)
        if raw.ndim != 2 or raw.shape[1] not in (2, 3) or len(raw) > 5:
            raise ValueError("Expected at most five executed 10 Hz controls")
        if raw.shape[1] == 3:
            raw = torch.stack((raw[:, 0] - raw[:, 2], raw[:, 1]), dim=-1)
        return raw[None]

    @torch.no_grad()
    def encode(self, frame) -> Cache:
        device = self.model.vision.scene_embeds.device
        status, route, mask = (v[None].to(device) for v in route_features(frame))
        return self.encode_inputs(camera_tensor(frame["sensors"], device), status, route, mask,
                                  frame.get("frame"), frame.get("time"), frame.get("prev_controls"))

    @torch.no_grad()
    def encode_inputs(self, image, status, route, mask, frame=None, time=None, prev_controls=None):
        """Online boundary for HR RGB frames and the native sensor agent's preprocessed inputs."""
        if len(image) != 1:
            raise ValueError("One recurrent planner per vehicle")
        if ((frame is not None and self._last_frame is not None and frame <= self._last_frame)
                or (time is not None and self._last_time is not None and time <= self._last_time)):
            self.reset_episode()
        amp = self.vision_bf16 and image.is_cuda and torch.cuda.is_bf16_supported()
        with torch.autocast(image.device.type, dtype=torch.bfloat16, enabled=amp):
            vision = self.model.vision(image, return_front=self.need_patches)
        scene = vision[0] if self.need_patches else vision
        controls = self._actions(prev_controls, status) if self._belief_state is not None else None
        cache, state = self._cache(scene.float(), status, route, mask, self._belief_state, controls)
        if self.need_patches:
            cache["patches"] = road_features(vision[1].float())
        self._belief_state = state
        self._last_frame, self._last_time = frame, time
        return cache

    @staticmethod
    def _decode(layer, x, cond, prior, generator):
        b, m, p, d = x.shape
        y = cond[:, None].expand(b, m, d).reshape(b * m, d)
        segments = layer(x.reshape(b * m, p, d), y).reshape(b, m, p, generator.action_len, 3)
        # For 3x4 knots with two-knot linear overlap, the endpoint weights are exactly 0 and 1.
        if p == 3 and generator.action_len == 4 and generator.action_overlap == 2:
            delta = torch.cat((segments[:, :, 0, :3], segments[:, :, 1, 1:3], segments[:, :, 2, 1:]), 2)
        else:
            delta = assemble_segments(segments, 8, generator.action_len, generator.action_overlap)
        return compose_pose_residual(prior, delta)

    @torch.no_grad()
    def _cache(self, scene, status, route, mask, state=None, actions=None):
        model = self.model
        head, gen = model.planner, model.planner.generator
        prior = head.prior.sample_poses(len(scene))
        context = head.context(prior[..., :2], scene)
        memory = head.scene_projection(scene)
        y = gen.cond_proj(head.ego_projection(status))
        z = segmentize_full_modes(normalize_xy(prior[..., :2], head.xy_norm_bounds),
                                 head.starts, gen.action_len)
        x = gen.preproj(z.flatten(-2)) + gen._get_segment_pe(z.shape[2])[:, None].to(z)
        x = x + context[:, :, None]
        for block in gen.blocks[:-1]:
            x = block(x, memory, y)
        cache = dict(prior_poses=prior, y_cond=y, route=route.detach(), mask=mask.detach(),
                     scene_mean=scene.mean(1))
        if self.tune_last:
            cache.update(x_pre_last=x, cross_c=memory)
            with sdpa_kernel(SDPBackend.MATH):
                x = self.reference_last(x, memory, y)
        else:
            x = gen.blocks[-1](x, memory, y)
            cache.update(x_penult=x, modes_feat=x.mean(2))
        ref = self._decode(self.reference_final, x, y, prior, gen)
        cache["reference"] = ref
        if not self.use_cliv:
            return cache, None
        embed, _ = model.belief_adapter(scene, status, return_aux=False)
        first = embed.new_full((len(scene),), float(state is None))
        post, _ = model.belief_filter.step(model.hr_teacher.dynamics, state, actions, embed,
                                           first, sample=False, straight_through=False)
        probs = model.phys_scorer(x.mean(2), ref, scene).sigmoid()
        imagined = model.cliv_scorer(model.hr_teacher, post, ref, ego_speed=status[:, 3],
                                     apply_safety_anchor=True, phys_gate_s1=probs[..., 0] * probs[..., 1])
        q = imagined["q_h"] - model.cliv_scorer.beta_epist * imagined["u_epist"]
        adv = (q - q.mean(-1, keepdim=True)) / q.std(-1, keepdim=True, unbiased=False).clamp_min(1e-4)
        cache.update(cliv_q_adv=adv, cliv_p_col=imagined["p_col"], cliv_p_off=imagined["p_off"],
                     cliv_u_epist=imagined["u_epist"], cliv_s_safe=imagined["s_safe_cliv"])
        return cache, {k: v.detach() for k, v in post.items()}

    @torch.no_grad()
    def example_cache(self, batch_size):
        """Synthetic observation features with the actual frozen generator and teacher."""
        scene = self.model.vision.scene_embeds.new_empty(batch_size, 64, 256).normal_()
        status = scene.new_zeros(batch_size, 13)
        status[:, [3, 8, 11]] = status.new_tensor([4., 1., 20.])
        route = scene.new_zeros(batch_size, 32, 2)
        route[..., 0] = torch.arange(32, device=scene.device)
        cache, _ = self._cache(scene, status, route, route[..., 0] < 31)
        if self.need_patches:
            from discorl.maneuvers import POINTS
            cache["patches"] = scene.new_empty(batch_size, len(POINTS), self.patch_width).normal_()
        return cache

    def forward(self, cache: Cache) -> Plans:
        gen = self.model.planner.generator
        y, ref = cache["y_cond"], cache["reference"]
        if self.tune_last:
            with sdpa_kernel(SDPBackend.MATH):
                x = gen.blocks[-1](cache["x_pre_last"], cache["cross_c"], y)
            modes = x.mean(2)
        else:
            x, modes = cache["x_penult"], cache["modes_feat"]
        means = self._decode(gen.final_layer, x, y, cache["prior_poses"], gen)
        if self.xy_only:
            means = torch.cat((means[..., :2], ref[..., 2:]), -1)
        # The frozen scorer retains both first and second derivatives through the coordinates.
        scorer = self.model.phys_scorer
        scene = cache["scene_mean"]
        probs = scorer(modes, means, scene[:, None]).sigmoid()
        log_phys = composite_physical_score(probs).clamp(1e-4, 1.).log()
        if self.v5_general:
            # Retain coordinate Jacobian through route alignment alongside physical safety.
            route = differentiable_route_bonus(means, cache["route"], cache["mask"])
            with torch.no_grad():
                safety = probs[..., :3].prod(-1).pow(1./3.)
                world_feat = (torch.stack((
                    torch.tanh(cache["cliv_q_adv"] / 2.),
                    cache["cliv_p_col"],
                    cache["cliv_p_off"],
                    cache["cliv_u_epist"].clamp_max(2.) / 2.,
                ), dim=-1) if self.use_cliv else None)
            prior = log_phys + self.route_weight * route_scale(log_phys, self.robust_route_scale) * route
            if self.use_cliv:
                prior = self.cliv_fusion(prior, cache["cliv_q_adv"], cache["cliv_p_col"],
                                         cache["cliv_p_off"], cache["cliv_u_epist"])
            cand_repr = modes if self.tune_last else modes.detach()
            return Plans(means, ref, prior, scorer.scene_proj(scene).detach(), cand_repr,
                         safety=safety, progress=probs[..., 3].detach(), alignment=route.detach(),
                         patches=cache.get("patches"), world_features=world_feat)
        with torch.no_grad():
            route = differentiable_route_bonus(means, cache["route"], cache["mask"])
            safety = probs[..., :3].prod(-1).pow(1./3.)
            if self.use_cliv:
                safety = torch.minimum(safety, cache["cliv_s_safe"])
        prior = log_phys + self.route_weight * route_scale(log_phys, self.robust_route_scale) * route
        if self.use_cliv:
            prior = self.cliv_fusion(prior, cache["cliv_q_adv"], cache["cliv_p_col"],
                                     cache["cliv_p_off"], cache["cliv_u_epist"])
        return Plans(means, ref, prior, scorer.scene_proj(scene).detach(), modes.detach(),
                     safety=safety, progress=probs[..., 3].detach(), alignment=route,
                     patches=cache.get("patches"))

    @torch.no_grad()
    def lateral_quality(self, cache, plans, refresh=False):
        # extend() preserves the parent descriptor in each new slot. Score the transformed XY.
        poses = plans.means[:, -2:]
        probs = self.model.phys_scorer(plans.candidates[:, -2:], poses,
                                        cache["scene_mean"][:, None]).sigmoid()
        if refresh:
            plans.safety[:, -2:] = probs[..., :3].prod(-1).pow(1./3.)
            plans.progress[:, -2:] = probs[..., 3]
            plans.alignment[:, -2:] = differentiable_route_bonus(
                plans.means, cache["route"], cache["mask"])[:, -2:]
        return probs[..., 1], probs[..., 0]

    def refine_lateral(self, cache, plans):
        return self.lateral_quality(cache, plans, refresh=True)
