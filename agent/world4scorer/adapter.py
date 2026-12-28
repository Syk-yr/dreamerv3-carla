"""World4Scorer adapter for HR. Only the native trajectory output layer is tuned."""
from copy import deepcopy
from pathlib import Path

import torch

from discorl.cameras import (
    CAMERAS, camera_tensor, differentiable_route_bonus, navigation_command, road_features, route_features,
)
from discorl.planner import Cache, Planner, Plans
from .drivor_model import DrivoRModel
from .model_config import build_b2d_config
from .w4s_policy import compute_stabilized_phys_score


class World4Scorer(Planner):
    patch_width = 384

    def __init__(self, checkpoint, route_weight=4.0, vision_bf16=True):
        super().__init__()
        cfg = build_b2d_config("", ego_status_dim=13)
        cfg.image_backbone.load_pretrained = False
        self.model = DrivoRModel(cfg)
        payload = torch.load(Path(checkpoint), weights_only=True, map_location="cpu")
        self.model.load_state_dict(payload.get("state_dict", payload), strict=True)
        self.model.requires_grad_(False).eval()
        self.model.image_backbone.use_grid_mask = False
        self.reference_head = deepcopy(self.model.traj_head[-1].mlp[-1]).requires_grad_(False)
        self.model.traj_head[-1].mlp[-1].requires_grad_(True)
        self.modes, self.horizon = cfg.proposal_num, cfg.num_poses
        self.width, self.interval = cfg.tf_d_model, cfg.trajectory_sampling.interval_length
        self.route_weight = float(route_weight)
        self.vision_bf16 = bool(vision_bf16)
        self.eval()

    @torch.no_grad()
    def encode(self, frame) -> Cache:
        model = self.model
        device = model.scene_embeds.device
        status, route, mask = (x[None].to(device) for x in route_features(frame))
        image = camera_tensor(frame["sensors"], device)
        amp = self.vision_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            encoded = model.image_backbone(image, model.scene_embeds, return_front=self.need_patches)
        if self.need_patches:
            scene, patches = encoded
            cache = self.cache_features(scene.float(), status, route, mask)
            cache["patches"] = road_features(patches.float())
            return cache
        return self.cache_features(encoded.float(), status, route, mask)

    @torch.no_grad()
    def cache_features(self, scene, status, route, mask) -> Cache:
        model = self.model
        ego = model.hist_encoding(status)[:, None]
        tokens = model.trajectory_decoder(ego + model.init_feature.weight[None], scene)[-1]
        hidden = model.traj_head[-1].mlp[:-1](tokens)
        return dict(hidden=hidden, scene=scene, ego=ego, route=route, mask=mask,
                    reference=self.reference_head(hidden).reshape(len(scene), self.modes, self.horizon, 3))

    @torch.no_grad()
    def example_cache(self, batch_size):
        device = self.model.scene_embeds.device
        scene = torch.randn(batch_size, 64, self.width, device=device)
        status = torch.zeros(batch_size, 13, device=device)
        status[:, [3, 8, 11]] = status.new_tensor([4., 1., 20.])
        route = torch.zeros(batch_size, 32, 2, device=device)
        route[..., 0] = torch.arange(32, device=device)
        cache = self.cache_features(scene, status, route, route[..., 0] < 31)
        if self.need_patches:
            cache["patches"] = road_features(torch.randn(batch_size,48,82,self.patch_width,device=device))
        return cache

    @torch.no_grad()
    def lateral_quality(self, cache, plans, refresh=False):
        """Assess both actual transformed paths in the context of the native set."""
        m = self.model
        poses = plans.means
        emb = m.pos_embed(poses.flatten(2))
        states = m.future_predictor(emb, cache["scene"]) + cache["ego"]
        predictions = m.scorer(poses, states)[0]
        road = predictions["drivable_area_compliance"][:,-2:].sigmoid()
        clear = predictions["no_at_fault_collisions"][:,-2:].sigmoid()
        if refresh:
            ttc = predictions["time_to_collision_within_bound"][:,-2:].sigmoid()
            plans.safety[:,-2:] = (road * clear * ttc).pow(1./3.)
            plans.progress[:,-2:] = predictions["ego_progress"][:,-2:].sigmoid()
            alignment = differentiable_route_bonus(poses, cache["route"], cache["mask"])
            plans.alignment[:,-2:] = alignment[:,-2:]
        return road, clear

    def refine_lateral(self, cache, plans):
        return self.lateral_quality(cache, plans, refresh=True)

    def forward(self, cache: Cache) -> Plans:
        model = self.model
        scene, ego = cache["scene"], cache["ego"]
        means = model.traj_head[-1].mlp[-1](cache["hidden"]).reshape(
            len(scene), self.modes, self.horizon, 3)
        if self.xy_only:
            # Prevent exploitation of a score derivative through a yaw that HR never executes.
            means = torch.cat((means[..., :2], cache["reference"][..., 2:3]), dim=-1)
        # Keep the scorer frozen, while retaining the coordinate Jacobian.
        emb = model.pos_embed(means.flatten(2))
        states = model.future_predictor(emb, scene) + ego
        pred = model.scorer(means, states)[0]
        physical = compute_stabilized_phys_score(model._config, pred)
        route = differentiable_route_bonus(means, cache["route"], cache["mask"])
        spread = physical.detach().std(-1, keepdim=True, unbiased=False)
        # The centerline is a selection prior, never a trajectory regression label.
        prior = physical + self.route_weight * spread * route.detach()
        plans = Plans(means, cache["reference"], prior, scene.mean(1) + ego[:, 0], states)
        if self.xy_only:
            with torch.no_grad():
                plans.safety = (pred["no_at_fault_collisions"].sigmoid()
                                * pred["time_to_collision_within_bound"].sigmoid()
                                * pred["drivable_area_compliance"].sigmoid()).pow(1. / 3.)
                plans.progress = pred["ego_progress"].sigmoid()
                plans.alignment = route.detach()
        return plans
