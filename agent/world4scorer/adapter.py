"""World4Scorer adapter for HR. Only the native trajectory output layer is tuned."""
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from discorl.planner import Cache, Planner, Plans
from .drivor_model import DrivoRModel
from .model_config import build_b2d_config, build_ego_status
from .route_target import prepare_route, route_target
from .w4s_policy import compute_stabilized_phys_score, differentiable_route_bonus

# Order of the B2D training stack, which differs from NAVSIM's camera order.
CAMERAS = ("rgb_front", "rgb_back", "rgb_front_left", "rgb_front_right")


def navigation_command(xy, arc, options, junctions):
    """Zero-based B2D command. HR dense XML otherwise reports only lane follow."""
    for point, distance, option in zip(xy, arc, options):
        if distance > 35.:
            break
        if option in (1, 2, 3) and point[0] >= -2 and np.linalg.norm(point) > 3.:
            return int(option) - 1
    # Estimate the change in tangent across the first marked junction. Use
    # only the existing navigation polyline. Curved lanes alone are not turns.
    ahead = np.flatnonzero(junctions & (arc <= 35.))
    if not len(ahead):
        return 3
    start = int(ahead[0])
    end = start
    while end + 1 < len(xy) and junctions[end + 1]:
        end += 1
    left = max(0, np.searchsorted(arc, arc[start] - 6.) - 1)
    right = min(len(xy) - 1, np.searchsorted(arc, arc[end] + 6.))
    if right <= start:
        return 3
    incoming = xy[start] - xy[left] if start > left else np.array([1., 0.])
    outgoing = xy[right] - xy[end] if right > end else xy[end] - xy[start]
    if min(np.linalg.norm(incoming), np.linalg.norm(outgoing)) < .5:
        return 3
    cross = incoming[0] * outgoing[1] - incoming[1] * outgoing[0]
    angle = np.rad2deg(np.arctan2(cross, incoming @ outgoing))
    return 0 if angle > 35. else 1 if angle < -35. else 2


def route_features(frame):
    """HR already trims passed waypoints. Preserve the forward polyline order."""
    route = np.asarray(frame["route"], dtype=np.float64)
    x, y, heading = frame["pose"]
    if route.ndim != 2 or not len(route) or route.shape[1] != 3:
        raise ValueError("Expected remaining [x, y, RoadOption] route")
    c, s = np.cos(heading), np.sin(heading)
    local = (route[:, :2] - (x, y)) @ np.array([[c, -s], [s, c]])
    # Keep local context near the vehicle, avoiding jumps across a looping route.
    start = int(np.linalg.norm(local[:5], axis=1).argmin())
    local = local[start:]
    arc = np.cumsum(np.linalg.norm(np.diff(local, axis=0, prepend=np.zeros((1, 2))), axis=1))
    junctions = np.asarray(frame.get("junctions", np.zeros(len(route), dtype=bool)), dtype=bool)
    command = navigation_command(local, arc, route[start:, 2], junctions[start:])
    target = route_target(prepare_route(local), None, 0., 0., 0.)[:2]
    state = build_ego_status(dict(velocity=frame["velocity"],
                                  acceleration=frame["acceleration"], heading=heading),
                             command, target)
    # Interpolate HR's typically 2 m route at about 1 m for the distance bonus.
    end = min(arc[0] + 30., arc[-1])
    distances = np.unique(np.r_[np.arange(arc[0], end, 1.), end])
    pts = np.zeros((32, 2), dtype=np.float32)
    pts[:len(distances)] = np.stack([np.interp(distances, arc, col) for col in local.T], -1)
    return state, torch.from_numpy(pts), torch.arange(len(pts)) < len(distances)


def camera_tensor(sensors, device):
    rgb = np.stack([sensors[name]["data"] for name in CAMERAS])
    if rgb.dtype != np.uint8 or rgb.shape != (4, 900, 1600, 3):
        raise ValueError(f"Expected four 1600x900 RGB8 images, got {rgb.shape} {rgb.dtype}")
    # HR's camera manager has already converted BGRA to contiguous RGB.
    x = torch.from_numpy(rgb).to(device).permute(0, 3, 1, 2).float() / 255.
    x = F.interpolate(x, size=(672, 1148), mode="bicubic", align_corners=False, antialias=True)
    mean = x.new_tensor([.485, .456, .406]).view(1, 3, 1, 1)
    std = x.new_tensor([.229, .224, .225]).view(1, 3, 1, 1)
    return ((x - mean) / std).clamp(-5, 5).unsqueeze(0)


def road_features(patches):
    """Approximate projection on the unchanged 1600x900 FOV70 front rig."""
    from discorl.maneuvers import POINTS
    # Estimate the ground-aligned field at two heights. This uses RGB tokens only.
    x,y = patches.new_tensor(POINTS).unbind(-1)
    half_width = (x - .8) * np.tan(np.deg2rad(35.))
    u = -y / half_width
    heights = patches.new_tensor([.5, 1.05])
    v = (1.6-heights[:,None]) / half_width[None] * (1600. / 900.)
    grid = torch.stack((u.expand_as(v),v),-1)[None].expand(len(patches),-1,-1,-1)
    value = F.grid_sample(patches.permute(0,3,1,2),grid,padding_mode="border",align_corners=False)
    return F.layer_norm(value.mean(2).transpose(1,2), (patches.shape[-1],))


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
