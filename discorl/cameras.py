"""Shared 4-view camera, ego-state and route features for B2D planners."""
from typing import Any, Dict

import numpy as np
import torch
from torch.nn import functional as F

from .route_target import prepare_route, route_target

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


def build_ego_status(ego_state: Dict[str, Any], command: int,
                     target_pt=None) -> torch.Tensor:
    """
    Build the ego status vector that matches native DrivoRFeatureBuilder output.

    Native format (drivor_features.py line 55-63):
      [ego_pose(3), ego_velocity(2), ego_acceleration(2), driving_command(4)] = 11 dims
    The model's forward takes features["ego_status"][:, -1] (last timestep).

    `target_pt` appends the route target point, (forward, lateral) in metres in
    the ego frame, lateral positive left, unnormalised -- 13 dims. It is the one
    piece of route geometry the model gets; see route_target.py for the single
    definition both the sidecar and the agent compute it with. With None the vector
    has the 11 dims of the route-blind model.
    """
    # pose: (0,0,0) — current frame is always origin in ego-centric rep
    pose = np.zeros(3, dtype=np.float32)

    velocity = np.asarray(ego_state.get("velocity", [0.0, 0.0]), dtype=np.float32)[:2]
    heading  = float(ego_state.get("heading", 0.0))
    c, s = np.cos(heading), np.sin(heading)
    R = np.array([[c, s], [-s, c]], dtype=np.float32)
    vel_local = R @ velocity

    if "acceleration" in ego_state:
        acc = np.asarray(ego_state["acceleration"], dtype=np.float32)[:2]
        acc_local = R @ acc
    else:
        acc_local = np.zeros(2, dtype=np.float32)

    # Command one-hot (matches NAVSIM_CMD_MAPPING convention)
    cmd_vec = _command_to_onehot(command)

    parts = [pose, vel_local, acc_local, cmd_vec]
    if target_pt is not None:
        tp = np.asarray(target_pt, dtype=np.float32).reshape(-1)[:2]
        assert tp.shape == (2,), f"target_pt must be (fwd, lat), got {target_pt!r}"
        parts.append(tp)

    ego_status = np.concatenate(parts).astype(np.float32)
    return torch.from_numpy(ego_status)


def _command_to_onehot(command: int) -> np.ndarray:
    """Map the integer command (CARLA road option - 1) to the NAVSIM 4-dim one-hot.

        road option - 1:       0=LEFT 1=RIGHT 2=STRAIGHT 3=LANEFOLLOW
        NAVSIM one-hot slot:   0=LEFT 1=STRAIGHT 2=RIGHT 3=UNKNOWN
    LANEFOLLOW carries no turn information, which in the NAVSIM taxonomy is
    STRAIGHT (slot 1); slot 3 has no training support.
    """
    mapping = {
        0: [1, 0, 0, 0],   # LEFT       -> LEFT      (slot 0)
        1: [0, 0, 1, 0],   # RIGHT      -> RIGHT     (slot 2)
        2: [0, 1, 0, 0],   # STRAIGHT   -> STRAIGHT  (slot 1)
        3: [0, 1, 0, 0],   # LANEFOLLOW -> STRAIGHT  (slot 1)
    }
    onehot = np.array(mapping.get(command, [0, 1, 0, 0]), dtype=np.float32)
    assert onehot[3] == 0.0, "native driving_command index 3 has no training support"
    return onehot


def differentiable_route_bonus(
    proposals: torch.Tensor, route_pts: torch.Tensor, route_mask: torch.Tensor
) -> torch.Tensor:
    """Agreement between the proposed trajectories and forward route points.
    - Uses unbiased=False (ddof=0) to match NumPy's b.std() to < 1e-6.
    - Detaches pool mean and std so d(B_route_i)/d(tau_j) == 0 for all j != i.
    """
    if route_pts.shape[1] < 2:
        return proposals.new_zeros(proposals.shape[:2])
    w = proposals[:, :, :, :2].float()  # (N_b, 64, 8, 2)
    r = route_pts.float()               # (N_b, M_r, 2)
    diff = w.unsqueeze(3) - r.unsqueeze(1).unsqueeze(2)  # (N_b, 64, 8, M_r, 2)
    dist = torch.sqrt(diff.square().sum(dim=-1) + 1e-12)  # (N_b, 64, 8, M_r)
    dist = torch.where(route_mask[:, None, None, :], dist, torch.full_like(dist, 1e4))
    min_d = dist.amin(dim=-1)  # (N_b, 64, 8)
    tw = torch.linspace(0.5, 1.5, min_d.shape[-1], device=proposals.device, dtype=torch.float32)
    b = torch.exp(-(min_d * tw).sum(dim=-1) / tw.sum() / 4.0)  # (N_b, 64)
    # Detach pool statistics so candidate i's gradient never perturbs candidate j != i
    b_mean = b.mean(dim=-1, keepdim=True).detach()
    sd = b.std(dim=-1, unbiased=False, keepdim=True).detach()
    valid = (route_mask.sum(dim=-1, keepdim=True) >= 2) & (sd > 1e-3)
    norm_b = (b - b_mean) / sd.clamp_min(1e-3)
    return torch.where(valid, norm_b, torch.zeros_like(norm_b)).to(proposals.dtype)
