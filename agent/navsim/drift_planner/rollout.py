"""10 Hz inverse bicycle bridge and explicit, candidate-conditioned HRSSM score."""
import torch

from net.b2d import rollout, score_segments


def kinematic_bridge(poses, speed, wheelbase, steer_limit, horizon, accel, brake, max_speed):
    """[B,M,8,3] NAVSIM x-forward/y-left/yaw -> [B,M,H,2] CARLA signed pedal/steer.

    Geometry and current longitudinal speed are [B]. steer_limit is the
    effective road-wheel angle at current speed, held over this short horizon.
    """
    # Piecewise cubic Hermite through t=0,.5,1,1.5. Knot headings specify tangent directions.
    knots = torch.cat((torch.zeros_like(poses[:, :, :1]), poses[:, :, :3]), dim=2)
    xy, yaw = knots[..., :2], knots[..., 2]
    secant = (xy[:, :, 1:] - xy[:, :, :-1]).norm(dim=-1) / 0.5
    initial = speed[:, None].clamp_min(0).expand_as(secant[..., 0])
    interior = torch.minimum((secant[..., :-1] + secant[..., 1:]) / 2,
                             3 * torch.minimum(secant[..., :-1], secant[..., 1:]))
    magnitude = torch.cat((torch.minimum(initial, 3 * secant[..., 0])[..., None],
                           interior, secant[..., -1:]), dim=-1)
    tangents = 0.5 * magnitude[..., None] * torch.stack((yaw.cos(), yaw.sin()), -1)
    delta = xy[:, :, 1:] - xy[:, :, :-1]
    a = tangents[:, :, :-1] + tangents[:, :, 1:] - 2 * delta
    b = 3 * delta - 2 * tangents[:, :, :-1] - tangents[:, :, 1:]
    steps = torch.arange(horizon, device=poses.device)
    segment = steps // 5
    u = ((steps % 5 + 1).to(poses.dtype) / 5)[:, None]
    a, b, c = a[:, :, segment], b[:, :, segment], tangents[:, :, segment]
    dense = ((a * u + b) * u + c) * u + xy[:, :, segment]
    vel = (3 * a * u + 2 * b) * u + c  # derivatives w.r.t. segment fraction
    second = 6 * a * u + 2 * b
    norm = vel.norm(dim=-1)
    curvature = (vel[..., 0] * second[..., 1] - vel[..., 1] * second[..., 0]) / norm.clamp_min(0.05).pow(3)
    curvature = torch.where(norm > 0.05, curvature, 0.0)
    limit = steer_limit[:, None, None]
    steer = (-(wheelbase[:, None, None] * curvature).atan() / limit).clamp(-1, 1)
    # Project velocity on the interpolated heading. An infeasible backward
    # tangent must request a stop rather than positive throttle.
    turn = yaw[:, :, 1:] - yaw[:, :, :-1]
    heading = yaw[:, :, segment] + torch.atan2(turn.sin(), turn.cos())[:, :, segment] * u[:, 0]
    desired = (2 * (vel[..., 0] * heading.cos() + vel[..., 1] * heading.sin())).clamp(0, max_speed)
    current = initial
    pedals, speeds = [], []
    for target in desired.unbind(-1):
        change = (target - current).clamp(-brake * 0.1, accel * 0.1)
        current = current + change
        pedals.append(torch.where(change >= 0, change / (accel * 0.1), change / (brake * 0.1)))
        speeds.append(current)
    speed_path = torch.stack(speeds, -1)
    lateral_accel = speed_path.square() * (-steer * limit).tan() / wheelbase[:, None, None]
    return torch.stack((torch.stack(pedals, -1), steer), -1), dense, speed_path, lateral_accel


def route_progress(endpoint, route, distance_budget, max_travel):
    """Project onto the current ordered route polyline, both in NAVSIM axes."""
    start = route[:, None, :-1]
    edges = route[:, None, 1:] - start
    lengths = edges.norm(dim=-1)
    stations = lengths.cumsum(-1) - lengths
    def project(points):
        diff = points[:, :, None] - start
        frac = ((diff * edges).sum(-1) / lengths.square().clamp_min(1e-8)).clamp(0, 1)
        dist = (diff - frac[..., None] * edges).norm(dim=-1)
        index = dist.argmin(-1, keepdim=True)
        return (stations + frac * lengths).gather(-1, index).squeeze(-1), dist.amin(-1)
    s, deviation = project(endpoint)
    origin, _ = project(torch.zeros_like(endpoint[:, :1]))
    return (torch.minimum(s - origin - deviation, distance_budget) / max_travel).clamp(0, 1)


@torch.no_grad()
def evaluate_modes(wm, posterior, actions, progress, comfort, risk_horizon, reward_scale, has_traffic=None):
    """Run H recurrent priors on a flat B*M batch. Share the real posterior, never the imagined state."""
    batch, modes, horizon, _ = actions.shape
    state = {k: v.repeat_interleave(modes, dim=0) for k, v in posterior.items()}
    feat = rollout(wm.dynamics, state, actions.reshape(batch*modes, horizon, 2))
    shape = (batch, modes, horizon)
    reward = wm.heads["reward"](feat).mode().reshape(shape)
    cont = wm.heads["cont"](feat).mean.reshape(shape).clamp(0, 1)
    distance = wm.heads["risk"](feat).mean().reshape(shape)
    danger = torch.exp(-distance.clamp_min(0) / max(1.0, risk_horizon / 2)).amax(-1)
    survival = cont.prod(-1)
    # A transition earns its own reward, subsequent rewards need prior survival.
    weights = torch.cat((torch.ones_like(cont[..., :1]), cont[..., :-1].cumprod(-1)), -1)
    utility = (1 + ((reward * weights).mean(-1) / reward_scale).tanh()) / 2
    score = (1 - danger) * survival * (5 * progress + 5 * utility + 2 * comfort) / 12
    parts = dict(score=score, danger=danger, survival=survival, reward_utility=utility,
                 progress=progress, comfort=comfort)
    if "b2d" in wm.heads:
        parts["legacy_score"] = score
        parts.update(score_segments(wm.heads["b2d"], feat, batch, modes, has_traffic))
    return parts


def comfort_score(actions, lateral_accel, last_pedal, accel, brake):
    pedal = actions[..., 0]
    previous = last_pedal[:, None, None].expand_as(pedal[..., :1])
    pedals = torch.cat((previous, pedal), -1)
    longitudinal = torch.where(pedals >= 0, accel * pedals, brake * pedals)
    jerk = longitudinal.diff(dim=-1) / 0.1
    cost = ((longitudinal[..., 1:].abs() / 3).square() +
            (lateral_accel / 3).square() + (jerk / 8).square()).mean(-1)
    return 1 / (1 + cost)
