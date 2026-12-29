"""Controller-facing features and signed policy gradients for mode-based planners."""
import torch

from .core import utils


def tracking_speed(trajectories, interval):
    """Arc length per second over the HR controller's 2.5 second preview."""
    xy = trajectories[..., :max(1, round(2.5 / interval)), :2]
    steps = torch.diff(xy, dim=-2, prepend=torch.zeros_like(xy[..., :1, :]))
    # Smooth at a repeated knot for the double backward in the outer step.
    return (steps.square().sum(-1) + 1e-8).sqrt().mean(-1) / interval


NUM_FEATURES = 12


@torch.no_grad()
def caution_gate(plans, native_risk=None, native_modes=None):
    """Planner-invariant [0, 1] conflict/hazard gate combining safety drop and contrast."""
    prior = plans.prior[:, :native_modes] if native_modes is not None else plans.prior
    safety = (plans.safety[:, :native_modes] if (plans.safety is not None and native_modes is not None)
              else plans.safety)
    if safety is None:
        gate = prior.new_zeros(len(prior), 1)
    else:
        if (native_modes is not None and getattr(plans, "source_slots", None) is not None
                and plans.source_slots.shape[1] > 3):
            top = plans.source_slots[:, 3:]
        else:
            top = prior.argmax(-1, keepdim=True)
        top_s = safety.gather(-1, top)
        danger = ((0.86 - top_s) / 0.28).clamp(0., 1.)
        gap = ((safety.amax(-1, keepdim=True) - top_s) / 0.18).clamp(0., 1.)
        gate = torch.maximum(danger, gap)
    if native_risk is not None:
        gate = torch.maximum(gate, (native_risk * 1.8).clamp_max(1.))
    return gate


@torch.no_grad()
def features(plans, interval, temperature, *, v5_general=False):
    """Slot-equivariant calibration basis on policy observations only.

    Zero coefficients reproduce the input planner exactly. A planner with no
    quality channels still gets speed, geometry and utility calibration.
    """
    weights = (plans.prior / temperature).softmax(-1)
    speed = tracking_speed(plans.means, interval)
    progress = plans.progress if plans.progress is not None else (speed / 8.).clamp(0., 1.)
    safety = plans.safety if plans.safety is not None else torch.ones_like(speed)
    alignment = plans.alignment if plans.alignment is not None else torch.zeros_like(speed)
    # Average proposal risk under the original policy. A single global preference
    # for faster or slower plans cannot handle both stops and an open road.
    risk = (weights * (1. - safety)).sum(-1, keepdim=True)
    risk = (risk * (2.5 if v5_general else 5.)).clamp(0., 1.)
    v = (speed / 4.).clamp(0., 2.5)
    stopped = torch.exp(-speed)
    end = plans.means[..., -1, :2]
    side = (end[..., 1].abs() / 5.).clamp_max(2.)
    net = (end[..., 0] / (interval * plans.means.shape[-2] * 4.)).clamp(-1., 2.)
    channels = torch.stack((v, stopped, net, side, progress, 3. * safety,
                            alignment.clamp(-3., 3.), risk * v, risk * stopped, risk * progress,
                            risk * 3. * safety, v * (1. - safety) * 3.), dim=-1)
    return channels - (weights[..., None] * channels).sum(-2, keepdim=True)


def signed_gain(raw, logits, actions, unit=False):
    """Disco controls magnitude. It cannot turn a bad sampled action into a positive target."""
    if unit:
        return torch.ones_like(actions, dtype=raw.dtype)
    center = (logits.detach().softmax(-1) * raw).sum(-1)
    relative = utils.batch_lookup(raw, actions) - center
    return 1. + .5 * relative.tanh()


def reward_gain(response, logits, actions, advantage):
    """Modulate a signed update using the rule's change under observed rewards.

    Strengthen a good action if the rule promotes it, or a bad action if the
    rule suppresses it. An action-independent shift gives a unit multiplier.
    """
    probs = logits.detach().softmax(-1)
    relative = response - (probs * response).sum(-1, keepdim=True)
    scale = (.01 + (probs * relative.square()).sum(-1)).sqrt()
    signed = advantage.detach().sign() * utils.batch_lookup(relative, actions)
    return 1. + .5 * torch.tanh(signed / scale)


def signed_actor(logits, actions, advantage, gain):
    selected = utils.batch_lookup(logits.log_softmax(-1), actions)
    return -gain * advantage.detach().clamp(-5., 5.) * selected


def speed_loss(episode, means, logits, interval):
    """Train-only auxiliary on HR's observed safe-speed profile.

    The minimum reachable speed over the next second gives the tracker time to
    brake. This is an approximation on the collected path, never treated as a
    counterfactual return for an unexecuted trajectory. Its derivative reaches
    both the mode distribution and the actual trajectory, with the latter damped.
    """
    if episode.safe_speed is None:
        return logits.new_zeros(())
    target = episode.safe_speed.detach().clone()
    # Never roll a future target across episode boundaries.
    for lag in range(1, min(len(target), round(1. / interval) + 1)):
        target[:-lag] = torch.minimum(target[:-lag], episode.safe_speed[lag:] + lag * interval)
    speed = tracking_speed(means, interval)
    err = speed - target[:, None]
    # Prefer progress gently, penalize planning past the braking envelope more strongly.
    cost = (.35 * (-err).relu() + 1.8 * err.relu()) / 3.
    pi = logits.softmax(-1)
    ranking = (pi * cost.detach()).sum(-1)
    geometry = (pi.detach() * cost).sum(-1)
    return (ranking + .1 * geometry).mean()


def normalized_xy(log_prob, used, horizon):
    """Scale the XY score by the number of controller-relevant coordinates."""
    n = used.clamp_min(1) if used is not None else horizon
    return log_prob / (2 * n)
