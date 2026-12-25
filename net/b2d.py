"""Shared segment predictor for replay actions and counterfactual candidate actions."""
import torch
from torch import nn
import torch.nn.functional as F

from utils.b2d import HORIZONS

WEIGHTS = (.2, .3, .5)


def make_head(features):
    # Shared logits for causal risk prefixes and whole-window driving metrics.
    with torch.random.fork_rng(devices=[]):  # Leave HR actor/critic initialization unchanged.
        head = nn.Sequential(nn.Linear(features + 1, 128, bias=False), nn.LayerNorm(128, eps=1e-3),
                             nn.SiLU(), nn.Linear(128, 9))
    with torch.no_grad():
        head[-1].weight.mul_(.1)
        head[-1].bias.zero_()
        head[-1].bias[:4].fill_(-2.5)
    return head


def rollout(dynamics, state, actions=None, *, actor=None):
    """Predict s1..sH from replay actions or the actor on each predicted state."""
    features = []
    horizon = HORIZONS[-1] if actor is not None else actions.size(1)
    for t in range(horizon):
        if actor is None:
            action = actions[:, t]
        else:
            action = actor(dynamics.get_feat(state).detach()).mode()
        # img_step clips its argument in place.
        state = dynamics.img_step(state, action.clone(), sample=False)
        if "logit" in state and state["logit"].requires_grad:
            # Keep the mode forward and use the same probability gradient as RSSM sampling.
            probs = (1 - dynamics._unimix_ratio) * state["logit"].softmax(-1)
            state["stoch"] = state["stoch"].detach() + (probs - probs.detach())
        features.append(dynamics.get_feat(state))
    return torch.stack(features, dim=1)


def predict(head, feat, lengths=None, *, return_logits=False):
    """Peak prefix risk, plus five metrics at the end of each observed window."""
    horizons = [h for h in HORIZONS if h <= feat.shape[1]]
    requested = feat.new_tensor(horizons).expand(len(feat), -1)
    steps = requested.long() if lengths is None else lengths.clamp_min(1)
    index = (steps - 1).unsqueeze(-1)
    k = torch.arange(1, feat.size(1) + 1, device=feat.device, dtype=feat.dtype).expand(len(feat), -1)
    summary = .5 * (feat.cumsum(1) / k.unsqueeze(-1) + feat)
    # Dense metrics keep the requested horizon even when a terminal shortens the window.
    end = summary.gather(1, index.expand(-1, -1, feat.size(-1)))
    times = torch.cat((k, requested), 1) / HORIZONS[-1]
    features = torch.cat((summary, end), 1)
    raw = head(torch.cat((features, times.unsqueeze(-1)), -1)).float()
    peak = raw[:, :feat.size(1), :4].cummax(1).values
    risk = peak.gather(1, index.expand(-1, -1, 4))
    logits = torch.cat((risk, raw[:, feat.size(1):, 4:]), -1)
    return logits if return_logits else logits.sigmoid()


def actor_collision_loss(wm, actor, imag_state, weights):
    # Evenly spaced posterior starts bound the extra rollout cost without sampling RNG.
    stride = (weights.size(1) + 255) // 256
    anchors = slice(stride // 2, None, stride)
    state = {k: v[0, anchors].detach() for k, v in imag_state.items()}
    feat = rollout(wm.dynamics, state, actor=actor)
    collision = predict(wm.heads["b2d"], feat)[..., 0]
    risk = (collision * collision.new_tensor((.2, .4, .4))).sum(-1)
    # weights[1] includes only continuation at s0. Never mask a predicted crash at s1..sH.
    return (weights[1, anchors, 0] * risk).mean(), risk


def _sample_anchors(eligible, events):
    """48 uniform draws and 4 per event class, with replacement within the batch."""
    uniform = eligible.flatten().float()
    uniform = torch.where(eligible.any(), uniform, torch.ones_like(uniform))
    pools = events.reshape(-1, 4).T.float()
    counts = pools.sum(1, keepdim=True)
    # Missing classes share their slots equally in expectation among present classes.
    mixture = (pools / counts.clamp_min(1)).sum(0)
    fallback = torch.where(counts.any(), mixture, uniform)
    pools = torch.where(counts > 0, pools, fallback)
    return torch.cat((torch.multinomial(uniform, 48, replacement=True),
                      torch.multinomial(pools, 4, replacement=True).flatten()))


def segment_loss(wm, post, data):
    # Retrospective lengths already stop at episode ends. Also censor random replay cuts.
    y = data["b2d"]
    time = y.shape[1]
    t = torch.arange(time, device=y.device)
    length = y[..., -1].long()
    ends = t[:, None] + length
    usable = (length > 0) & (ends < time)
    first = data["is_first"].bool()
    age = t - torch.where(first, t, 0).cummax(1).values
    eligible = usable.any(-1) & (age >= 4)
    events = eligible[..., None] & ((y[..., :4] > 0) & usable[..., None]).any(2)
    # Anchor draws must not advance HR's imagination random stream.
    with torch.random.fork_rng(devices=[y.device] if y.is_cuda else []):
        flat = _sample_anchors(eligible, events)
    b, a = flat // time, flat % time
    valid = usable[b, a] & eligible[b, a, None]
    steps = length[b, a] * valid
    k = torch.arange(1, HORIZONS[-1] + 1, device=y.device)
    ids = (a[:, None] + k).clamp_max(time - 1)
    actions = data["action"][b[:, None], ids]
    actions = actions.masked_fill((k > steps.amax(-1, keepdim=True)).unsqueeze(-1), 0)
    state = {key: value[b, a] for key, value in post.items()}
    feat = rollout(wm.dynamics, state, actions)
    if "b2d" not in wm._config.grad_heads:
        feat = feat.detach()
    logits = predict(wm.heads["b2d"], feat, steps, return_logits=True)
    target = y[b, a, :, :-1]
    mask = valid[..., None] & (target >= 0)
    # Only completed windows supervise the peak logits. Invalid targets use -1.
    risk_loss = F.binary_cross_entropy_with_logits(
        logits[..., :4], target[..., :4].clamp_min(0), reduction="none")
    dense_loss = F.smooth_l1_loss(logits[..., 4:].sigmoid(), target[..., 4:], beta=.1, reduction="none")
    error = torch.cat((risk_loss, dense_loss), -1)
    count = mask.sum(0)
    channel = (error * mask).sum(0) / count.clamp_min(1)
    loss = channel[:, :4].mean(1) + channel[:, 4:].sum(1) / (count[:, 4:] > 0).sum(1).clamp_min(1)
    w = loss.new_tensor(WEIGHTS) * valid.any(0)
    return (w * loss).sum() / w.sum().clamp_min(1e-6)


def score_segments(head, feat, batch, modes, has_traffic=None):
    """One current reference mask per scene, shared across all candidate actions."""
    y = predict(head, feat).reshape(batch, modes, -1, 9)
    ref = y.new_zeros(batch) if has_traffic is None else torch.as_tensor(has_traffic, device=y.device)
    ref = ref.reshape(batch, 1, 1)
    gate = (1 - y[..., :4].amax(dim=(-2, -1))).square()
    danger, progress, _, efficiency, comfort = y[..., 4:].unbind(-1)
    # Progress already excludes outside/wrong-lane distance.
    utility = (.6*progress + .1*ref*efficiency + .2*(1-danger) + .1*comfort) / (.9 + .1*ref)
    w = y.new_tensor(WEIGHTS[:utility.shape[-1]])
    score = gate * ((utility * w).sum(-1) / w.sum())
    return dict(score=score, b2d_scores=gate[..., None] * utility, b2d_predictions=y,
                b2d_traffic=ref.reshape(batch))
