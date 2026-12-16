"""Training-only replay and short-horizon safety supervision for DiscoRL.

Do not send any future state, event or box to the deployed planner.  Clock time,
action probabilities and terminal boundaries of RL unrolls remain unchanged.
"""
from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from b2d_metric_labels import EGO_HL, EGO_HW, _on_drivable, _rect_clearance


HORIZON = 4  # observed 0.5, 1.0, 1.5 and 2.0s
EVENT_KEYS = ("collision", "off_road", "route_deviation", "yield_emergency",
              "red_light", "stop_infraction")


def safety_event(events):
    return any(events.get(name, False) for name in EVENT_KEYS)


def annotate_step(out, window):
    """Cheap high-recall replay hint. Exact box tests run on the learner.

    Only the *new* criterion event and its preceding decisions count, not
    the many stationary decisions following an accident. Use the realized
    ego centres at the same timestamps as the surrounding actors.
    """
    event = any(row.get("safety_event", False) for row in window[:HORIZON])
    observed = out["reactive_step_mask"][:HORIZON]
    ego = out["realized_ego_traj"][:HORIZON, :2]
    boxes = out["reactive_boxes"][1:HORIZON+1]
    moving = bool(np.any((np.square(ego).sum(-1) > .75**2) & observed))
    bmask = out["reactive_bmask"][1:HORIZON+1] & observed[:, None]
    distance2 = np.square(boxes[..., :2] - ego[:, None, :]).sum(-1)
    radius = np.hypot(boxes[..., 3], boxes[..., 4]) + np.hypot(EGO_HL, EGO_HW)
    close = bool(moving and np.any((distance2 < (radius + .8)**2) & bmask))
    out.update(event_ahead=event, close_pass=close and not event, moving=moving)


def window_info(segment):
    rows = [s for s in segment[:-1] if s["is_valid_transition"]]
    if not rows:
        raise ValueError("A replay window needs a valid transition")
    # Saturate at the window level. Ten near misses need not make the
    # same long interaction ten times as likely as a short evasive action.
    event = any(s.get("event_ahead") for s in rows)
    close = any(s.get("close_pass") for s in rows)
    moving = any(s.get("moving") or s.get("stop_in_window") for s in rows)
    priority = 5. if event else 3. if close else 1. if moving else .25
    return len(rows), priority


@dataclass
class Draw:
    segments: list
    coefficients: list
    stats: dict


def draw_recent(pool, batch_size, env_id, lead_index, min_version, mix=.65, rng=np.random):
    """Keep slot zero fresh. Partition other eligible windows before drawing.

    Each of m disjoint random strata supplies one window with conditional
    probability q. With N eligible transitions, coefficient m/(B*N*q)
    per selected transition gives the replay part of the loss expectation
    (B-1)/B times the uniform transition mean, conditional on the strata.
    Fresh contributes 1/B. These are sampling weights, never Retrace ratios.
    """
    if not 0 <= mix < 1 or batch_size < 1:
        raise ValueError("Replay mix must be in [0,1) and batch size positive")
    fresh = pool.get_env_buffer(env_id).segments[lead_index]
    recent = [seg for b in pool.env_buffers.values() for seg in b.segments
              if seg is not fresh and (min_version is None or seg[0]["policy_version"] >= min_version)]
    m = min(batch_size - 1, len(recent))
    n_fresh = window_info(fresh)[0]
    selected, coef = [fresh], [1. / ((m + 1) * n_fresh)]
    stats = {"draws": m, "eligible": len(recent)}
    if not m:
        return Draw(selected, coef, stats)
    lengths, priority = np.asarray([window_info(seg) for seg in recent], dtype=float).T
    # Positive mass for every ordinary window and every skill.
    critical = priority > 1
    stats.update(eligible_critical=int(critical.sum()), sampled_critical=0)
    for ids in np.array_split(rng.permutation(len(recent)), m):
        baseline = lengths[ids] / lengths[ids].sum()
        tilted = baseline * priority[ids]
        q = (1 - mix) * baseline + mix * tilted / tilted.sum()
        j = int(rng.choice(len(ids), p=q))
        i = ids[j]
        selected.append(recent[i])
        coef.append(float(m / ((m + 1) * lengths.sum() * q[j])))
        stats["sampled_critical"] += int(critical[i])
    stats["weight_mass"] = sum(c * window_info(s)[0] for s, c in zip(selected, coef))
    return Draw(selected, coef, stats)


def weighted_rl_loss(per_step, valid, coefficients=None):
    if coefficients is None:
        return (per_step * valid).sum() / valid.sum().clamp_min(1.)
    # Do not renormalize on the sampled batch: the full eligible population
    # provided the denominator. Do not erase a genuine terminal transition.
    return (per_step * valid * coefficients).sum()


def frame_data(batch, columns=slice(None)):
    """Tensor views over actual transitions, never the bootstrap observation."""
    cur = {k: v[:-1, columns].flatten(0, 1) for k, v in batch["observations"].items()}
    names = ("reactive_boxes", "reactive_bmask", "reactive_step_mask", "realized_ego_traj",
             "drivable_patch", "drivable_valid", "progress_valid", "stop_in_window",
             "valid_transition", "event_ahead")
    cur.update({k: batch[k][:, columns].flatten(0, 1) for k in names})
    return cur


def clearance(trajs, frame):
    """Minimum signed separating-axis gap (metres), observed frames only.

    Negative values indicate overlap. Rotations are fixed for coordinate
    gradients so a candidate cannot win by rotating its footprint in place.
    """
    boxes = frame["reactive_boxes"][:, 1:HORIZON+1].float()
    observed = frame["reactive_step_mask"][:, :HORIZON]
    valid = (frame["reactive_bmask"][:, 1:HORIZON+1] & observed[..., None]
             & torch.isfinite(boxes).all(-1))
    b = torch.where(valid[..., None], boxes, 0.)[:, None]
    centre = trajs[:, :, :HORIZON, None, :2].float()
    yaw = trajs[:, :, :HORIZON, None, 2].float().detach()
    gap = _rect_clearance(centre, yaw, (EGO_HL, EGO_HW), b[..., :2], b[..., 2],
                          (b[..., 3], b[..., 4]))
    # As with the immediate Q anchor, rear-only hits cannot support an
    # at-fault counterfactual label.
    rel = b[..., :2] - centre.detach()
    forward = rel[..., 0] * yaw.cos() + rel[..., 1] * yaw.sin()
    gap = torch.where(valid[:, None] & (forward > -.5), gap, 100.)
    return gap.amin(-1)


def _gather(values, idx):
    return values.gather(1, idx[:, None]).squeeze(1)


def _mean(values, mask, floor=1):
    return torch.where(mask, values, 0.).sum() / mask.float().sum().clamp_min(floor)


@torch.no_grad()
def classify(trajs, utility, frame, gap=None):
    """Re-evaluate logged interactions on the CURRENT pool, excluding stale
    tails and states with no observed forward motion after a collision.
    Safe / unsafe below are local proxies, not CARLA counterfactual outcomes.
    """
    gap = clearance(trajs, frame) if gap is None else gap.detach()
    min_gap = gap.amin(-1)
    valid = (frame["valid_transition"] & frame["drivable_valid"]
             & frame["reactive_step_mask"][:, :HORIZON].all(-1))
    actual = frame["realized_ego_traj"][:, :HORIZON].float()
    actual_gap = clearance(actual[:, None], frame)[:, 0].amin(-1)
    moving = actual[..., :2].norm(dim=-1).amax(-1) > .75
    event = frame["event_ahead"]
    active = valid & (moving | event)
    close = active & ~event & (actual_gap < .8)
    # Exclude trivial stationary options when a moving alternative is
    # demonstrably feasible. Never use progress as a red-light label.
    xy = trajs[:, :, :HORIZON, :2].float()
    road = _on_drivable(frame["drivable_patch"], xy).amin(-1) > .5
    stop = frame["stop_in_window"]
    forward = xy[..., -1, 0]
    clear = (min_gap >= .45) & road & (forward >= -.25)
    # Signal obligations are handled by actual RL feedback and the anchor.
    # Never teach the selector to cross a regulated line using box data.
    useful = clear & ~stop[:, None]
    moving_alt = useful & (forward >= (actual[:, -1, 0].clamp(0., 6.) * .5)[:, None])
    useful = torch.where(moving_alt.any(1, keepdim=True), moving_alt, useful)
    risky = (min_gap < .10) | ~road
    top = utility.topk(min(8, utility.shape[-1]), dim=-1).indices
    risky_top = risky.gather(1, top).any(1)
    chosen = utility.argmax(1)
    selected_risk = _gather(risky, chosen)
    has_alt = useful.any(-1)
    # Critical successes include a safe observed crossing with a high-scored
    # colliding alternative. Failures alone overfit a single evasive response.
    relevant = active & (event | close | risky_top) & ~stop
    pair = relevant & has_alt & risky_top
    pos = utility.masked_fill(~useful, -torch.inf).argmax(-1)
    neg = utility.masked_fill(~risky, -torch.inf).argmax(-1)
    return dict(valid=valid, active=active, event=event, close=close, moving=moving,
                risky=risky, useful=useful, clear=clear, relevant=relevant, top=top,
                has_alt=has_alt, selected_risk=selected_risk, pair=pair, pos=pos, neg=neg)


def selection_loss(out, frame):
    """Contrast a plausible safe alternative with a high-ranked hazard.
    Only train the physical scorer with a small auxiliary gradient. Keep
    route and inertia priors fixed. Policy KL still sees every candidate.
    """
    utility = out["total_utility"].float()
    flags = classify(out["proposals"], utility, frame)
    j = out["j_phys"].float()
    scores = utility + .2 * (j - j.detach())
    margin = _gather(scores, flags["neg"]) - _gather(scores, flags["pos"]) + .15
    # Bounded slope even in states with a very strong competing route prior.
    penalty = .20 * F.softplus(margin / .20)
    return _mean(penalty, flags["pair"], floor=4), flags



@torch.no_grad()
def prior_target(meta, reference, temperature, critical, valid, cfg):
    """Turn relative Disco103 preferences into a bounded correction in utility units.

    The frozen reference scores the CURRENT pool including its route and
    inertia terms. A flat meta target leaves the reference unchanged. The
    temperature is per decision. No Top-K truncation is applied to the KL.
    """
    ordinary = float(cfg.get("ordinary_cap", .08))
    danger = float(cfg.get("critical_cap", .25))
    if not 0. < ordinary <= danger < float("inf"):
        raise ValueError("Expected 0 < ordinary_cap <= critical_cap < infinity")
    t = temperature.float().reshape(*meta.shape[:-1], 1)
    valid = valid.reshape(meta.shape[:-1])
    critical = critical.reshape_as(valid) & valid
    prior = reference.float() / t
    preference = meta.float()
    baseline = (prior.softmax(-1) * preference).sum(-1, keepdim=True)
    bound = torch.where(critical[..., None], danger, ordinary)
    shift = bound * torch.tanh((preference - baseline) * t / bound)
    target = prior + shift / t
    changed = (target.argmax(-1) != prior.argmax(-1)) & valid
    target_logp = target.log_softmax(-1)
    kl = (target_logp.exp() * (target_logp - prior.log_softmax(-1))).sum(-1)
    stats = dict(target_critical=critical.sum(), target_ordinary=(valid & ~critical).sum(),
                 target_critical_changes=(changed & critical).sum(),
                 target_ordinary_changes=(changed & ~critical).sum(),
                 target_prior_kl=_mean(kl, valid),
                 target_entropy=_mean(-(target_logp.exp() * target_logp).sum(-1), valid),
                 target_max_correction=torch.where(valid[..., None], shift.abs(), 0.).amax())
    return target, stats


def residual_loss(raw, cap, valid):
    """Penalize saturated pre-tanh scores, leaving small corrections free."""
    if cap <= 0:
        return raw.new_zeros(())
    centre = raw.mean(-1, keepdim=True)
    excess = ((raw - centre).abs() / cap - 1.25).relu()
    per_row = F.smooth_l1_loss(excess, torch.zeros_like(excess), reduction="none").mean(-1)
    return _mean(per_row + .02 * centre.squeeze(-1).square(), valid)

def generation_loss(out, frame, reference, elite=None):
    """Repair a near-collision inside the trust tube, without a gradient
    through actor motion, headings, sample choice, or self-ranked Q values.
    """
    trajs = out["proposals"].float()
    gaps = clearance(trajs, frame)
    flags = classify(trajs, out["total_utility"], frame, gaps)
    ref_flags = classify(reference, out["total_utility"], frame)
    # Work on the likely actions and their immediate competitors. Don't
    # attempt to fix a deep, unavoidable overlap by moving to the tube wall.
    with torch.no_grad():
        target = torch.zeros_like(flags["risky"]).scatter_(1, flags["top"], True)
        if elite is not None:
            target.scatter_(1, elite, True)
        radius = torch.linspace(.2, .8, HORIZON, device=gaps.device)
        near = (gaps < .45) & (gaps > -radius)
        repair = flags["relevant"][:, None, None] & target[..., None] & near
        keep = (frame["progress_valid"][:, None] & flags["active"][:, None]
                & flags["clear"] & ref_flags["clear"] & target)
    gap_loss = F.smooth_l1_loss(gaps, torch.full_like(gaps, .45), beta=.2, reduction="none")
    avoid = _mean(gap_loss, repair, floor=8)
    # Limit loss of forward motion vs the frozen generator on clear,
    # observed moving scenes. No progress pressure in regulated stops.
    forward_drop = (reference[:, :, HORIZON-1, 0] - trajs[:, :, HORIZON-1, 0] - .25).relu()
    progress = _mean(forward_drop, keep, floor=8)
    metrics = dict(generator_repair_points=repair.sum(),
                   generator_valid_states=flags["active"].sum(),
                   generator_safe_slots=(flags["clear"] & flags["active"][:, None]).sum(),
                   reference_safe_slots=(ref_flags["clear"] & flags["active"][:, None]).sum(),
                   generator_no_safe=(flags["active"] & ~flags["clear"].any(1)).sum(),
                   reference_no_safe=(flags["active"] & ~ref_flags["clear"].any(1)).sum(),
                   loss_clearance=avoid.detach(), loss_forward_guard=progress.detach())
    return avoid + .2 * progress, flags, metrics


def suppress_unsafe(flags, idx, weights):
    """Do not maximize an untrusted value on a high-risk elite."""
    # The meta elite can lie outside the deployable Top-K. Suppress
    # known hazards even if all the policy's current Top-K are safe.
    bad = flags["risky"].gather(1, idx) & flags["valid"][:, None]
    # Avoid amplifying a rare survivor with a tiny meta-target probability.
    return weights.masked_fill(bad, 0.)


def selector_metrics(flags, ref_logits, indices):
    """Hold the generator fixed to compare the learned and frozen rankers."""
    subset = lambda k: flags[k][indices]
    selected = subset("selected_risk")
    alternatives = subset("has_alt")
    valid = subset("active")
    choices = valid & alternatives
    ref_risk = _gather(subset("risky"), ref_logits.argmax(-1))
    return dict(eligible_states=valid.sum(),
                alternative_states=choices.sum(),
                critical_pairs=subset("pair").sum(),
                event_pairs=(subset("pair") & subset("event")).sum(),
                close_success_pairs=(subset("pair") & subset("close")).sum(),
                selector_unsafe=(selected & choices).sum(),
                reference_selector_unsafe=(ref_risk & choices).sum(),
                selector_fixed=(ref_risk & ~selected & choices).sum(),
                selector_regressed=(~ref_risk & selected & choices).sum())


class InteractionBank:
    """Bounded CPU memory of individual safety examples stratified by skill and
    outcome. Never feeds old rewards, logits or fictitious sequences to RL.
    Store at most one frame per class per fresh window and per route.
    """
    def __init__(self, per_class=4, seed=42):
        self.per_class = int(per_class)
        if self.per_class < 1:
            raise ValueError("Need at least one bank entry per class")
        self.rng = np.random.default_rng(seed)
        self.rows = {}
        self.seen = Counter()

    def __len__(self):
        return sum(len(bucket) for bucket in self.rows.values())

    def observe(self, data, flags, skill, route, step):
        # Reserve slots for successful interactions as well as events.
        # Keep interesting generator failures even if no safe slot exists.
        interest = flags["relevant"] & (flags["pair"] | ~flags["has_alt"] | flags["close"])
        for event in (False, True):
            ids = torch.where(interest & (flags["event"] == event))[0].cpu().numpy()
            if not len(ids):
                continue
            key = (skill, event)
            bucket = self.rows.setdefault(key, {})
            self.seen[key] += 1
            if route not in bucket and len(bucket) >= self.per_class:
                victim = int(self.rng.integers(self.seen[key]))
                if victim >= self.per_class:
                    continue
                del bucket[list(bucket)[victim]]
            idx = int(self.rng.choice(ids))
            bucket[route] = (int(step), {k: v[idx].detach().to("cpu", copy=True) for k, v in data.items()})

    def sample(self, n, step, min_age, device):
        eligible = {k: [data for t, data in rows.values() if step - t > min_age]
                    for k, rows in self.rows.items()}
        keys = [k for k, rows in eligible.items() if rows]
        if not keys or n <= 0:
            return None
        # Sample without replacement across skill/outcome buckets.
        rows = []
        for i in self.rng.permutation(len(keys))[:n]:
            bucket = eligible[keys[i]]
            rows.append(bucket[int(self.rng.integers(len(bucket)))])
        return {k: torch.stack([row[k] for row in rows]).to(device) for k in rows[0]}

    def state_dict(self):
        return dict(rows=self.rows, seen=dict(self.seen), rng=self.rng.bit_generator.state)

    def load_state_dict(self, state):
        self.rows = {k: {name: (step, {field: v.detach().cpu() for field, v in data.items()})
                         for name, (step, data) in bucket.items()} for k, bucket in state["rows"].items()}
        self.seen = Counter(state["seen"])
        self.rng.bit_generator.state = state["rng"]
