"""Optional maneuver expansion and training-only collision supervision for HR.

Expose a sparse, camera-derived feature lattice in the ego frame, in metres.
Adapters supply visual features and a local navigation polyline. Actor labels
are only fetched on training transitions, after an action has been chosen.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .core import utils
from .credit import tracking_speed
from .planner import Plans

FORWARD = (4., 5.5, 7., 9., 11., 13., 15., 18.)
LEFT = (-3., -1.5, 0., 1.5, 3.)
POINTS = [(x,y) for x in FORWARD for y in LEFT if abs(y) < .68 * (x - .8)]
EXTRA = 3


def occupied_cells(ego):
    """Approximate static-scene and traffic footprints at the current tick."""
    from envs.carla_gym.utils.obstacles import obstacle_boxes
    tf = ego.vehicle.get_transform()
    heading = math.radians(tf.rotation.yaw)
    c, s = math.cos(heading), math.sin(heading)
    # CARLA y points right, planner y points left.
    centers = np.asarray(POINTS) @ np.array([[c, s], [s, -c]])
    centers += [tf.location.x, tf.location.y]
    labels = np.zeros(len(POINTS), dtype=np.float32)
    for kind, box, _ in obstacle_boxes(ego):
        if kind == "ego" or abs(box.location.z - tf.location.z) > box.extent.z + 1.6:
            continue
        phi = math.radians(box.rotation.yaw)
        co, si = math.cos(phi), math.sin(phi)
        delta = centers - (box.location.x, box.location.y)
        local = delta @ np.array([[co, -si], [si, co]])
        # A small dilation covers the gaps between the finite set of ray samples.
        labels[(np.abs(local[:,0]) < box.extent.x + .6)
               & (np.abs(local[:,1]) < box.extent.y + .35)] = 1.
    return labels


@torch.no_grad()
def transforms(reference, prior, route, mask, interval, continuity=None, *, parents=None):
    """Pick native stop and moving slots and construct smooth, symmetric offsets.

    Preserve the longitudinal shape of the nearest progressive native mode.
    Shift towards an offset relative to the route to avoid adding the same
    lateral displacement at every replan. Reject poorly supported geometry.
    """
    speed = tracking_speed(reference, interval)
    xy = reference[..., :2]
    target = min(3.75, 15. / (reference.shape[-2] * interval))
    p = (prior - prior.amax(-1, keepdim=True)).clamp_min(-4.)
    anchor = (p - 1.25 * (speed - target).abs() + .15 * xy[..., -1, 0]).argmax(-1)
    stop = speed.argmin(-1)
    idx = torch.stack([stop, anchor, anchor], 1)
    if parents is not None:
        # Very close scores can reverse order under batched attention.
        # A bootstrap row has no recorded action and uses the current ranks.
        idx = torch.where(parents >= 0, parents, idx)
    rows = torch.arange(len(idx), device=idx.device)
    start = reference[rows[:,None], idx].clone()
    moving = start[:,1,:,:2].clone()
    # Tangent at the nearest valid segment.
    edge = torch.diff(route,dim=1)
    valid = mask[:,1:] & mask[:,:-1] & (edge.square().sum(-1) > .01)
    tangent = F.normalize(edge,dim=-1)
    dist2 = (moving[:,:,None] - route[:,None,:-1]).square().sum(-1)
    near = dist2.masked_fill(~valid[:,None],float("inf")).argmin(-1)
    direction = tangent[rows[:,None],near]
    normal = torch.stack((-direction[...,1],direction[...,0]), -1)
    offset = ((moving - route[rows[:,None], near]) * normal).sum(-1)
    steps = torch.diff(moving,dim=1,prepend=torch.zeros_like(moving[:,:1]))
    distance = steps.norm(dim=-1).cumsum(-1)
    if continuity is None:
        target_offset = start.new_tensor([2.75, -2.75])[None,:,None]
        ramp = (distance / 9.5).clamp(0., 1.)[:,None]
        limit = 3.25
    else:
        # A new plan starts from the current car pose. During the second
        # half of a shift, a full new ramp bends back into the obstruction.
        nearest = route[:,:-1].square().sum(-1).masked_fill(~valid,float("inf")).argmin(-1)
        axis = tangent[rows,nearest]
        lateral = torch.stack((-axis[:,1],axis[:,0]), -1)
        initial = -(route[rows,nearest] * lateral).sum(-1)
        target_offset = start.new_tensor([3.35, -3.35])[None,:,None]
        length = (4.5 + 1.65 * (target_offset - initial[:,None,None]).abs()).clamp(5.,10.5)
        ramp = (distance[:,None] / length).clamp(0., 1.)
        limit = 3.8
    amount = (target_offset - offset[:,None]).clamp(-limit,limit) * (ramp.square() * (3. - 2. * ramp))
    start[:,1:,:,:2] += amount[...,None] * normal[:,None]
    delta = torch.diff(start[:,1:,:,:2], dim=2, prepend=torch.zeros_like(start[:,1:,:1,:2]))
    start[:,1:,:,2] = torch.atan2(delta[...,1], delta[...,0])
    start[:,0] = 0.
    usable = valid.sum(-1).ge(5) & (moving[:,-1,0] > 7.)
    drift = offset.abs().amax(-1)
    eligible = usable & (drift < 2.5)
    if continuity is not None:
        # Distinguish initiating a new shift from completing the current one.
        finishing = (continuity > 0) & ((usable & (drift < 4.7))[:,None])
        eligible = eligible[:,None] | finishing
    return idx, start, eligible


def extend(plans, cache, interval, joint=False):
    """Append a stop and two lateral modes. Keep every original mode and score."""
    if plans.safety is None or plans.progress is None or plans.alignment is None:
        raise ValueError("Maneuver expansion requires candidate safety, progress and alignment")
    recorded = cache.get("source_slots")
    parents = None if recorded is None else recorded[:,:EXTRA]
    top = plans.prior.detach().argmax(-1, keepdim=True)
    if recorded is not None:
        top = torch.where(recorded[:,EXTRA:] >= 0, recorded[:,EXTRA:], top)
    idx, ref, enabled = transforms(plans.reference, plans.prior.detach(), cache["route"], cache["mask"],
                                   interval, cache.get("continuity"), parents=parents)
    batch = torch.arange(len(idx),device=idx.device)[:,None]
    residual = (plans.means - plans.reference)[batch, idx]
    scale = residual.new_tensor([.05, 1., 1.])[None,:,None,None]
    new = ref + scale * residual
    # At initialization the greedy policy is exactly the unmodified planner.
    # There is no change to the HR controller or the pre-existing modes.
    margin = plans.prior.new_tensor([.65, .95, .95])[None].expand_as(idx).clone()
    margin[:,1:] += (~enabled.reshape(len(idx), -1)).float() * 12.
    # All new scores are relative to the best native candidate. Retain this
    # derivative in joint training so a common shift of scores cancels exactly.
    original = (plans.prior if joint else plans.prior.detach()).gather(1, top)
    def append(x, y):
        return torch.cat((x, y),1)
    def duplicate(x):
        return append(x, x[batch,idx])
    world = None
    if getattr(plans, "world_features", None) is not None:
        w_pad = plans.world_features.new_zeros(len(idx), EXTRA, plans.world_features.shape[-1])
        world = append(plans.world_features, w_pad)
    return Plans(append(plans.means,new), append(plans.reference,ref),
                 append(plans.prior, original - margin), plans.scene, duplicate(plans.candidates),
                 duplicate(plans.safety), duplicate(plans.progress), duplicate(plans.alignment),
                 patches=cache["patches"], source_slots=torch.cat([idx,top],1),
                 world_features=world)


@torch.no_grad()
def contact(xy, cells):
    """Conservative front-footprint proxy on a static occupancy field."""
    # Only a per-candidate prior. Moving participants still require actual feedback.
    delta = xy[...,None,:] - xy.new_tensor(POINTS)
    delta[...,0] += 1.
    overlap = torch.exp(-((delta / xy.new_tensor([2.3, 1.15])).square().sum(-1)))
    return (overlap.amax(-2) * cells[:,None,:]).amax(-1)


class Maneuvers(nn.Module):
    """Estimate occupancy from camera features, then calibrate the learned actor."""
    def __init__(self, width, joint=False, v3=False, v5_general=False):
        super().__init__()
        self.sensor = nn.Linear(width, 1)
        nn.init.zeros_(self.sensor.weight)
        nn.init.constant_(self.sensor.bias, -3.5)
        self.joint = joint
        self.v3 = v3
        self.v5_general = v5_general
        self.preference = nn.Parameter(torch.zeros(9 if joint else 5))

    def forward(self, plans, interval, temperature=.5):
        occ = self.sensor(plans.patches).squeeze(-1)
        # The actor cannot hide obstacles by moving the detector parameters.
        # A blank detector has zero effect on the initial action distribution.
        with torch.no_grad():
            if self.joint:
                from .execution import forecast_risk
                risk = forecast_risk(plans, occ, interval)
            else:
                prob = (occ.sigmoid() - .07).relu()
                risk = contact(plans.means[...,:2], prob)
            v = tracking_speed(plans.means, interval)
            stand = torch.exp(-v)
            prior = plans.prior[:,:-EXTRA]
            weight = (prior / temperature).softmax(-1)
            native_stop = (weight * stand[:,:-EXTRA]).sum(-1,keepdim=True)
            native_risk = (weight * risk[:,:-EXTRA]).sum(-1,keepdim=True)
            # Distinct actor coefficients for free-flow and conflict states
            # avoid averaging opposite speed corrections into one global bias.
            # This gate uses planner predictions only, also when replaying.
            if self.v5_general:
                from .credit import caution_gate
                caution = caution_gate(plans, native_risk=native_risk, native_modes=prior.shape[-1])
            else:
                top = (plans.source_slots[:,EXTRA:] if getattr(plans, "source_slots", None) is not None
                       else prior.argmax(-1, keepdim=True))
                native_safety = plans.safety.gather(-1, top)
                caution = ((.965 - native_safety) / .12).clamp(0., 1.)
                caution = torch.maximum(caution, (native_risk * 1.8).clamp_max(1.))
            hold = torch.zeros_like(v)
            hold[:,-EXTRA] = 1.
            offset = torch.zeros_like(v)
            offset[:,-2:] = 1.
            channels = [hold, hold * native_stop * 3., offset, offset * native_risk * 3., native_risk * stand]
            if self.joint:
                # Separate braking behind an obstacle from clearing it while
                # turning. All coefficients start at zero. Only the observed
                # camera, route, and the candidate plans enter these features.
                k = min(plans.means.shape[-2]-1, max(0, round(1.5/interval)-1))
                xy = plans.means[...,k,:2]
                steer = (xy[...,1].abs() / xy.norm(dim=-1).clamp_min(1.)).clamp_max(.5) * 2.
                native_turn = (weight * steer[:,:-EXTRA]).sum(-1,keepdim=True)
                relief = native_risk - risk
                channels += [2.*relief, 3.*offset*relief, 4.*steer*native_risk, 4.*hold*native_turn]
            phi = torch.stack(channels, -1)
        # Relative risk, with bounded additive influence in the shared actor.
        adjustment = (-1.5 if self.v3 else -4.) * risk
        if getattr(plans, "execution", None) is not None:
            from .execution import calibrated_cost
            adjustment = calibrated_cost(plans, occ, interval, risk if self.joint else None, v3=self.v3)
        return phi @ self.preference + adjustment, occ, caution


def supervision(episode, logits, output, plans, interval, *, v3=False):
    """Per-cell classification and a bounded, training-only collision cost."""
    cells = episode.occupancy
    if cells is None:
        raise ValueError("Missing training-only HR occupancy labels")
    raw = output["occupancy"][:-1]
    if v3:
        bce = F.binary_cross_entropy_with_logits(raw, cells, pos_weight=raw.new_tensor(2.5))
        with torch.no_grad():
            predicted = (raw.sigmoid() > .5).float()
            positives = cells.sum()
            hit = (predicted * cells).sum()
        return .25 * bce, dict(occupancy_bce=bce.item(), hazard_kl=0.0,
                               cell_true=positives.item(), cell_pred=predicted.sum().item(),
                               cell_hits=hit.item())
    bce = F.binary_cross_entropy_with_logits(raw, cells, pos_weight=raw.new_tensor(4.))
    with torch.no_grad():
        hazard = contact(plans.means[:-1,...,:2],cells)
        predicted = (raw.sigmoid() > .5).float()
        positives = cells.sum()
        hit = (predicted * cells).sum()
        speed = tracking_speed(plans.means[:-1], interval)
        # Account for opportunity cost of a long standstill only when at
        # least one progressive candidate clears the current occupied cells.
        progress = (speed / 4.).clamp_max(1.)
        benefit = (1. - hazard) * progress
        utility = .65 * benefit - 3. * hazard
        target = (logits.detach() + utility).softmax(-1)
    # Projection is an auxiliary objective. Only the sampled action receives
    # the HR return and a signed Disco103 adjustment.
    cost = utils.categorical_kl(target.clamp_min(1e-20).log(), logits).mean()
    return .3 * bce + .6 * cost, dict(occupancy_bce=bce.item(), hazard_kl=cost.item(),
                                      cell_true=positives.item(), cell_pred=predicted.sum().item(),
                                      cell_hits=hit.item())
