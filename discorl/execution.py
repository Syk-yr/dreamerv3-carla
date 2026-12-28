"""Score maneuver choices using the planner observations and recent ego motion."""
import math

import torch

from .maneuvers import EXTRA, POINTS


class Continuity:
    """A short, distance-limited preference for finishing a started lateral shift."""
    def __init__(self):
        self.direction = None
        self.distance = self.seconds = 0.

    def features(self, tensor):
        strength = min(self.distance / 6., self.seconds / 1.5, 1.)
        return tensor.new_tensor([[float(self.direction == k) * strength for k in (0, 1)]])

    def observe(self, action, modes, distance, seconds):
        side = action - modes - 1
        if side in (0, 1) and self.direction != side:
            self.direction = side
            self.distance, self.seconds = 34., 8.
        self.distance = max(0., self.distance - distance)
        self.seconds = max(0., self.seconds - seconds)
        if min(self.distance, self.seconds) == 0:
            self.direction = None


@torch.no_grad()
def forecast_risk(plans, occ, interval):
    """De-bias the classifier for the 4:1 positive cost and discount distant occupancy.

    The camera grid measures the current footprint. Treating a possible overlap
    four seconds ahead exactly like a near overlap causes persistent braking.
    """
    xy = plans.means[..., :2]
    probability = (occ - math.log(4.)).sigmoid()
    delta = xy[..., None,:] - xy.new_tensor(POINTS)
    delta[...,0] += 1.
    weight = torch.exp(-((delta / xy.new_tensor((2.3, 1.15))).square().sum(-1)))
    time = torch.arange(1, xy.shape[-2]+1,device=xy.device) * interval
    weight *= torch.exp(-.55 * (time-1.5).relu())[:,None]
    return (weight.amax(-2) * (probability[:,None,:] - .07).relu()).amax(-1)


@torch.no_grad()
def calibrated_cost(plans, occ, interval, risk=None, *, v3=False):
    history, quality = plans.execution
    if risk is None:
        risk = forecast_risk(plans, occ, interval)
    adjust = (-2.8 if v3 else -3.5) * risk
    # An explicit zero-speed option remains available. Prefer a feasible
    # native braking trajectory when the predicted danger is remote.
    native = (plans.source_slots[:,EXTRA:] if getattr(plans, "source_slots", None) is not None
              else plans.prior[:,:-EXTRA].argmax(-1,keepdim=True))
    imminent = risk.gather(1,native).squeeze(-1)
    # Rate the changed trajectories themselves. Do not carry the parent
    # candidate's drivable-area and collision scores into lateral decisions.
    road, clear = quality
    if v3:
        detour_ok = (road * clear * (1. - risk[:, -2:])).clamp(0., 1.)
        best_detour = detour_ok.amax(-1)
        adjust[:, -EXTRA] -= .90 * (1. - imminent.clamp(0., 1.)) + .65 * best_detour
        # Gently assist feasible lateral detours when native path is imminently blocked.
        adjust[:, -2:] += .45 * imminent.clamp(0., 1.)[:, None] * detour_ok
    else:
        adjust[:, -EXTRA] -= .65 * (1. - imminent.clamp(0., 1.))
    adjust[:, -2:] += road.clamp_min(.015).log() + .4 * clear.clamp_min(.015).log()
    # Only favor completing a shift while it is still predicted clear.
    confidence = (road * clear * (1.-risk[:,-2:])).clamp(0.,1.)
    # A lane-wide shift must remain available until the rear axle has also
    # passed the obstruction. Attenuate the preference on unsafe paths.
    reliable = ((road * clear - .18) / .30).clamp(0.,1.)
    adjust[:,-2:] += history * 3.4 * confidence.sqrt() * reliable - history.flip(-1) * 1.2
    return adjust


@torch.no_grad()
def entry_log_prior(plans, occupancy, interval, temperature):
    """Only explore a new shift when it plausibly clears an occupied path.

    Use the camera prediction and native policy on this observation. A
    long-lived option sampled on a clear road can otherwise accumulate many
    off-lane penalties unrelated to its utility when a lane is obstructed.
    """
    history, (road, clear) = plans.execution
    risk = forecast_risk(plans, occupancy, interval)
    weights = (plans.prior[:,:-EXTRA] / temperature).softmax(-1)
    native = (weights * risk[:,:-EXTRA]).sum(-1,keepdim=True)
    benefit = ((native - risk[:,-2:]) / .18).clamp(0.,1.)
    quality = ((road * clear - .18) / .30).clamp(0.,1.)
    # Odds multipliers span 1/50 through 2. Every feasible option remains
    # sampleable. This term acts identically on rollout, replay and evaluation.
    factor = .02 + 1.98 * benefit * quality
    opening = torch.where(history > 0., torch.zeros_like(factor), factor.log())
    return torch.cat((torch.zeros_like(plans.prior[:,:-2]), opening), -1)
