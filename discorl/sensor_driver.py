"""Frozen DinoDrift actor used by the existing Bench2Drive sensor agent."""
from functools import lru_cache
import json
from pathlib import Path

import torch
from omegaconf import OmegaConf

from .checkpoint import digest, read, restore_policy
from .execution import Continuity
from .policy import Policy

ENTRY = "agent.dino_drift_hr.discorl_adapter:DinoDriftHR"
ANCHOR = Path(__file__).resolve().parents[1] / "agent/dino_drift_hr/assets/anchor_traj_20_b2d.pt"


def pin_actor(spec, file):
    """Bind the frozen Stage-2 model and all external assets before starting CARLA."""
    if (spec["eval_track"] != "SENSORS" or Path(spec["eval_agent"]).name != "b2d_sensor_agent.py"
            or spec["condition_on_belief"] or not spec["use_ema"]):
        raise ValueError("Use the Stage-2 DinoDrift sensor agent with EMA and condition_on_belief=false")
    path = Path(file).expanduser().resolve(strict=True)
    signature = digest(path)
    payload = torch.load(path, map_location="cpu", weights_only=True)
    ident = payload["identity"]
    planner = ident["planner"]
    kw = planner["kwargs"]
    if (ident["format"] != "hr-discorl-dinodrift-v5" or planner["entry_point"] != ENTRY
            or ident["base_sha256"] != spec["sha256"] or digest(path) != signature):
        raise ValueError("Mismatched fine-tuned actor or Stage-2 checkpoint")
    if kw["use_cliv"] != spec["use_hr_teacher"]:
        raise ValueError("Teacher setting differs from the trained policy")
    verify_assets(spec, ident)
    spec.update(discorl_ckpt=str(path), discorl_sha256=signature, discorl_identity=ident,
                discorl_step=payload["step"], discorl_seed=payload["training"]["seed"],
                cliv_scoring_mode="discorl", cliv_horizon=kw["cliv_horizon"],
                route_align=kw["route_weight"], use_robust_route_scale=kw["robust_route_scale"])


def verify_assets(spec, ident):
    assets = {"anchor_path": digest(spec.get("anchor_path") or ANCHOR)}
    if spec["use_hr_teacher"]:
        assets.update({k: digest(spec[k]) for k in ("hr_ckpt_path", "hr_config_path")})
    if (assets != ident["planner"]["assets_sha256"]
            or digest(spec["weights"]) != ident["base_sha256"]):
        raise ValueError("DinoDrift stage, teacher or anchor assets have changed")


@lru_cache(maxsize=1)
def load_actor(manifest):
    # Shared by the evaluator preflight and the dynamically imported sensor agent.
    from agent.dino_drift_hr.discorl_adapter import DinoDriftHR
    spec = json.loads(Path(manifest).read_text())
    if "discorl_identity" not in spec:
        pin_actor(spec, spec["discorl_ckpt"])
    ident = spec["discorl_identity"]
    p = ident["planner"]
    payload = read(spec["discorl_ckpt"], ident)
    if digest(spec["discorl_ckpt"]) != spec["discorl_sha256"] or p["entry_point"] != ENTRY:
        raise ValueError("Actor changed after manifest creation")
    verify_assets(spec, ident)
    cfg = OmegaConf.create(dict(credit_profile="v3", temperature=ident["temperature"],
                                residual_cap=ident["cap"], xy_std=ident["xy_std"],
                                v5_general=bool(p.get("v5_general", False)),
                                **{k: p[k] for k in ("calibrated", "joint_execution", "guided_exploration",
                                                    "native_anchor_only", "use_maneuvers")}))
    device = spec.get("device", "cuda:0")
    with torch.random.fork_rng():
        planner = DinoDriftHR(checkpoint=spec["weights"], hr_ckpt_path=spec["hr_ckpt_path"],
                              hr_config_path=spec["hr_config_path"], anchor_path=str(spec.get("anchor_path") or ANCHOR),
                              **p["kwargs"])
        policy = Policy(planner, cfg).to(device).eval()
    restore_policy(policy, payload)
    return policy.requires_grad_(False)


class SensorDriver:
    """Per-route state. No training-time labels, map queries or actor lists are used."""
    def __init__(self, policy):
        self.policy = policy
        self.reset()

    def reset(self):
        self.policy.planner.reset_episode()
        self.continuity = Continuity()
        self.distance = 0.
        self.trace = []

    @torch.no_grad()
    def plan(self, image, ego, points, frames, timestamp, controls):
        if len(set(frames)) != 1:
            raise RuntimeError("The four RGB frames must be synchronized")
        frame = int(frames[0])
        if self.trace:
            last = self.trace[-1]
            if frame <= last["frame"] or timestamp <= last["time"] or len(controls) != 5:
                raise ValueError("Non-monotone camera frames, timestamps or missing executed controls")
            self.continuity.observe(last["selected"], self.policy.planner.modes,
                                    self.distance, timestamp - last["time"])
        self.distance = 0.
        route = ego.new_tensor(points).reshape(1, -1, 2)
        mask = torch.ones(route.shape[:2], device=route.device, dtype=torch.bool)
        planner = self.policy.planner
        cache = planner.encode_inputs(image, ego, route, mask, frame, timestamp, controls)
        if self.policy.joint:
            cache["continuity"] = self.continuity.features(self.policy.std)
        action, traj, logits, plans = self.policy.act({}, cache, greedy=True)
        prior = plans.prior[:, :planner.modes]
        delta = torch.zeros_like(prior)
        if planner.use_cliv:
            delta = planner.cliv_fusion(delta, cache["cliv_q_adv"], cache["cliv_p_col"],
                                        cache["cliv_p_off"], cache["cliv_u_epist"])
        self.trace.append(dict(frame=frame, time=float(timestamp), selected=int(action.item()),
                               native_prior=int(prior.argmax().item()),
                               without_cliv=int((prior - delta).argmax().item()),
                               cliv_max_delta=float(delta.abs().max().item()),
                               top1_prob=float(logits.softmax(-1).amax().item()),
                               controls_10hz=len(controls)))
        return traj[0].cpu().numpy()
