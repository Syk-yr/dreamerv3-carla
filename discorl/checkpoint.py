"""Portable, atomic HR checkpoints. No CARLA state or base model is overwritten."""
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
from omegaconf import OmegaConf
import torch

from .core import optimizers, types, utils
from .core.networks.action_models import LSTMState

FORMAT = "hr-discorl-v1"


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as source:
        for data in iter(lambda: source.read(1 << 20), b""):
            sha.update(data)
    return sha.hexdigest()


def identity(cfg):
    """Identity of the frozen weights, projection semantics and observation rig."""
    planner = OmegaConf.to_container(cfg.agent[cfg.planner], resolve=True)
    checkpoint = planner["kwargs"].pop("checkpoint", None)
    version = FORMAT if cfg.credit_profile == "legacy" else f"hr-discorl-{cfg.credit_profile}-v1"
    if cfg.get("joint_execution", False):
        version = "hr-discorl-aligned-v2"
    if cfg.get("guided_exploration", False):
        version = "hr-discorl-guided-v2"
    if cfg.credit_profile == "v3":
        version = "hr-discorl-v4" if cfg.get("native_anchor_only", False) else "hr-discorl-v3"
    if cfg.planner == "dinodrift":
        version = "hr-discorl-dinodrift-v5"
        kw = planner["kwargs"]
        assets = {}
        if kw.get("use_cliv", True):
            for key in ("hr_ckpt_path", "hr_config_path"):
                assets[key] = digest(kw.pop(key))
        anchor = kw.pop("anchor_path", None) or (
            Path(__file__).resolve().parents[1] / "agent/dino_drift_hr/assets/anchor_traj_20_b2d.pt")
        assets["anchor_path"] = digest(anchor)
        planner.update(assets_sha256=assets, **{
            key: cfg.get(key, False) for key in
            ("use_maneuvers", "calibrated", "joint_execution", "guided_exploration", "native_anchor_only")})
        if cfg.get("v5_general", False):
            planner["v5_general"] = True
    return dict(format=version, planner=planner, mode=cfg.mode, controller=cfg.controller,
                temperature=cfg.temperature,
                cap=cfg.residual_cap, xy_std=list(cfg.xy_std),
                base_sha256=digest(checkpoint) if checkpoint else None,
                rule_sha256=digest(cfg.rule_from or Path(__file__).parent / "core/checkpoint/disco_103.npz"))


def training_spec(cfg):
    keys = ("seed", "sampler", "traffic", "support_episodes", "town_cycles", "route_split", "generator_lr", "head_lr", "meta_lr",
            "discount", "reward_scale", "xy_cost", "carla_quality", "carla_extra_args", "actors", "train_envs")
    spec = {k: v for k, v in OmegaConf.to_container(cfg, resolve=True).items() if k in keys}
    spec["protocol"] = "hr-planner-v2"
    if cfg.credit_profile != "legacy":
        spec.update(protocol=f"hr-planner-{cfg.credit_profile}-v1", calibration_lr=cfg.calibration_lr,
                    speed_cost=cfg.speed_cost)
    if cfg.get("joint_execution", False):
        spec.update(protocol="hr-planner-aligned-v2", joint_execution=True, stable_values=True)
    if cfg.get("guided_exploration", False):
        spec.update(protocol="hr-planner-guided-v2", guided_exploration=True, actor_beta1=cfg.actor_beta1)
    if cfg.credit_profile == "v3":
        spec.update(protocol=("hr-planner-v4" if cfg.get("native_anchor_only", False) else "hr-planner-v3"),
                    cf_weight=float(cfg.cf_weight),
                    outer_cf_weight=float(cfg.outer_cf_weight),
                    adapter_meta_lr=float(cfg.adapter_meta_lr))
    if cfg.planner == "dinodrift":
        spec.update(protocol=("hr-planner-dinodrift-v5_1" if cfg.get("v5_general", False) else "hr-planner-dinodrift-v5"),
                    stable_values=True, **{
            k: cfg.get(k) for k in ("cf_v5_lane_check", "cf_v5_yield_margin", "target_kl_stop",
                                    "cliv_lr", "actor_beta1", "use_maneuvers", "steps")})
        if cfg.get("v5_general", False):
            spec.update(v5_general=True, train_on_query=bool(cfg.get("train_on_query", False)))
            if cfg.get("v5_balanced_reward", False):
                spec.update(v5_balanced_reward=True, actor_weight=float(cfg.get("actor_weight", 0.65)))
    for server in spec["train_envs"]:
        env = server["env_configs"]
        env["route_sha256"] = digest(env.pop("route_file"))
    return spec


def training_metadata(payload):
    # Pilot checkpoints predate configurable support XY loss and road grouping.
    return {"xy_cost": .05, "route_split": "id", **payload["training"]}


def write_json(path, data):
    text = json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def run_directory(cfg):
    path = Path(cfg.logdir).expanduser().resolve()
    path.mkdir(parents=True, exist_ok=True)
    # Refuse HR, Dreamer or unrelated directories even if --logdir was mistyped.
    if any(p.name not in {"evaluation", ".disc_lock"} for p in path.iterdir()):
        if not (path / "disc_run.json").is_file():
            raise RuntimeError(f"Use a dedicated DiscoRL logdir, found unrelated files in {path}")
    return path


@contextmanager
def training_directory(cfg):
    import fcntl
    path = run_directory(cfg)
    with (path / ".disc_lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = path / "disc_run.json"
        spec = dict(identity=identity(cfg), training=training_spec(cfg))
        if manifest.exists():
            previous = json.loads(manifest.read_text())
            if previous.get("identity") != spec["identity"] or training_metadata(previous) != spec["training"]:
                raise ValueError("Incompatible planner, data, rule or settings. Choose a separate logdir.")
        if not manifest.exists():
            write_json(manifest, spec)
        (path / "cycles").mkdir(exist_ok=True)
        yield path, spec


def rng_snapshot(device):
    name, keys, pos, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), pos, has_gauss, cached),
                torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if torch.device(device).type == "cuda" else None)


def save(path, learner, spec):
    state = learner.rule_state
    payload = dict(
        **spec, step=learner.step, decisions=learner.decisions, ticks=learner.ticks,
        weights=utils.detach(learner.policy.parameters_for_update()),
        meta_model=learner.rule.meta_net.state_dict(),
        meta_adapter=(learner.rule.adapter.state_dict()
                      if getattr(learner.rule, "adapter", None) is not None else None),
        outer=learner.outer.state_dict() if learner.outer else None,
        inner=vars(learner.inner_state), target=state["target_params"],
        recurrent=tuple(state["rnn_state"]), adv=vars(state["adv_ema_state"]),
        td=vars(state["td_ema_state"]), rng=rng_snapshot(learner.cfg.device))
    temporary = path.with_suffix(".pt.tmp")
    with temporary.open("wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def read(path, expected):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("identity") != expected:
        raise ValueError("DiscoRL checkpoint does not match planner, policy or base weights")
    return payload


@torch.no_grad()
def restore_policy(policy, payload):
    params = policy.parameters_for_update()
    weights = payload["weights"]
    if weights.keys() != params.keys():
        raise ValueError("Trainable parameter names differ")
    for name, value in weights.items():
        if value.shape != params[name].shape or not torch.isfinite(value).all():
            raise ValueError(f"Invalid checkpoint tensor {name}")
    for name, param in params.items():
        param.copy_(weights[name])


def resume(path, learner, spec):
    payload = read(path, spec["identity"])
    if training_metadata(payload) != spec["training"]:
        raise ValueError("Training settings or route files changed")
    restore_policy(learner.policy, payload)
    learner.rule.meta_net.load_state_dict(payload["meta_model"], strict=True)
    if getattr(learner.rule, "adapter", None) is not None and payload.get("meta_adapter") is not None:
        learner.rule.adapter.load_state_dict(payload["meta_adapter"], strict=True)
    if learner.outer:
        learner.outer.load_state_dict(payload["outer"])
    device = learner.cfg.device

    def move(value):
        return value.to(device) if isinstance(value, torch.Tensor) else value

    learner.inner_state = utils.tree_map(move, optimizers.AdamState(**payload["inner"]))
    learner.rule_state = utils.tree_map(move, dict(
        target_params=payload["target"], rnn_state=LSTMState(*payload["recurrent"]),
        adv_ema_state=types.EmaState(**payload["adv"]), td_ema_state=types.EmaState(**payload["td"])))
    learner.step, learner.decisions, learner.ticks = payload["step"], payload["decisions"], payload["ticks"]
    rng = payload["rng"]
    random.setstate(rng["python"])
    name, keys, pos, has_gauss, cached = rng["numpy"]
    np.random.set_state((name, np.asarray(keys, np.uint32), pos, has_gauss, cached))
    torch.set_rng_state(rng["torch"])
    if rng["cuda"] is not None and torch.device(device).type == "cuda":
        torch.cuda.set_rng_state(rng["cuda"], device)
