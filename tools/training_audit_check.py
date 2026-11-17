"""Read-only source probes. No CARLA launch, repository writes, or training run."""
import argparse
import ast
import copy
import hashlib
import inspect
import json
import math
import sys
from collections import deque
from pathlib import Path
from types import SimpleNamespace as NS

sys.dont_write_bytecode = True
parser = argparse.ArgumentParser()
parser.add_argument("--root", type=Path, default=Path("E:/code/HR"))
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--verify", action="store_true", help="Assert the corrected behavior.")
args = parser.parse_args()
sys.path.insert(0, str(args.root))

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn
from utils import risk, dataset, distributed
from net import networks, utils as net_utils
from net.masking_generator import CubeMaskGenerator

torch.set_num_threads(2)
torch.manual_seed(7)
np.random.seed(7)
results = {}


def source_nodes(relative, names, namespace):
    path = args.root / relative
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    nodes = []
    for node in tree.body:
        name = getattr(node, "name", "")
        if isinstance(node, ast.Assign):
            name = getattr(node.targets[0], "id", "")
        if name in names:
            nodes.append(node)
    assert len(nodes) == len(names), (relative, names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def record(name, fn):
    try:
        results[name] = fn()
    except Exception as exc:
        results[name] = {"exception": type(exc).__name__, "message": str(exc)}


model_ns = vars(net_utils).copy()
model_ns.update(np=np, torch=torch, nn=nn, F=F, copy=copy,
                networks=networks, CubeMaskGenerator=CubeMaskGenerator)
source_nodes("net/models.py",
             ["Intensity", "MBR", "RewardEMA", "_init_risk_head_bias",
              "WorldModel", "ImagBehavior"], model_ns)

config = yaml.safe_load((args.root / "configs.yaml").read_text(encoding="utf-8"))["defaults"]
for key, value in config.items():
    if isinstance(value, str) and "e" in value.lower():
        try:
            config[key] = float(value)
        except ValueError:
            pass
risk.configure(config["risk_horizon"], config["risk_dist_cap"], config["risk_ttc_safe"])


def risk_checks():
    rng = np.random.RandomState(7)
    for _ in range(200):
        crash = rng.rand(80) < .05
        got = risk.time_to_collision(crash)
        want = [min([50] + [j - i for j in range(i, len(crash)) if crash[j]])
                for i in range(len(crash))]
        np.testing.assert_allclose(got, want)
    values = [0., .5, 1., 1.5, 2., 99.]
    distances = risk.hazard_distance(values)
    ep = {"reward": [0.] * 5, "collision": [0.] * 5, "min_ttc": [99.] * 5,
          "is_first": [True, False, False, False, False],
          "is_last": [False] * 5, "is_terminal": [False] * 5}
    risk.annotate_episode(ep)
    before = ep["risk"].copy().tolist()
    valid_before = np.asarray(ep.get("risk_valid", [])).tolist()
    for key, val in {"reward": -100., "collision": 1., "min_ttc": 99.,
                     "is_first": False, "is_last": True, "is_terminal": True}.items():
        ep[key].append(val)
    risk.annotate_episode(ep)
    return {"random_collision_cases": 200, "ttc": values,
            "risk": distances.tolist(), "score": risk.score_from_distance(distances).tolist(),
            "open_prefix_labels": before, "open_prefix_valid": valid_before,
            "after_collision_labels": ep["risk"].tolist()}


def prior_checks():
    head = networks.MLP(8, (255,), 2, 16, device="cpu",
                        dist="symlog_disc", outscale=0.0)
    model_ns["_init_risk_head_bias"](head, 50)
    pred = head(torch.zeros(2, 4, 8))
    return {"initial_distance": pred.mean().detach().flatten().tolist(),
            "loss_by_target": {str(d): float(-pred.log_prob(torch.full((2, 4), d)).mean().detach())
                               for d in [0., 1., 5., 15., 50.]},
            "negative_bucket_fraction": float((pred.buckets < 0).float().mean()),
            "risk_shape": list(pred.log_prob(torch.zeros(2, 4)).shape)}


def mask_checks():
    mask = CubeMaskGenerator(config["size"][0] // config["patch_size"],
                             config["size"][0], config["batch_length"],
                             config["block_size"], config["mask_ratio"])()
    return {"shape": list(mask.shape), "expected_time": config["batch_length"]}


def sampler_checks():
    ep = {"reward": [0.] * 8, "collision": [0.] * 8, "min_ttc": [99.] * 8,
          "is_first": [True] + [False] * 7, "is_last": [False] * 8,
          "is_terminal": [False] * 8}
    try:
        batch = next(dataset.sample_episodes({"open": ep}, 4))
        open_result = {"sampled_open_episode": True, "risk": batch["risk"].tolist()}
    except (ValueError, RuntimeError) as exc:
        open_result = {"sampled_open_episode": False, "message": str(exc)}
    arr_ep = {k: np.asarray(v).copy() for k, v in ep.items()
              if k in ["reward", "collision", "min_ttc", "is_first", "is_last", "is_terminal"]}
    arr_ep["is_last"][-1] = True
    old_first = arr_ep["is_first"].copy()
    next(dataset.sample_episodes({"done": arr_ep}, 4, seed=2))
    return {**open_result, "mutates_replay_is_first": bool(
        np.any(arr_ep["is_first"] != old_first))}


def sparse_sampling_check():
    eps = {}
    for n in range(100):
        ep = {"reward": np.zeros(501), "collision": np.zeros(501),
              "min_ttc": np.full(501, 99.), "is_first": np.zeros(501, bool),
              "is_last": np.zeros(501, bool), "is_terminal": np.zeros(501, bool)}
        ep["is_first"][0] = ep["is_last"][-1] = ep["is_terminal"][-1] = True
        if n == 0:
            ep["collision"][-1] = 1.
        eps[str(n)] = ep
    counts = {}
    fractions = [0., .25] if "risk_event_fraction" in inspect.signature(
        dataset.sample_episodes).parameters else [0.]
    for fraction in fractions:
        kwargs = {"risk_event_fraction": fraction} if len(fractions) == 2 else {}
        sampler = dataset.sample_episodes(eps, 64, seed=12, **kwargs)
        hits = 0
        for _ in range(1000):
            sample = next(sampler)
            hits += bool(np.any(risk.score_from_distance(sample["risk"]) >= .4))
        counts[str(fraction)] = hits
    return {"synthetic_episodes": 100, "crash_episodes": 1, "windows": 1000,
            "danger_windows_by_mixture": counts}


def censor_and_config_check():
    ep = {"reward": np.zeros(80), "collision": np.zeros(80), "min_ttc": np.full(80, 99.),
          "is_terminal": np.zeros(80, bool), "is_last": np.r_[np.zeros(79, bool), True]}
    risk.annotate_episode(ep)
    valid = ep.get("risk_valid", [])
    no_crash_valid = int(np.sum(valid))
    ep["min_ttc"][10] = 1.
    # New episode, to exercise configuration changes separately from in-place edits.
    ep = {k: v for k, v in ep.items() if not k.startswith("risk")}
    risk.annotate_episode(ep)
    before = float(ep["risk"][10])
    risk.configure(15, 50, 3.)
    risk.annotate_episode(ep)
    after = float(ep["risk"][10])
    risk.configure(config["risk_horizon"], config["risk_dist_cap"], config["risk_ttc_safe"])
    return {"timeout_episode_length": 80, "valid_no_crash_frames": no_crash_valid,
            "ttc_1s_target_before_safe_2s": before, "after_safe_3s": after,
            "negative_distance_score": float(risk.score_from_distance(-1.))}


class Vec:
    def __init__(self, x=0., y=0., z=0.):
        self.x, self.y, self.z = x, y, z

    def __sub__(self, other):
        return Vec(self.x - other.x, self.y - other.y, self.z - other.z)

    def distance(self, other):
        return math.sqrt((self.x-other.x)**2 + (self.y-other.y)**2 + (self.z-other.z)**2)


class Rot:
    def __init__(self, yaw=0.):
        self.yaw = yaw

    def get_forward_vector(self):
        return Vec(math.cos(math.radians(self.yaw)), math.sin(math.radians(self.yaw)))


class Vehicle:
    def __init__(self):
        self.speed = 0.
        self.transform = NS(location=Vec(), rotation=Rot())
        self.bounding_box = NS(extent=Vec(2.3, 1., 1.))

    def get_transform(self):
        return self.transform

    def get_velocity(self):
        return Vec(self.speed)

    def get_control(self):
        return NS(throttle=0., brake=0., steer=0.)

    def get_location(self):
        return self.transform.location


empty_obs = {"binary_mask": np.zeros(0), "location": np.zeros((0, 3)),
             "rotation": np.zeros((0, 3)), "extent": np.zeros((0, 3)),
             "absolute_velocity": np.zeros((0, 3))}


class OM:
    def __init__(self, *args, **kwargs):
        pass

    def attach_ego_vehicle(self, ego):
        pass

    def get_observation(self):
        return empty_obs


light = NS(num_tl=0, get_light_state=lambda *a, **kw: (None, None, None))
hazard_ns = source_nodes("envs/carla_gym/utils/hazard_actor.py",
                        ["is_within_distance_ahead", "lbc_hazard_vehicle",
                         "lbc_hazard_walker"], {"np": np})
fps_ns = source_nodes("envs/carla_gym/utils/constants.py", ["CARLA_FPS"], {})
env_ns = dict(np=np, deque=deque, TaskVehicle=object, OmVehicle=OM, OmPedestrian=OM,
              CARLA_FPS=fps_ns["CARLA_FPS"], TrafficLightHandler=light,
              carla=NS(TrafficLightState=NS(Red=0, Yellow=1, Green=2)),
              trans_utils=NS(cast_angle=lambda x: (x + 180) % 360 - 180))
env_ns.update({k: hazard_ns[k] for k in ["lbc_hazard_vehicle", "lbc_hazard_walker"]})
source_nodes("envs/carla_gym/core/task_actor/ego_vehicle/reward/valeo_action.py",
             ["DEFAULT_WEIGHTS", "ValeoAction"], env_ns)
source_nodes("envs/carla_gym/core/task_actor/ego_vehicle/terminal/valeo.py",
             ["Valeo"], env_ns)
wrapper_tree = ast.parse((args.root / "envs/gym_carla_rlbirdview.py").read_text(encoding="utf-8"))
wrapper_class = next(n for n in wrapper_tree.body if isinstance(n, ast.ClassDef)
                     and n.name == "RlBirdviewWrapper")
update_obs = copy.deepcopy(next(n for n in wrapper_class.body
                              if isinstance(n, ast.FunctionDef) and n.name == "update_obs"))
update_obs.decorator_list = []
exec(compile(ast.Module(body=[update_obs], type_ignores=[]), "<update_obs>", "exec"), env_ns)


def make_ego():
    vehicle = Vehicle()
    info = dict(collision=None, blocked=None, route_deviation=None, run_red_light=None,
                run_stop_sign=None, outside_route_lane=None,
                route_completion=dict(is_route_completed=False,
                                      route_completed_in_m=0., route_length_in_m=100.))
    return NS(vehicle=vehicle, info_criteria=info, route_plan=[],
              criteria_stop=NS(_target_stop_sign=None, _stop_completed=False),
              get_route_transform=lambda: NS(location=Vec(), rotation=Rot()))


def reward_case(speed, safe_speed, red=False):
    ego = make_ego()
    ego.vehicle.speed = speed
    if red:
        ego.info_criteria["run_red_light"] = {"id": 1}
    rw = env_ns["ValeoAction"](ego)
    rw._safe_speed = lambda *a: (safe_speed, {k: safe_speed for k in
                                            ["v_curve", "v_lead", "v_light", "v_stop"]})
    rw._last_ev_loc = np.array([-speed / env_ns['CARLA_FPS'], 0.])
    rw._last_speed = speed
    rw._last_accel = 0.
    total, debug = rw.get(0.)
    decomposition = sum(v for k, v in debug.items() if k.startswith("reward_"))
    assert abs(total - decomposition) < 1e-6
    return {"total": total, "terms": {k: v for k, v in debug.items()
                                    if k.startswith("reward_") and v}}


def terminal_case(collision=False, success=False, timeout=False):
    ego = make_ego()
    ego.vehicle.speed = 7.6
    if collision:
        ego.info_criteria["collision"] = {"collision_type": 1}
    ego.info_criteria["route_completion"]["is_route_completed"] = success
    terminal = env_ns["Valeo"](ego, is_timeout=True)
    done, timed_out, rew, debug = terminal.get(
        {"step": 501 if timeout else 1, "relative_simulation_time": 20.04 if timeout else .04})
    obs = env_ns["update_obs"]({}, False, done,
                              {"timeout": timed_out, "terminal_debug": debug}, rew)
    return {"done": bool(done), "timeout": bool(timed_out), "reward": rew,
            "success": debug["success"], "outcome": debug["outcome"],
            "is_terminal": obs["is_terminal"], "cont_target": 1 - obs["is_terminal"]}


def vehicle_shape_check():
    def local_vectors(actors, transform):
        return ([[a.get_location().x, 0., 0.] for a in actors],
                [[0., 0., 0.] for a in actors], [[0., 0., 0.] for a in actors])
    ns = {"np": np, "ObsManagerBase": object,
          "trans_utils": NS(get_loc_rot_vel_in_ev=local_vectors)}
    source_nodes("envs/carla_gym/core/obs_manager/object_finder/vehicle.py", ["ObsManager"], ns)
    om = ns["ObsManager"].__new__(ns["ObsManager"])
    om._max_detection_number = 10
    om._distance_threshold = 25.
    ego = Vehicle()
    ego.id = 0
    actors = []
    for i in range(20):
        actor = Vehicle()
        actor.id = i + 1
        actor.transform.location.x = i + 1
        actors.append(actor)
    om._parent_actor = NS(vehicle=ego)
    om._world = NS(get_actors=lambda: NS(filter=lambda _: actors),
                   get_snapshot=lambda: NS(frame=1))
    om._map = NS(get_waypoint=lambda _: NS(road_id=1, lane_id=1))
    obs = om.get_observation()
    return {"field_lengths": {key: len(value) for key, value in obs.items() if key != "frame"},
            "nearby_actors": len(actors)}


def simsr_checks():
    wm = model_ns["WorldModel"].__new__(model_ns["WorldModel"])
    nn.Module.__init__(wm)
    wm._config = NS(task="carla", simsr_discount=.99)
    features = F.normalize(torch.randn(1, 3, 8), dim=-1).requires_grad_()
    values = []
    for rewards in [[0., 0., 0.], [0., 0., -100.], [0., -100., 0.]]:
        data = {"reward": torch.tensor([rewards]), "is_first": torch.tensor([[1., 0., 0.]]),
                "is_terminal": torch.tensor([[0., 0., 1.]])}
        values.append(float(wm.update_SimSR(features, features.detach(),
                                          features, features.detach(), data).detach()))
    reset_data = {"reward": torch.tensor([[0., -100., 0.]]),
                  "is_first": torch.tensor([[1., 0., 1.]]),
                  "is_terminal": torch.tensor([[0., 1., 0.]])}
    reset_loss = wm.update_SimSR(features, features.detach(), features, features.detach(), reset_data)
    return {"loss_zero_reward": values[0], "loss_last_step_collision": values[1],
            "loss_middle_step_collision": values[2], "cosine_distance_upper_bound": 2.,
            "loss_excluding_reset_transition": float(reset_loss.detach())}


def small_model_check():
    cfg = copy.deepcopy(config)
    cfg.update(device="cpu", size=[32, 32], batch_size=2, batch_length=8, units=16,
               dyn_stoch=4, dyn_discrete=4, dyn_deter=16, dyn_hidden=16,
               dyn_cont_stoch_size=8, num_actions=2, nomlr=False, nosimsr=False,
               mbr_scale=1., simsr_scale=1., simsr_discount=.99,
               dynamics_tau=.05, encoder_tau=.05, patch_size=8, block_size=4)
    cfg["encoder"]["cnn_depth"] = 4
    wm = model_ns["WorldModel"](NS(spaces={"image": NS(shape=(32, 32, 3))}),
                               None, 0, NS(**cfg))
    wm.requires_grad_(False)
    data = dict(image=np.zeros((2, 8, 32, 32, 3), np.uint8),
                action=np.zeros((2, 8, 2), np.float32),
                reward=np.zeros((2, 8), np.float32),
                is_first=np.array([[1] + [0] * 7] * 2, np.float32),
                is_terminal=np.zeros((2, 8), np.float32),
                risk=np.full((2, 8), 50., np.float32))
    post, _, metrics = wm._train(data)
    before = wm.heads["risk"].mean_layer.weight.detach().clone()
    data["risk"][:, 3:5] = 0.
    data["risk_valid"] = np.ones((2, 8), np.float32)
    post, _, metrics = wm._train(data)
    model_metrics = dict(metrics)
    data["risk_valid"].fill(0.)
    _, _, censored_metrics = wm._train(data)
    behavior = model_ns["ImagBehavior"](NS(**cfg), wm)
    behavior.requires_grad_(False)
    _, _, _, _, behavior_metrics = behavior._train(
        post, lambda feat, state, act: wm.heads["reward"](feat).mode())
    return {"finite_model_metrics": bool(all(np.isfinite(v).all() for v in model_metrics.values())),
            "risk_weights_changed": bool((wm.heads["risk"].mean_layer.weight.detach() != before).any()),
            "risk_loss": float(model_metrics["risk_loss"]),
            "all_censored_risk_loss": float(censored_metrics["risk_loss"]),
            "finite_actor_value_metrics": bool(all(np.isfinite(v).all() for v in behavior_metrics.values())),
            "model_metrics": {k: float(v) for k, v in model_metrics.items() if k.endswith("_loss")}}


record("risk_labels", risk_checks)
record("risk_initialization", prior_checks)
record("mask_shape", mask_checks)
record("sampler", sampler_checks)
record("sparse_sampling", sparse_sampling_check)
record("censor_and_config", censor_and_config_check)
cruise_speed = env_ns["DEFAULT_WEIGHTS"]["v_max"]
record("reward_cruise", lambda: reward_case(cruise_speed, cruise_speed))
record("reward_wait_required", lambda: reward_case(0., 0.))
record("reward_ignore_stop", lambda: reward_case(7.6, 0.))
record("reward_red_crossing", lambda: reward_case(7.6, 0., red=True))
record("timeout", lambda: terminal_case(timeout=True))
record("collision_at_timeout", lambda: terminal_case(collision=True, timeout=True))
record("collision_at_completion", lambda: terminal_case(collision=True, success=True))
record("vehicle_shapes", vehicle_shape_check)
record("simsr", simsr_checks)
record("small_model", small_model_check)
results["context"] = {"root": str(args.root), "torch": torch.__version__,
                      "numpy": np.__version__, "CARLA": "not launched",
                      "method": "Execute original source; CARLA interfaces replaced by fixtures; small CPU model."}
checks = {}
if args.verify:
    checks["no_probe_exceptions"] = all("exception" not in val for val in results.values())
    checks["collision_distance_reference"] = results["risk_labels"].get("random_collision_cases") == 200
    checks["complete_episodes_only"] = not results["sampler"].get("sampled_open_episode", True)
    checks["replay_is_first_not_mutated"] = not results["sampler"].get("mutates_replay_is_first", True)
    checks["timeout_bootstrap"] = results["timeout"].get("cont_target") == 1
    checks["timeout_not_success"] = results["timeout"].get("success") is False
    checks["failure_beats_timeout"] = (
        results["collision_at_timeout"].get("cont_target") == 0
        and results["collision_at_timeout"].get("success") is False)
    checks["failure_beats_success_bonus"] = (
        results["collision_at_completion"].get("reward", 1.) < 0
        and results["collision_at_completion"].get("success") is False)
    checks["unsafe_progress_not_profitable"] = results["reward_ignore_stop"].get("total", 1.) < 0
    checks["required_wait_neutral"] = results["reward_wait_required"].get("total") == 0
    checks["cruise_preserved"] = abs(results["reward_cruise"].get("total", 0.) - 1.55) < 1e-6
    checks["censored_tail"] = results["censor_and_config"].get("valid_no_crash_frames") == 30
    checks["config_invalidates_labels"] = results["censor_and_config"].get("after_safe_3s", 50.) < 5.
    checks["score_bounded"] = results["censor_and_config"].get("negative_distance_score") == 1.
    checks["sparse_events_sampled"] = results["sparse_sampling"].get(
        "danger_windows_by_mixture", {}).get("0.25", 0) >= 200
    checks["censored_loss_zero"] = results["small_model"].get("all_censored_risk_loss", 1.) == 0
    checks["simsr_reset_excluded"] = abs(results["simsr"].get("loss_excluding_reset_transition", 1.)) < 1e-6
    checks["vehicle_observation_shapes"] = set(
        results["vehicle_shapes"].get("field_lengths", {}).values()) == {10}
    checks["world_model_update"] = (
        results["small_model"].get("finite_model_metrics") is True
        and results["small_model"].get("risk_weights_changed") is True)
    checks["actor_critic_update"] = results["small_model"].get("finite_actor_value_metrics") is True
    results["checks"] = checks
args.out.parent.mkdir(parents=True, exist_ok=True)
args.out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(results, indent=2, ensure_ascii=False))
if args.verify and not all(checks.values()):
    raise SystemExit("FAILED: " + ", ".join(k for k, ok in checks.items() if not ok))
