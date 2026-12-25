"""Compose the existing HR Hydra stack without changing its working directory."""
import argparse
import math
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]


def settings(argv=None):
    parser = argparse.ArgumentParser(description="Fine-tune a planner in HR. Also accepts key=value overrides.")
    parser.add_argument("args", nargs="*", metavar="[train|eval|baseline|check] [key=value ...]")
    parser.add_argument("--steps", type=int, help="total training cycles")
    parser.add_argument("--episodes", type=int, help="evaluation episodes, 0 for the whole catalog")
    parser.add_argument("--logdir", help="dedicated experiment directory")
    parser.add_argument("--configs", choices=["b2d"], help="HR Bench2Drive (default)")
    args = parser.parse_intermixed_args(argv)
    pairs = [x for x in args.args if "=" in x]
    modes = [x for x in args.args if "=" not in x]
    command = modes[0] if modes else "train"
    if len(modes) > 1 or command not in ("train", "eval", "baseline", "check"):
        parser.error("expected train, eval, baseline or check and key=value overrides")
    evaluation = command in ("eval", "baseline")
    if any(x.split("=")[0].lstrip("+~") in ("train_envs", "agent") for x in pairs):
        parser.error("Use planner=... and towns=[...]. Evaluation always uses the HR v2_eval split.")
    planner = next((x.split("=", 1)[1] for x in pairs if x.startswith("planner=")), None)
    if planner:
        pairs.append(f"agent={planner}")
    pairs.append("train_envs=v2_eval" if evaluation else "train_envs=v2_multitown")
    with initialize_config_dir(config_dir=str(ROOT / "configs"), version_base="1.1"):
        cfg = compose(config_name="train_discorl", overrides=pairs)
    for name in ("steps", "episodes", "logdir"):
        if getattr(args, name) is not None:
            cfg[name] = getattr(args, name)
    # Resolve only the private copy. No writes to HR's configs or outputs.
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=True))
    if cfg.sampler not in ("balanced", "uniform"):
        raise ValueError("sampler must be balanced or uniform")
    if cfg.traffic not in ("standard", "dense", "mixed") or (evaluation and cfg.traffic == "mixed"):
        raise ValueError("Use standard or dense traffic. mixed is available during training.")
    if cfg.route_split not in ("road", "id"):
        raise ValueError("route_split must be road or id")
    if cfg.controller not in ("hr", "b2d"):
        raise ValueError("controller must be hr or b2d")
    if cfg.mode not in ("meta", "frozen", "ac"):
        raise ValueError("mode must be meta, frozen or ac")
    if cfg.rule_from is not None:
        if cfg.mode == "ac":
            raise ValueError("Actor-critic does not use learned rule targets")
        cfg.rule_from = str(Path(cfg.rule_from).expanduser().resolve(strict=True))
    if cfg.planner not in cfg.agent or cfg.actors[cfg.ev_id].agent != cfg.planner:
        raise ValueError("Planner configuration and HR actor disagree")
    cfg.agent = {cfg.planner: cfg.agent[cfg.planner]}
    if cfg.no_rendering or cfg.kill_running:
        raise ValueError("The RGB planner requires rendering and exclusive ownership of its server")
    cfg.actors[cfg.ev_id].terminal.kwargs.eval_mode = evaluation
    if type(cfg.episodes) is not int or cfg.episodes < 0 or not 1024 <= cfg.port <= 59535:
        raise ValueError("Invalid episode count or CARLA port")
    if type(cfg.seed) is not int or not 0 <= cfg.seed < 2**31:
        raise ValueError("seed must be an integer in [0, 2**31)")
    if not math.isfinite(cfg.xy_cost) or cfg.xy_cost < 0.:
        raise ValueError("xy_cost must be non-negative")
    for k in ("steps", "support_episodes", "town_cycles", "save_every"):
        if type(cfg[k]) is not int or cfg[k] < 1:
            raise ValueError(f"{k} must be a positive integer")
    for x in (cfg.temperature, cfg.reward_scale, cfg.head_lr, cfg.generator_lr, cfg.meta_lr,
              cfg.residual_cap, cfg.discount, *cfg.xy_std):
        if not math.isfinite(x) or x <= 0:
            raise ValueError("Learning rates, noise, reward, discount and policy scales must be positive")
    if cfg.discount > 1 or len(cfg.xy_std) != 2:
        raise ValueError("Expected 0 < discount <= 1 and two XY increment standard deviations")
    if evaluation:
        cfg.towns = [cfg.train_envs[0].env_configs.carla_map]
    catalog = {env.env_configs.carla_map: env for env in cfg.train_envs}
    if (not cfg.towns or len(set(cfg.towns)) != len(cfg.towns) or set(cfg.towns) - set(catalog)
            or ("Town13" in cfg.towns and not evaluation)):
        raise ValueError("Training towns must be a non-empty subset of [Town03,Town12,Town15]")
    selected = []
    for town in cfg.towns:
        env = catalog[town]
        # The inherited factory handles actor_boxes through a birdview observation;
        # these are privileged supervision, and not inputs to a driving planner.
        env.env_configs.pop("actor_boxes", None)
        env.env_configs.pop("warmup_steps", None)
        env.env_configs.pop("warmup_vehicles", None)
        env.gpu = [env.gpu[0]]
        route = (ROOT / env.env_configs.route_file).resolve(strict=True)
        expected = "eval.xml" if evaluation else f"multitown/{town}.xml"
        if route != (ROOT / "envs/carla_gym/envs/v2_routes" / expected).resolve():
            raise ValueError(f"Unexpected HR route split {route}")
        env.env_configs.route_file = str(route)
        selected.append(env)
    cfg.train_envs = selected
    return command, cfg
