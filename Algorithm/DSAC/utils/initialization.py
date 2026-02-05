import importlib
import os.path
import sys
from pathlib import Path
import gym
from wrapping_env import wrapping_env
import hydra
from envs.carla_gym.utils import config_utils
from omegaconf import DictConfig, OmegaConf
from Algorithm.DSAC.utils import server_utils
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
def create_env(cfg,port=2000):
    # if cfg.kill_running:
    #     server_utils.kill_carla()
    set_random_seed(cfg.seed, using_cuda=True)

    # start carla servers
    server_manager = server_utils.CarlaServerManager(cfg.carla_sh_path, port =port, configs=cfg.test_suites)
    server_manager.start()

    obs_configs = {cfg.ev_id: OmegaConf.to_container(cfg.obs_configs)}
    reward_configs = {cfg.ev_id: OmegaConf.to_container(cfg.actors[cfg.ev_id].reward)}
    terminal_configs = {cfg.ev_id: OmegaConf.to_container(cfg.actors[cfg.ev_id].terminal)}

    # env wrapper
    EnvWrapper = config_utils.load_entry_point(cfg.env_wrapper.entry_point)
    wrapper_kargs = cfg.env_wrapper.kwargs

    config_utils.check_h5_maps(cfg.test_suites, obs_configs, cfg.carla_sh_path)

    def env_maker(config):
        env = gym.make(config['env_id'], obs_configs=obs_configs, reward_configs=reward_configs,
                       terminal_configs=terminal_configs, host='localhost', port=config['port'],
                       seed=cfg.seed, no_rendering=False, **config['env_configs'])
        env = EnvWrapper(env, **wrapper_kargs)
        return env

    if cfg.dummy or len(server_manager.env_configs) == 1:
        env = DummyVecEnv([lambda config=config: env_maker(config) for config in server_manager.env_configs])
    else:
        env = SubprocVecEnv([lambda config=config: env_maker(config) for config in server_manager.env_configs])
    return env


def create_alg(**kwargs):
    alg_name = kwargs["algorithm"]
    alg_file_name = alg_name.lower()
    try:
        # Try importing from Algorithm.DSAC package first
        try:
            module = importlib.import_module(f"ADSAC.{alg_file_name}")
        except ModuleNotFoundError:
            # Fallback: try to add DSAC_v2 directory to path and import directly
            current_dir = os.path.dirname(os.path.abspath(__file__))
            dsac_v2_dir = os.path.join(current_dir, "..")
            dsac_v2_dir = os.path.abspath(dsac_v2_dir)
            if dsac_v2_dir not in sys.path:
                sys.path.insert(0, dsac_v2_dir)
            module = importlib.import_module(alg_file_name)
    except (ModuleNotFoundError, NotImplementedError) as e:
        raise NotImplementedError(f"This algorithm does not exist: {e}")

    if hasattr(module, alg_name):
        alg_cls = getattr(module, alg_name)
        alg = alg_cls(**kwargs)
    else:
        raise NotImplementedError("This algorithm is not properly defined")

    print("Create algorithm successfully!")
    return alg


def create_apprfunc(**kwargs):
    apprfunc_name = kwargs["apprfunc"]
    apprfunc_file_name = apprfunc_name.lower()
    try:
        file = importlib.import_module('Algorithm.DSAC.networks.' + apprfunc_file_name)
    except NotImplementedError:
        raise NotImplementedError("This apprfunc does not exist")

    # name = kwargs['name'].upper()

    name = formatter(kwargs["name"])
    # print(name)
    # print(kwargs)

    if hasattr(file, name):  #
        apprfunc_cls = getattr(file, name)
        apprfunc = apprfunc_cls(**kwargs)
    else:
        raise NotImplementedError("This apprfunc is not properly defined")

    # print("--Initialize appr func: " + name + "...")
    return apprfunc


def create_buffer(**kwargs):
    buffer_file_name = kwargs["buffer_name"].lower()
    try:
        module = importlib.import_module("Algorithm.DSAC.training." + buffer_file_name)
    except NotImplementedError:
        raise NotImplementedError("This buffer does not exist")

    buffer_name = formatter(buffer_file_name)

    if hasattr(module, buffer_name):  #
        buffer_cls = getattr(module, buffer_name)  #
        buffer = buffer_cls(**kwargs)
    else:
        raise NotImplementedError("This buffer is not properly defined")

    print("Create buffer successfully!")
    return buffer


def formatter(src: str, firstUpper: bool = True):
    arr = src.split("_")
    res = ""
    for i in arr:
        res = res + i[0].upper() + i[1:]

    if not firstUpper:
        res = res[0].lower() + res[1:]
    return res
