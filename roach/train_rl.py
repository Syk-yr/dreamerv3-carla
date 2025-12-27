import gym
from pathlib import Path
import wandb
import hydra
from omegaconf import DictConfig, OmegaConf
import logging
import sys
import os
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.callbacks import CallbackList
from agents.rl_birdview.utils.wandb_callback import WandbCallback
os.environ["WANDB_API_KEY"] = "f22885acdf8b4743bc02c9c6a2eb1e1ea8c19e0d" 
# # 添加 envs 目录到 Python 路径，以便导入 carla_gym
# project_root = Path(__file__).resolve().parent.parent
# envs_path = project_root / 'envs'
# if str(envs_path) not in sys.path:
#     sys.path.insert(0, str(envs_path))
from envs.gym_carla_rlbirdview import create_env
from roach.carla_gym.utils import config_utils
from roach.utils import server_utils

log = logging.getLogger(__name__)


@hydra.main(config_path='/home/syk/workspace/dreamerv3-torch/configs', config_name='train_rl')
def main(cfg: DictConfig):
    # prepare agent
    agent_name = cfg.actors[cfg.ev_id].agent
    last_checkpoint_path = Path(hydra.utils.get_original_cwd()) / 'outputs' / 'checkpoint.txt'
    if last_checkpoint_path.exists():
        with open(last_checkpoint_path, 'r') as f:
            cfg.agent[agent_name].wb_run_path = f.read()

    OmegaConf.save(config=cfg.agent[agent_name], f='config_agent.yaml')

    # single agent
    AgentClass = config_utils.load_entry_point(cfg.agent[agent_name].entry_point)
    agent = AgentClass('config_agent.yaml')

    # obs_configs = {cfg.ev_id: OmegaConf.to_container(cfg_agent.obs_configs)}
    # reward_configs = {cfg.ev_id: OmegaConf.to_container(cfg.actors[cfg.ev_id].reward)}
    # terminal_configs = {cfg.ev_id: OmegaConf.to_container(cfg.actors[cfg.ev_id].terminal)}

    # # env wrapper
    # EnvWrapper = config_utils.load_entry_point(cfg_agent.env_wrapper.entry_point)
    # wrapper_kargs = cfg_agent.env_wrapper.kwargs

    # config_utils.check_h5_maps(cfg.train_envs, obs_configs, cfg.carla_sh_path)

    # def env_maker(config):
    #     log.info(f'making port {config["port"]}')
    #     env = gym.make(config['env_id'], obs_configs=obs_configs, reward_configs=reward_configs,
    #                    terminal_configs=terminal_configs, host='localhost', port=config['port'],
    #                    seed=cfg.seed, no_rendering=True, **config['env_configs'])
    #     env = EnvWrapper(env, **wrapper_kargs)
    #     return env

    # if cfg.dummy or len(server_manager.env_configs) == 1:
    #     env = DummyVecEnv([lambda config=config: env_maker(config) for config in server_manager.env_configs])
    # else:
    #     env = SubprocVecEnv([lambda config=config: env_maker(config) for config in server_manager.env_configs])


    env = create_env(cfg, if_dummy=True)
    # wandb init
    wb_callback = WandbCallback(cfg, env)
    callback = CallbackList([wb_callback])

    # save wandb run path to file such that bash file can find it
    with open(last_checkpoint_path, 'w') as f:
        f.write(wandb.run.path)

    agent.learn(env, total_timesteps=int(cfg.total_timesteps), callback=callback, seed=cfg.seed)



if __name__ == '__main__':
    main()
    log.info("train_rl.py DONE!")
