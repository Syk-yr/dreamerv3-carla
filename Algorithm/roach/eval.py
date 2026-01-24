import gym
import json
from pathlib import Path
import wandb
import hydra
from omegaconf import DictConfig, OmegaConf
import logging
import os.path
import sys
import numpy as np
from gym.wrappers.monitoring.video_recorder import ImageEncoder
from stable_baselines3.common.vec_env.base_vec_env import tile_images
os.environ["WANDB_API_KEY"] = "f22885acdf8b4743bc02c9c6a2eb1e1ea8c19e0d" 
from envs.gym_carla_rlbirdview import create_env
from envs.carla_gym.utils import config_utils
# from agents.rl_birdview.utils.wandb_callback import WandbCallback

log = logging.getLogger(__name__)


def convert_numpy_types(obj):
    """递归地将 NumPy 类型转换为 Python 原生类型，以便 JSON 序列化"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj


def run_single(run_name, env, agents_dict, agents_log_dir, log_video, max_step=None):
    list_render = []
    ep_stat_dict = {}
    ep_event_dict = {}
    log_video =False
    for actor_id, agent in agents_dict.items():
        log_dir = agents_log_dir / actor_id
        log_dir.mkdir(parents=True, exist_ok=True)
        agent.reset(log_dir / f'{run_name}.log')

    log.info(f'Start Benchmarking {run_name}.')
    obs = env.reset()
    # timestamp = env.timestamp
    timestamp = 1
    actions = []
    obs_keys = obs.keys() 
    traj_obs = {k: [] for k in obs_keys}
    traj_actions = []
    traj_rewards = []
    traj_dones = []
    traj_infos = []

    done = False
    while not done:
        for actor_id, agent in agents_dict.items():
            action = agent.run_step(obs, timestamp)
        for k in obs_keys:
            traj_obs[k].append(obs[k])
        obs, reward, done, info = env.step(action)
        actions.append(action[0])
        traj_actions.append(action[0])
        traj_rewards.append(reward[0])
        traj_dones.append(done[0]) # 存字典
        traj_infos.append(info) # 存字典

        render_imgs = []
        for actor_id, agent in agents_dict.items():
            if log_video:
                render_imgs.append(agent.render(info[actor_id]['reward_debug'], info[actor_id]['terminal_debug']))
            if done and (actor_id not in ep_stat_dict):
                ep_stat_dict[actor_id] = info[0]['episode_stat']
                actions = np.array(actions)
                ep_stat_dict[actor_id].update({'actions_mean':list(actions.mean(axis=0))})
                ep_stat_dict[actor_id].update({'actions_std':list(actions.std(axis=0))})
                ep_event_dict[actor_id] = info[0]['episode_event']

        if len(list_render) > 15000:
            del list_render[0]
        if log_video:
            list_render.append(tile_images(render_imgs))

        timestamp += 1 # env.timestamp
        if max_step and timestamp['step'] > max_step:
            break
    
    for k in obs_keys:
        traj_obs[k].append(obs[k])
    
    # === 修改 6: 整理数据并保存为 .npz ===
    save_dict = {}

    # 1. 处理 Obs: 加上前缀，例如 obs_image, obs_state
    for k in obs_keys:
        # np.stack 会把 list of arrays 堆叠成一个新的维度 (T, ...)
        save_dict[f'obs_{k}'] = np.stack(traj_obs[k], axis=0)

    # 2. 处理 Action 和 Reward
    save_dict['actions'] = np.array(traj_actions)
    save_dict['rewards'] = np.array(traj_rewards) # 这里的结构取决于 reward 是 scalar 还是 dict
    save_dict['dones'] = np.array(traj_dones) 

    # 3. 处理 Done 和 Info (复杂结构用 object)
    # 即使 done 是 dict，np.array(list_of_dicts) 也会正常工作，但在读取时要注意
    save_dict['infos'] = np.array(traj_infos, dtype=object)

    # 4. 保存
    save_path = Path('/home/syk/workspace/dreamerv3-torch/roach/output/eval') / f'{run_name}.npz'
    # 使用 **save_dict 解包参数
    np.savez_compressed(save_path, **save_dict)
    
    log.info(f'Saved episode data to {save_path}')
    # ========================================
    return list_render, ep_stat_dict, ep_event_dict, timestamp


@hydra.main(config_path='/home/syk/workspace/dreamerv3-torch/configs', config_name='eval_rl')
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
    env = create_env(cfg, if_dummy=True)
    suite_name = "roundabout"
    # make directories
    diags_dir = Path('diagnostics') / suite_name
    agents_log_dir = Path('agents_log') / suite_name
    video_dir = Path('videos') / suite_name
    diags_dir.mkdir(parents=True, exist_ok=True)
    agents_log_dir.mkdir(parents=True, exist_ok=True)
    video_dir.mkdir(parents=True, exist_ok=True)
    agents_dict ={cfg.ev_id: agent}
    ep_stat_buffer = {}
    ep_state_buffer_json = f'{hydra.utils.get_original_cwd()}/outputs/ep_stat_buffer_0.json'
    for actor_id in agents_dict.keys():
        ep_stat_buffer[actor_id] = []

    # loop through each route
    for task_idx in range(500):
        # env.set_task_idx(task_idx)
        run_name = f"{task_idx}"

        list_render, ep_stat_dict, ep_event_dict, timestamp = run_single(
            run_name, env, agents_dict, agents_log_dir, cfg.log_video)


        # dump events
        diags_json_path = (diags_dir / f'{task_idx:03}.json').as_posix()
        with open(diags_json_path, 'w') as fd:
            json.dump(ep_event_dict, fd, indent=4, sort_keys=False)

        # save statistics
        for actor_id, ep_stat in ep_stat_dict.items():
            ep_stat_buffer[actor_id].append(ep_stat)
            log_dict = {}
            for k, v in ep_stat.items():
                k_actor = f'{actor_id}/{k}'
                log_dict[k_actor] = v
            # wandb.log(log_dict, step=task_idx)

        with open(ep_state_buffer_json, 'w') as fd:
            # 转换 NumPy 类型为 Python 原生类型以便 JSON 序列化
            ep_stat_buffer_serializable = convert_numpy_types(ep_stat_buffer)
            json.dump(ep_stat_buffer_serializable, fd, indent=4, sort_keys=True)
        # clean up
        list_render.clear()
        ep_stat_dict = None
        ep_event_dict = None

    # close env
    env.close()
    env = None

    # log after suite is completed
    table_data = []
    ep_stat_keys = None
    for actor_id, list_ep_stat in json.load(open(ep_state_buffer_json, 'r')).items():
        # avg_ep_stat = WandbCallback.get_avg_ep_stat(list_ep_stat)
        data = [suite_name, actor_id, str(len(list_ep_stat))]
        if ep_stat_keys is None:
            ep_stat_keys = list(avg_ep_stat.keys())
        data += [f'{avg_ep_stat[k]:.4f}' for k in ep_stat_keys]
        table_data.append(data)

    table_columns = ['Suite', 'actor_id', 'n_episode'] + ep_stat_keys
    # wandb.log({'table/summary': wandb.Table(data=table_data, columns=table_columns)})

    with open(last_checkpoint_path, 'w') as f:
        f.write(f'{env_idx+1}')

    log.info(f"Finished Benchmarking env_idx {env_idx}, suite_name: {suite_name}")
    if env_idx+1 == len(cfg.test_suites):
        log.info(f"Finished, {env_idx+1}/{len(cfg.test_suites)}")
        return
    else:
        log.info(f"Not finished, {env_idx+1}/{len(cfg.test_suites)}")
        sys.exit(1)


if __name__ == '__main__':
    main()
    log.info("data_collect.py DONE!")
