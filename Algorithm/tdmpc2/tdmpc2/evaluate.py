import os
os.environ['MUJOCO_GL'] = os.getenv("MUJOCO_GL", 'egl')
import warnings
warnings.filterwarnings('ignore')

import hydra
import imageio
import numpy as np
import torch
from termcolor import colored

from common.parser import parse_cfg
from common.seed import set_seed
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
# 获取项目根目录（假设是dreamerv3-carla）
project_root = os.path.abspath(os.path.join(current_dir, "../../.."))
sys.path.insert(0, project_root)
from envs.gym_carla_tdmpc import create_env
from tdmpc2 import TDMPC2

torch.backends.cudnn.benchmark = True


@hydra.main(config_path='/home/syk/workspace/dreamerv3-torch/configs', config_name='train_tdmpc2')
def evaluate(cfg: dict):
    """
    Script for evaluating a single-task / multi-task TD-MPC2 checkpoint.

    Most relevant args:
        `task`: task name (or mt30/mt80 for multi-task evaluation)
        `model_size`: model size, must be one of `[1, 5, 19, 48, 317]` (default: 5)
        `checkpoint`: path to model checkpoint to load
        `eval_episodes`: number of episodes to evaluate on per task (default: 10)
        `save_video`: whether to save a video of the evaluation (default: True)
        `seed`: random seed (default: 1)
    
    See config.yaml for a full list of args.
    """
    assert torch.cuda.is_available()
    assert cfg.eval_episodes > 0, 'Must evaluate at least 1 episode.'
    cfg = parse_cfg(cfg)
    set_seed(cfg.seed)
    print(colored(f'Task: {cfg.task}', 'blue', attrs=['bold']))
    print(colored(f'Model size: {cfg.get("model_size", "default")}', 'blue', attrs=['bold']))
    print(colored(f'Checkpoint: {cfg.checkpoint}', 'blue', attrs=['bold']))
    if not cfg.multitask and ('mt80' in cfg.checkpoint or 'mt30' in cfg.checkpoint):
        print(colored('Warning: single-task evaluation of multi-task models is not currently supported.', 'red', attrs=['bold']))
        print(colored('To evaluate a multi-task model, use task=mt80 or task=mt30.', 'red', attrs=['bold']))
    cfg.checkpoint = os.path.join(cfg.work_dir, cfg.get('checkpoint', 'models/final.pt'))
    # Make environment
    env = create_env(cfg)
    # cfg.mpc = False  # Disable MPC for evaluation

    # Load agent
    agent = TDMPC2(cfg)
    assert os.path.exists(cfg.checkpoint), f'Checkpoint {cfg.checkpoint} not found! Must be a valid filepath.'
    agent.load(cfg.checkpoint)
    
    # Evaluate
    if cfg.multitask:
        print(colored(f'Evaluating agent on {len(cfg.tasks)} tasks:', 'yellow', attrs=['bold']))
    else:
        print(colored(f'Evaluating agent on {cfg.task}:', 'yellow', attrs=['bold']))
    if cfg.save_video:
        video_dir = os.path.join(cfg.work_dir, 'videos')
        os.makedirs(video_dir, exist_ok=True)
    if cfg.save_episodes:
        episode_dir = os.path.join(cfg.work_dir, cfg.get('episode_dir', 'eval'))
        os.makedirs(episode_dir, exist_ok=True)
        print(colored(f'Saving episode data to: {episode_dir}', 'green', attrs=['bold']))
    scores = []
    tasks = cfg.tasks if cfg.multitask else [cfg.task]
    for task_idx, task in enumerate(tasks):
        if not cfg.multitask:
            task_idx = None
        ep_rewards, ep_successes = [], []
        for i in range(cfg.eval_episodes):
            image = []
            state = []
            actions = []
            rewards = []
            dones = []
            infos = []
            obs, done, ep_reward, t = env.reset(), False, 0, 0
            if cfg.save_video:
                frames = [env.render()]
            while not done:
                action = agent.act(obs.copy(), t0=t==0, task=task_idx,eval_mode=True)
                # obses.append({k: obs[k] for k in obs.keys()})
                image.append(obs['image'])
                state.append(obs['state'])
                action = action.cpu().numpy()
                obs, reward, done, info = env.step(action)
                ep_reward += reward
                t += 1
                actions.append(action)
                rewards.append(reward)
                dones.append(done)
                if done:
                    infos.append(info)
                if cfg.save_video:
                    frames.append(env.render())
            ep_rewards.append(ep_reward)
            ep_successes.append(info['success'])
            if cfg.save_episodes:
                episode_data = {
                    'image': image,
                    'state':state,
                    'actions': actions,
                    'rewards': rewards,
                    'dones': dones,
                    'infos': infos,  # Note: infos may contain non-array data
                    'episode_reward': ep_reward,
                    'success': ep_successes[-1]
                }
                filename = os.path.join(
                    episode_dir, f'episode_{i}.npz')
                np.savez_compressed(filename, **episode_data)
                print(colored(f'Saved episode data to: {filename}', 'cyan'))
            if cfg.save_video:
                imageio.mimsave(
                    os.path.join(video_dir, f'{task}-{i}.mp4'), frames, fps=15)
        ep_rewards = np.mean(ep_rewards)
        ep_successes = np.mean(ep_successes)
        if cfg.multitask:
            scores.append(ep_successes*100 if task.startswith('mw-') else ep_rewards/10)
        print(colored(f'  {task:<22}' \
            f'\tR: {ep_rewards:.01f}  ' \
            f'\tS: {ep_successes:.02f}', 'yellow'))
    if cfg.multitask:
        print(colored(f'Normalized score: {np.mean(scores):.02f}', 'yellow', attrs=['bold']))


if __name__ == '__main__':
    evaluate()
