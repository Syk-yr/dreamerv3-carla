import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.buffer import expend_dim,load_episode
import numpy as np
import matplotlib.pyplot as plt
import cv2

# episode = load_episode('/home/yukang.shi/workspace/dreamerv3-carla/outputs/20251112T225136-495b6bf5142b490a91cc41ea9315a756-501.npz')

# for i, image in enumerate(episode['image']):
#     cv2.imwrite(f'/home/syk/Project/dreamerv3-torch/pictures/image_collision/{i}.png', image[...,[2,1,0]])
# [cv2.imwrite(f'/home/yukang.shi/workspace/dreamerv3-carla/imgs/episode/recon_{i}.png', image[...,[2,1,0]].cpu().numpy()*255) for i, image in enumerate(recon[0])]

# action = episode['action']
# velocity = episode['obs_state'][:,9].reshape(-1,1)

# data = np.concatenate([action,velocity],axis=1)
# np.savetxt('/home/syk/Project/dreamerv3-torch/pictures/image_collision/action_vel.csv',data)

# print('----')


import argparse
import os
import pathlib
import sys

os.environ["MUJOCO_GL"] = "osmesa"

sys.path.append(str(pathlib.Path(__file__).parent))

from agent.dreamer_agent import Dreamer
from utils.tools import set_seed_everywhere,enable_deterministic_run, args_type
from envs.gym_carla import Carla
import torch
from ruamel.yaml import YAML
to_np = lambda x: x.detach().cpu().numpy()

def get_config():
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+")
    args, remaining = parser.parse_known_args()
    yaml = YAML(typ='safe', pure=True)
    configs = yaml.load(
        (pathlib.Path(sys.argv[0]).parent.parent / "configs_test.yaml").read_text()
    )

    def recursive_update(base, update):
        for key, value in update.items():
            if isinstance(value, dict) and key in base:
                recursive_update(base[key], value)
            else:
                base[key] = value

    name_list = ["defaults", *args.configs] if args.configs else ["defaults"]
    defaults = {}
    for name in name_list:
        recursive_update(defaults, configs[name])
    parser = argparse.ArgumentParser()
    for key, value in sorted(defaults.items(), key=lambda x: x[0]):
        arg_type = args_type(value)
        parser.add_argument(f"--{key}", type=arg_type, default=arg_type(value))
    config = parser.parse_args(remaining)
    return config

def main():
    config = get_config()
    set_seed_everywhere(config.seed)
    if config.deterministic_run:
        enable_deterministic_run()
    logdir = pathlib.Path(config.logdir).expanduser()
    config.evaldir = config.evaldir or logdir / "eval_eps"
    config.steps //= config.action_repeat
    config.eval_every //= config.action_repeat
    config.log_every //= config.action_repeat
    config.time_limit //= config.action_repeat

    acts = Carla.action_space()
    print("Action Space", acts)
    config.num_actions = acts.n if hasattr(acts, "n") else acts.shape[0]

    print("Simulate agent.")
    agent = Dreamer(
        Carla.observation_space,
        Carla.action_space,
        config,
        None,
        None,
    ).to(config.device)
    agent.requires_grad_(requires_grad=False)
    if (logdir / config.pt_name).exists():
        checkpoint = torch.load(logdir / config.pt_name)
        agent.load_state_dict(checkpoint["agent_state_dict"],strict=False)

    episode = load_episode('/home/syk/Project/dreamerv3-torch/train_data_2/colloision_horizion_lips_3/20251115T204600-e33270c3363b45699a0d005f910d0b57-501.npz')
    
    video_pred = agent._wm.video_pred(expend_dim(episode))

if __name__ == "__main__":
    
    main()
