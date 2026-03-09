import os
import sys

if sys.platform != "darwin":
    os.environ["MUJOCO_GL"] = "osmesa"
    os.environ["PYOPENGL_PLATFORM"] = "osmesa"
    os.environ["HYDRA_FULL_ERROR"]="1"
os.environ["LAZY_LEGACY_OP"] = "0"
import warnings

warnings.filterwarnings("ignore")
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["WANDB_MODE"] = "offline"

import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

import hydra
from termcolor import colored

from Algorithm.BOOM_MBRL.boom.common.parser import parse_cfg
from Algorithm.BOOM_MBRL.boom.common.seed import set_seed
from Algorithm.BOOM_MBRL.boom.common.buffer import Buffer
from envs.gym_carla_rlbirdview import create_env
from Algorithm.BOOM_MBRL.boom.boom_alg import BOOM
from Algorithm.BOOM_MBRL.boom.trainer.online_trainer import OnlineTrainer
from Algorithm.BOOM_MBRL.boom.common.logger import Logger

torch.backends.cudnn.benchmark = True
import os

@hydra.main(config_path='/home/syk/workspace/dreamerv3-torch/configs', config_name='train_boom.yaml')
def test(cfg: dict):
    """
    Script for training BOOM agents.
    """
    assert cfg.steps > 0, "Must train for at least 1 step."
    cfg = parse_cfg(cfg)
    set_seed(cfg.seed)
    print(colored("Work dir:", "yellow", attrs=["bold"]), cfg.work_dir)

    trainer_cls = OnlineTrainer
    
    env = create_env(cfg,if_dummy=True)
    boom = BOOM(env,cfg)
    boom.load("/home/syk/workspace/dreamerv3-torch/logs/carla_roundabout/3407/carla_10/models/180000.pt")
    trainer = trainer_cls(
        cfg=cfg,
        env=env,
        agent=boom,
        buffer=Buffer(cfg),
        logger=Logger(cfg),
    )
    trainer.eval()
    print("\nTraining completed successfully")

if __name__ == "__main__":
    test()
