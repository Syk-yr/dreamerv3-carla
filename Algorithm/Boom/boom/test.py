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

from boom.common.parser import parse_cfg
from boom.common.seed import set_seed
from boom.common.buffer import Buffer
from boom.envs.gym_carla_rlbirdview import create_env
from boom.boom_alg import BOOM
from boom.trainer.online_trainer import OnlineTrainer
from boom.common.logger import Logger

torch.backends.cudnn.benchmark = True
import os

@hydra.main(config_path='configs', config_name='train.yaml')
def test(cfg: dict):
    """
    Script for training BOOM agents.
    """
    assert cfg.steps > 0, "Must train for at least 1 step."
    cfg = parse_cfg(cfg)
    set_seed(cfg.seed)
    print(colored("Work dir:", "yellow", attrs=["bold"]), cfg.work_dir)

    trainer_cls = OnlineTrainer
    env = create_env(cfg)
    trainer = trainer_cls(
        cfg=cfg,
        env=env,
        agent=BOOM(env,cfg),
        buffer=Buffer(cfg),
        logger=Logger(cfg),
    )
    trainer.test()
    print("\nTraining completed successfully")

if __name__ == "__main__":
    test()
