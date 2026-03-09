import os
import sys
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

# Add it to sys.path
sys.path.append(project_root)
os.environ['MUJOCO_GL'] = os.getenv("MUJOCO_GL", 'egl')
os.environ['LAZY_LEGACY_OP'] = '0'
os.environ['TORCHDYNAMO_INLINE_INBUILT_NN_MODULES'] = "1"
os.environ['TORCH_LOGS'] = "+recompiles"
import warnings
warnings.filterwarnings('ignore')
import torch

import hydra
from termcolor import colored

from common.parser import parse_cfg
from common.seed import set_seed

from envs.gym_carla_tdmpc import create_env
from tdmpc2 import TDMPC2
from trainer.online_trainer import OnlineTrainer

torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision('high')

@hydra.main(config_path='/home/syk/workspace/dreamerv3-torch/configs', config_name='train_tdmpc2.yaml')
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
    tdmpc = TDMPC2(cfg)
    tdmpc.load("/home/syk/workspace/dreamerv3-torch/logs/td_mpc_mpc_155000/models/155000.pt")
    trainer = trainer_cls(
        cfg=cfg,
        env=env,
        agent=tdmpc,
        buffer=None,
        logger=None,
    )
    trainer.eval()
    print("\nTraining completed successfully")

if __name__ == "__main__":
    test()
