"""Run from HR with python train_discorl.py or python train_discorl.py eval."""
import json
import random

import numpy as np
import torch

from discorl.config import settings
from discorl.planner import build_planner
from discorl.policy import Policy


def main(argv=None):
    command, cfg = settings(argv)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    if torch.device(cfg.device).type == "cuda":
        torch.cuda.set_device(torch.device(cfg.device).index or 0)
    planner = build_planner(cfg.agent[cfg.planner], cfg.device)
    policy = Policy(planner, cfg).to(cfg.device).eval()
    if command == "check":
        from discorl.check import check
        print(json.dumps(check(policy, cfg), indent=2, allow_nan=False))
    elif command == "train":
        from discorl.runner import train
        train(policy, cfg)
    else:
        from discorl.runner import evaluate
        evaluate(policy, cfg, baseline=command == "baseline")


if __name__ == "__main__":
    main()
