
from torch import distributions as torchd
import torch
from utils.tools import *
from utils.distributed import *

class RandomAgent():
    def __init__(self,acts,config):
        if hasattr(acts, "n"):
            self.random_actor = OneHotDist(
                torch.zeros(config.num_actions).repeat(config.envs, 1)
            )
        else:
            self.random_actor = torchd.independent.Independent(
                torchd.uniform.Uniform(
                    torch.tensor(acts.low).repeat(config.envs, 1),
                    torch.tensor(acts.high).repeat(config.envs, 1),
                ),
                1,
            )
    
    def agent(self, o, d, s, training=None):
        action = self.random_actor.sample()
        logprob = self.random_actor.log_prob(action)
        return {"action": action, "logprob": logprob}, None