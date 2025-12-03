import torch
import numpy as np
from utils.count import Every, Once, Until
from model.actor_behavior import ActorBehavior
import os
from torch import nn
to_np = lambda x: x.detach().cpu().numpy()
Tensor = torch.Tensor

def preprocess(obs,device):
    obs = {
        k: torch.tensor(v, device=device, dtype=torch.float32)
        for k, v in obs.items()
    }
    obs["image"] = (obs["image"] / 255.0)
    if obs["image"].shape[0] == 1:
        return obs
    obs['next_image'] = obs['image'][:,1]
    obs["image"] = obs["image"][:,0]
    # obs["image"] = (obs["image"] - self.image_mean) / self.image_std
    if "discount" in obs:
        obs["discount"] *= 0.933
        # (batch_size, batch_length) -> (batch_size, batch_length, 1)
        obs["discount"] = obs["discount"].unsqueeze(-1)[:,0]
    # 'is_terminal' is necesarry to train cont_head
    assert "is_terminal" in obs
    obs["cont"] = (1.0 - obs["is_terminal"]).unsqueeze(-1)[:,0]
    if 'action' in obs:
        obs['action'] = obs['action'][:,0]
    if 'reward' in obs:
        obs['reward'] = obs['reward'][:,0]
    return obs

class SAC(nn.Module):
    def __init__(self, obs_space, act_space, config, logger, dataset):
        super(SAC, self).__init__()
        self._config = config
        self._logger = logger
        self._should_log = Every(config.log_every)
        batch_steps = config.batch_size * config.batch_length
        self._should_train = Every(batch_steps / config.train_ratio)
        self._should_pretrain = Once()
        self._should_reset = Every(config.reset_every)
        self._should_expl = Until(int(config.expl_until / config.action_repeat))
        self._metrics = {}
        # this is update step
        self._step = logger.step // config.action_repeat
        self._update_count = 0
        self._dataset = dataset        
        self._task_behavior = ActorBehavior(config, obs_space, act_space)
        self._task_behavior.load_image_encoder('/home/syk/Project/dreamerv3-torch/model/sac_image_encoder_pt/encoder.pt')
        if (
            config.compile and os.name != "nt"
        ):  # compilation is not supported on windows
            self._task_behavior = torch.compile(self._task_behavior)

    def __call__(self, obs, reset, state=None, training=True):
        step = self._step
        if training:
            steps = (
                self._config.pretrain
                if self._should_pretrain()
                else self._should_train(step)
            )
            for _ in range(steps):
                self._train(next(self._dataset))
                self._update_count += 1
                self._metrics["update_count"] = self._update_count
            if self._should_log(step):
                for name, values in self._metrics.items():
                    self._logger.scalar(name, float(np.mean(values)))
                    self._metrics[name] = []
                self._logger.write(fps=True)

        policy_output, state = self._policy(obs, state, training)

        if training:
            self._step += len(reset)
            self._logger.step = self._config.action_repeat * self._step
        return policy_output, state

    def _policy(self, obs, state, training):
        obs = preprocess(obs,self._config.device)
        embed = self._task_behavior.encoder({'image':obs['image']})
        action, logprob= self._task_behavior.act.get_action_logprob(embed)
        if self._config.use_lips:
            action = action.detach()[[-1]] if len(action) > 1 else action.detach()
        else:
            action = action.detach()
        policy_output = {"action": action, "logprob": logprob}
        return policy_output, None

    def _train(self, data):
        metrics = {}
        data = preprocess(data,self._config.device)
        metrics.update(self._task_behavior._train(data)[-1])
        for name, value in metrics.items():
            if not name in self._metrics.keys():
                self._metrics[name] = [value]
            else:
                self._metrics[name].append(value)
    
    def reset_task_behavior(self):
        pass