import torch
from torch import nn
from torch import distributions as torchd

import net.models as models
import net.networks as networks
import utils.tools as tools


class TemporalExploration:
    """Per-environment AR(1) noise and occasional actor-independent commands."""

    def __init__(self):
        self.noise = None

    def observe(self, infos):
        # Only the collector uses these speed and TTC diagnostics.
        debug = (info.get("reward_debug") or {} for info in infos)
        self.clear = self.active.new_tensor([
            d.get("v_des", 0) > max(0.5, d.get("v_long", float("inf"))) and d.get("ttc", 0) > 2
            for d in debug
        ])[:, None]

    @torch.no_grad()
    def sample(self, actor, first, step):
        mean = actor.mean
        if first is None or self.noise is None or self.noise.shape != mean.shape:
            self.rho = mean.new_tensor([0.90, 0.65])  # signed acceleration, steering
            self.scale = (1 - self.rho.square()).sqrt()
            self.noise = torch.zeros_like(mean)
            self.command = torch.zeros_like(mean)
            self.left = torch.zeros_like(mean[:, :1], dtype=torch.long)
            self.active = torch.zeros_like(self.left, dtype=torch.bool)
            self.clear = torch.zeros_like(self.active)
            first = torch.ones_like(self.active)
        first = first.bool().reshape(-1, 1)
        eps = torch.randn_like(mean)
        self.noise = torch.where(first, eps, self.rho * self.noise + self.scale * eps)
        action = mean + actor.stddev * self.noise

        # Decide once per 5-12 step window for both branches. A reset waits
        # one frame for fresh diagnostics. An interrupted command stays off.
        start = self.left == 0
        prob = 0.20 - 0.18 * min(step / 150_000, 1.0)
        draw = torch.rand_like(mean[:, :1]) < prob
        self.active = torch.where(start, draw, self.active) & self.clear & ~first
        command = torch.empty_like(mean)
        command[:, 0].uniform_(0.30, 0.80)
        command[:, 1].uniform_(-0.15, 0.15)
        self.command = torch.where(start, command, self.command)
        self.left = torch.where(start, torch.randint_like(self.left, 5, 13), self.left) - 1
        self.left.masked_fill_(first, 0)
        return torch.where(self.active, self.command, action)


class Random(nn.Module):
    def __init__(self, config, act_space):
        super(Random, self).__init__()
        self._config = config
        self._act_space = act_space

    def actor(self, feat):
        if self._config.actor_dist == "onehot":
            return tools.OneHotDist(
                torch.zeros(self._config.num_actions)
                .repeat(self._config.envs, 1)
                .to(self._config.device)
            )
        else:
            return torchd.independent.Independent(
                torchd.uniform.Uniform(
                    torch.Tensor(self._act_space.low)
                    .repeat(self._config.envs, 1)
                    .to(self._config.device),
                    torch.Tensor(self._act_space.high)
                    .repeat(self._config.envs, 1)
                    .to(self._config.device),
                ),
                1,
            )

    def train(self, start, context, data):
        return None, {}


class Plan2Explore(nn.Module):
    def __init__(self, config, world_model, reward=None):
        super(Plan2Explore, self).__init__()
        self._config = config
        self._use_amp = True if config.precision == 16 else False
        self._reward = reward
        self._behavior = models.ImagBehavior(config, world_model)
        self.actor = self._behavior.actor
        if config.dyn_discrete:
            feat_size = config.dyn_stoch * config.dyn_discrete + config.dyn_deter
            stoch = config.dyn_stoch * config.dyn_discrete
        else:
            feat_size = config.dyn_stoch + config.dyn_deter
            stoch = config.dyn_stoch
        size = {
            "embed": world_model.embed_size,
            "stoch": stoch,
            "deter": config.dyn_deter,
            "feat": config.dyn_stoch + config.dyn_deter,
        }[self._config.disag_target]
        kw = dict(
            inp_dim=feat_size
            + (
                config.num_actions if config.disag_action_cond else 0
            ),  # pytorch version
            shape=size,
            layers=config.disag_layers,
            units=config.disag_units,
            act=config.act,
        )
        self._networks = nn.ModuleList(
            [networks.MLP(**kw) for _ in range(config.disag_models)]
        )
        kw = dict(wd=config.weight_decay, opt=config.opt, use_amp=self._use_amp)
        self._expl_opt = tools.Optimizer(
            "explorer",
            self._networks.parameters(),
            config.model_lr,
            config.opt_eps,
            config.grad_clip,
            **kw
        )

    def train(self, start, context, data):
        with tools.RequiresGrad(self._networks):
            metrics = {}
            stoch = start["stoch"]
            if self._config.dyn_discrete:
                stoch = torch.reshape(
                    stoch, (stoch.shape[:-2] + ((stoch.shape[-2] * stoch.shape[-1]),))
                )
            target = {
                "embed": context["embed"],
                "stoch": stoch,
                "deter": start["deter"],
                "feat": context["feat"],
            }[self._config.disag_target]
            inputs = context["feat"]
            if self._config.disag_action_cond:
                inputs = torch.concat(
                    [inputs, torch.Tensor(data["action"]).to(self._config.device)], -1
                )
            metrics.update(self._train_ensemble(inputs, target))
        metrics.update(self._behavior._train(start, self._intrinsic_reward)[-1])
        return None, metrics

    def _intrinsic_reward(self, feat, state, action):
        inputs = feat
        if self._config.disag_action_cond:
            inputs = torch.concat([inputs, action], -1)
        preds = torch.cat(
            [head(inputs, torch.float32).mode()[None] for head in self._networks], 0
        )
        disag = torch.mean(torch.std(preds, 0), -1)[..., None]
        if self._config.disag_log:
            disag = torch.log(disag)
        reward = self._config.expl_intr_scale * disag
        if self._config.expl_extr_scale:
            reward += self._config.expl_extr_scale * self._reward(feat, state, action)
        return reward

    def _train_ensemble(self, inputs, targets):
        # with torch.cuda.amp.autocast(self._use_amp):
        with torch.amp.autocast('cuda', enabled=self._use_amp):
            if self._config.disag_offset:
                targets = targets[:, self._config.disag_offset :]
                inputs = inputs[:, : -self._config.disag_offset]
            targets = targets.detach()
            inputs = inputs.detach()
            preds = [head(inputs) for head in self._networks]
            likes = torch.cat(
                [torch.mean(pred.log_prob(targets))[None] for pred in preds], 0
            )
            loss = -torch.mean(likes)
        metrics = self._expl_opt(loss, self._networks.parameters())
        return metrics
