import copy
from cv2 import threshold
import torch
from torch import nn


from networks.mlp import MLP
from networks.lipsnet_mean_mlp import Actor_MEAN_MLP
from networks.lipsnet_mlp import Actor_MLP
from networks.optimizer import Optimizer
from networks.init_weight import RequiresGrad
from utils.tools import tensorstats,tensorstats2
from utils.lambda_fn import lambda_return
from utils.lambda_fn import static_scan
import numpy as np
to_np = lambda x: x.detach().cpu().numpy()

class RewardEMA:
    """running mean and std"""

    def __init__(self, device, alpha=1e-2):
        self.device = device
        self.alpha = alpha
        self.range = torch.tensor([0.05, 0.95], device=device)

    def __call__(self, x, ema_vals):
        flat_x = torch.flatten(x.detach())
        x_quantile = torch.quantile(input=flat_x, q=self.range)
        # this should be in-place operation
        ema_vals[:] = self.alpha * x_quantile + (1 - self.alpha) * ema_vals
        scale = torch.clip(ema_vals[1] - ema_vals[0], min=1.0)
        offset = ema_vals[0]
        return offset.detach(), scale.detach()


class ImagBehavior(nn.Module):
    def __init__(self, config, world_model):
        super(ImagBehavior, self).__init__()
        self._use_amp = True if config.precision == 16 else False
        self._config = config
        self._world_model = world_model
        if config.dyn_discrete:
            feat_size = config.dyn_stoch * config.dyn_discrete + config.dyn_deter
        else:
            feat_size = config.dyn_stoch + config.dyn_deter
        
        if config.use_lips:
            self.actor = Actor_MLP(
                inp_dim = feat_size,
                shape = (config.num_actions,),
                layers = config.actor["layers"],
                units = config.units,
                act = config.act,
                norm = config.norm,
                dist = config.actor["dist"],
                std = config.actor["std"],
                min_std = config.actor["min_std"],
                max_std = config.actor["max_std"],
                absmax=1.0,
                outscale=config.actor["outscale"],
                name="Actor",
                device=config.device,
            )
        else:
            self.actor = MLP(
                inp_dim = feat_size,
                shape = (config.num_actions,),
                layers = config.actor["layers"],
                units = config.units,
                act = config.act,
                norm = config.norm,
                dist = config.actor["dist"],
                std = config.actor["std"],
                min_std = config.actor["min_std"],
                max_std = config.actor["max_std"],
                absmax=1.0,
                temp=config.actor["temp"],
                unimix_ratio=config.actor["unimix_ratio"],
                outscale=config.actor["outscale"],
                name="Actor",
                device=config.device,
            )
        self.value = MLP(
            feat_size,
            (255,) if config.critic["dist"] == "symlog_disc" else (),
            config.critic["layers"],
            config.units,
            config.act,
            config.norm,
            config.critic["dist"],
            outscale=config.critic["outscale"],
            device=config.device,
            name="Value",
        )
        if config.critic["slow_target"]:
            self._slow_value = copy.deepcopy(self.value)
            self._updates = 0
        kw = dict(wd=config.weight_decay, opt=config.opt, use_amp=self._use_amp)
        self._actor_opt = Optimizer(
            "actor",
            self.actor.parameters(),
            config.actor["lr"],
            config.actor["eps"],
            config.actor["grad_clip"],
            **kw,
        )
        print(
            f"Optimizer actor_opt has {sum(param.numel() for param in self.actor.parameters())} variables."
        )
        self._value_opt = Optimizer(
            "value",
            self.value.parameters(),
            config.critic["lr"],
            config.critic["eps"],
            config.critic["grad_clip"],
            **kw,
        )
        print(
            f"Optimizer value_opt has {sum(param.numel() for param in self.value.parameters())} variables."
        )
        if self._config.reward_EMA:
            # register ema_vals to nn.Module for enabling torch.save and torch.load
            self.register_buffer(
                "ema_vals", torch.zeros((2,), device=self._config.device)
            )
            self.reward_ema = RewardEMA(device=self._config.device)

    def reset(self):
        self.actor.reset()
        self.value.reset()
        if hasattr(self, "_slow_value"):
            self._slow_value.reset()
            self._updates = 0

    def _train(
        self,
        start,
        objective,
        collision,
    ):
        self._update_slow_target()
        metrics = {}

        with RequiresGrad(self.actor):
            with torch.amp.autocast('cuda', enabled=self._use_amp):
                imag_feat, imag_state, imag_action = self._imagine(
                    start, self.actor, self._config.imag_horizon
                ) # 15 * 1024 * 1536
                if self._config.clip_horizon:
                    state_ent = self._world_model.dynamics.get_dist(imag_state).entropy()
                    
                    # 2. 计算相对于初始时刻的熵增 (归一化)
                    # 这样可以消除不同起始状态本身难度的影响
                    state_ent_diff = state_ent - state_ent[0, :].unsqueeze(0)

                    # 3. 确定阈值 (关键步骤)
                    # 逻辑：我们不看时间轴，而是看整个 Batch 在所有时刻的分布。
                    # 我们认为，如果某一步的熵增超过了 Batch 中 90% 的情况，它就是不可靠的。
                    # detach() 很重要，不要让梯度流过阈值计算
                    batch_threshold = torch.quantile(state_ent_diff.detach(), 0.75)
                    
                    # 增加一个绝对底线，防止模型在初期全都非常自信时(熵都很低)误伤
                    # 例如：熵增至少要超过 0.5 nats 才考虑截断
                    robust_threshold = torch.max(batch_threshold, torch.tensor(0.5, device=state_ent.device))

                    # 4. 生成布尔掩码 [T, B]
                    # 如果当前步熵增 < 阈值，则为 True (保留)
                    is_safe = state_ent_diff <= robust_threshold

                    # 5. 确保因果性 (Cumprod)
                    # 如果 t=5 是 False，那么 t=6,7... 都必须是 False，无论它们熵多少。
                    # cumprod 会把 0 传播下去。
                    valid_mask = torch.cumprod(is_safe.float(), dim=0)
                    
                    # 6. 强制保留前几步 (可选)
                    # 通常我们至少训练前 2-3 步，哪怕熵很高，否则模型可能无法启动
                    valid_mask[:2, :] = 1.0

                    avg_horizon = valid_mask.sum(dim=0).mean()
                    metrics.update({"horizon_idx": to_np(avg_horizon)})
                    metrics.update({"horizon_threshold": to_np(robust_threshold)})
                    
                    # ### FIXED: 维度对齐
                    # 将 [T, B] -> [T, B, 1] 以便后续与 features/rewards 广播
                    valid_mask = valid_mask.unsqueeze(-1).detach()
                else:
                    valid_mask = torch.ones(imag_feat.shape[:2] + (1,), device=imag_feat.device)
                reward = objective(imag_feat, imag_state, imag_action)
                if 'collision' in self._config.grad_heads and self._config.collision:
                    collision = torch.clip(collision(imag_feat, imag_state, imag_action),0,1).detach()*5
                    # 惩罚：collision 越大，acc 应该越小
                    # 当 collision=1 时，理想 acc=-1（刹车），此时 loss=0
                    # 当 collision=1 且 acc=1 时，loss 最大（惩罚加速）
                    # loss = collision * (acc + 1)，这样 acc=-1 时 loss=0，acc 越大 loss 越大
                    act_collision = collision * (imag_action[...,0,None] + 1)
                    # 过滤掉零值（collision=0 或 acc=-1 的情况）
                    # act_collision = act_collision[act_collision > 0.0001]
                    significant_mask = (act_collision > 0.0001).float()
                    final_col_mask = significant_mask * valid_mask 
                    loss_sum = (act_collision * final_col_mask).sum()
                    mask_sum = final_col_mask.sum() + 1e-6

                    collision_loss = torch.clamp(loss_sum / mask_sum, 0, 1)
                    metrics.update({"image_collision_loss":to_np(collision_loss)})
                actor_ent = self.actor(imag_feat).entropy() ### 15*1024*1536
                # this target is not scaled by ema or sym_log.
                target, weights, base = self._compute_target(
                    imag_feat, imag_state, reward, valid_mask
                )
                actor_loss, mets = self._compute_actor_loss(
                    imag_feat,
                    imag_action,
                    target,
                    weights,
                    base,
                )
                ent_term = self._config.actor["entropy"] * actor_ent[:-1, ..., None]
                masked_ent_term = ent_term * valid_mask[:-1] 
                actor_loss -= masked_ent_term
                if self._config.use_lips:
                    reg_loss = self.actor(imag_feat[0].detach(), training = True)
                    actor_loss += reg_loss # min(1.0, self._config.reg_lambda) * 
                    metrics.update({"regularization_loss":to_np(reg_loss)})
                weight_sum = weights[:-1].sum() + 1e-6
                actor_loss = actor_loss.sum() / weight_sum
                if 'collision' in self._config.grad_heads and self._config.collision:
                    actor_loss += collision_loss
                metrics.update(mets)
                value_input = imag_feat

        with RequiresGrad(self.value):
            with torch.amp.autocast('cuda', enabled=self._use_amp):
                value = self.value(value_input[:-1].detach())
                target = torch.stack(target, dim=1)
                # (time, batch, 1), (time, batch, 1) -> (time, batch)
                value_loss = -value.log_prob(target.detach())
                slow_target = self._slow_value(value_input[:-1].detach())
                if self._config.critic["slow_target"]:
                    value_loss -= value.log_prob(slow_target.mode().detach())
                # (time, batch, 1), (time, batch, 1) -> (1,)
                # value_loss = torch.mean(weights[:-1] * value_loss[:, :, None])
                weighted_value_loss = weights[:-1] * value_loss.unsqueeze(-1)
                weight_sum = weights[:-1].sum() + 1e-6
                value_loss = weighted_value_loss.sum() / weight_sum
        metrics.update(tensorstats(value.mode(), "value"))
        metrics.update(tensorstats(target, "target"))
        metrics.update(tensorstats(reward, "imag_reward"))
        if self._config.actor["dist"] in ["onehot"]:
            metrics.update(
                tensorstats(
                    torch.argmax(imag_action, dim=-1).float(), "imag_action"
                )
            )
        else:
            metrics.update(tensorstats2(imag_action, "imag_action"))
        metrics["actor_entropy"] = to_np(torch.mean(actor_ent))
        with RequiresGrad(self):
            metrics.update(self._actor_opt(actor_loss, self.actor.parameters()))
            metrics.update(self._value_opt(value_loss, self.value.parameters()))
        return imag_feat, imag_state, imag_action, weights, metrics

    def _imagine(self, start, policy, horizon):
        dynamics = self._world_model.dynamics
        flatten = lambda x: x.reshape([-1] + list(x.shape[2:]))
        start = {k: flatten(v) for k, v in start.items()}

        def step(prev, _):
            state, _, _ = prev
            feat = dynamics.get_feat(state)
            inp = feat.detach()
            action = policy(inp).sample() ### 1024*1536 ==> action 1024*2
            succ = dynamics.img_step(state, action)
            return succ, feat, action

        succ, feats, actions = static_scan(
            step, [torch.arange(horizon)], (start, None, None)
        )
        states = {k: torch.cat([start[k][None], v[:-1]], 0) for k, v in succ.items()}

        return feats, states, actions

    def _compute_target(self, imag_feat, imag_state, reward, valid_mask=None):
        if "cont" in self._world_model.heads:
            inp = self._world_model.dynamics.get_feat(imag_state)
            discount = self._config.discount * self._world_model.heads["cont"](inp).mean
        else:
            discount = self._config.discount * torch.ones_like(reward)
        discount = discount * valid_mask if valid_mask is not None else discount
        value = self.value(imag_feat).mode()
        target = lambda_return(
            reward[1:],
            value[:-1],
            discount[1:],
            bootstrap=value[-1],
            lambda_=self._config.discount_lambda,
            axis=0,
        )
        weights = torch.cumprod(
            torch.cat([torch.ones_like(discount[:1]), discount[:-1]], 0), 0
        ).detach()
        weights = weights * valid_mask if valid_mask is not None else weights
        return target, weights, value[:-1]

    def _compute_actor_loss(
        self,
        imag_feat,
        imag_action,
        target,
        weights,
        base,
    ):
        metrics = {}
        # Q-val for actor is not transformed using symlog
        target = torch.stack(target, dim=1)
        if self._config.reward_EMA:
            offset, scale = self.reward_ema(target, self.ema_vals)
            normed_target = (target - offset) / scale
            normed_base = (base - offset) / scale
            adv = normed_target - normed_base
            metrics.update(tensorstats(normed_target, "normed_target"))
            metrics["EMA_005"] = to_np(self.ema_vals[0])
            metrics["EMA_095"] = to_np(self.ema_vals[1])

        if self._config.imag_gradient == "dynamics":
            actor_target = adv
        elif self._config.imag_gradient == "reinforce":
            inp = imag_feat.detach()
            policy = self.actor(inp) ### 15*1024*1536
            actor_target = (
                policy.log_prob(imag_action)[:-1][:, :, None]
                * (target - self.value(imag_feat[:-1]).mode()).detach()
            )
        elif self._config.imag_gradient == "both":
            inp = imag_feat.detach()
            policy = self.actor(inp) ### 15*1024*1536
            actor_target = (
                policy.log_prob(imag_action)[:-1][:, :, None]
                * (target - self.value(imag_feat[:-1]).mode()).detach()
            )
            mix = self._config.imag_gradient_mix
            actor_target = mix * target + (1 - mix) * actor_target
            metrics["imag_gradient_mix"] = mix
        else:
            raise NotImplementedError(self._config.imag_gradient)
        actor_loss = -weights[:-1] * actor_target
        return actor_loss, metrics

    def _update_slow_target(self):
        if self._config.critic["slow_target"]:
            if self._updates % self._config.critic["slow_target_update"] == 0:
                mix = self._config.critic["slow_target_fraction"]
                for s, d in zip(self.value.parameters(), self._slow_value.parameters()):
                    d.data = mix * s.data + (1 - mix) * d.data
            self._updates += 1
    
    def init_state_dict(self):
        # 初始化 actor 和 value 网络的参数
        def init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.actor.apply(init_weights)
        self.value.apply(init_weights)
        if hasattr(self, "_slow_value"):
            self._slow_value.apply(init_weights)

# import cv2
# idx = 10
# state = {'stoch':imag_state['stoch'][:,idx].unsqueeze(dim=1), \
#                                   'deter':imag_state['deter'][:,idx].unsqueeze(dim=1), \
#                                     'logit':imag_state['logit'][:,idx].unsqueeze(dim=1)}
# recon = self._world_model.heads["decoder"](self._world_model.dynamics.get_feat(state))["image"].mode().squeeze(dim=1)
# [cv2.imwrite(f'/home/syk/Project/dreamerv3-torch/train_data_2/horizion_imgs/{idx}_{i}.png', recon[i][...,[2,1,0]].detach().cpu().numpy()*255) for i in range(20)]