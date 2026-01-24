import copy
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
                    state_ent = self._world_model.dynamics.get_dist(imag_state).entropy() # 15*1024
                    state_ent_mean = state_ent.mean(dim=1)
                    threshold = torch.quantile(state_ent_mean[1:],0.75)
                    idx = 1
                    for i, val in enumerate(state_ent_mean):
                        if val > threshold:
                            idx = max(i,2)
                            break
                    # # 1. 计算原始熵 [20, 1024]
                    # dist = self._world_model.dynamics.get_dist(imag_state)
                    # state_ent = dist.entropy()
                    # if state_ent.ndim > 2: 
                    #     state_ent = state_ent.sum(dim=-1)

                    # # 2. 解决“忽大忽小”问题：单调化处理
                    # # 逻辑：推演的不确定性应当被视为单调递增的风险。
                    # # 如果中间某一步变小了，我们忽略它，保持之前的最大风险值。
                    # # state_ent_mono shape: [20, 1024]
                    # state_ent_mono = torch.cummax(state_ent, dim=0)[0] 

                    # # 3. 计算相对熵增 (严格按照论文 t0 基准)
                    # # 注意：这里的 state_ent[0] 是后验熵
                    # base_ent = state_ent[0].unsqueeze(0) # [1, 1024]
                    # delta_ent = state_ent_mono - base_ent # [20, 1024]

                    # # 4. 聚合 Batch 风险 (取 75% 分位数)
                    # # horizon_risk shape: [20]
                    # # 含义：在第 t 步，75% 的环境轨迹熵增都小于这个值
                    # horizon_risk = torch.quantile(delta_ent, 0.90, dim=1)

                    # # 5. 设置阈值 (基于你的数据分析)
                    # # 你的数据中，t0=24, t1=47 (gap=23)。
                    # # 如果你想在绝对熵约 55.0 时截断 (即容忍 t1 之后再增长 8.0)
                    # # 阈值应设为: 55.0 - 24.0 = 31.0
                    # threshold = 30  # 建议在 Config 中设为 30.0

                    # # 6. 计算截断点
                    # # 忽略前 min_steps (例如4步)，防止因为 t1 的瞬间跳变误杀
                    # violation_mask = (horizon_risk > threshold)
                    # violation_mask[:4] = False 

                    # if violation_mask.any():
                    #     idx = torch.where(violation_mask)[0][0].item()
                    # else:
                    #     idx = self._config.imag_horizon
                    imag_feat = imag_feat[:idx]
                    imag_state = {'stoch':imag_state['stoch'][:idx], \
                                  'deter':imag_state['deter'][:idx], \
                                    'logit':imag_state['logit'][:idx]}
                    imag_action = imag_action[:idx]
                    metrics.update({"horizon_idx":np.array([idx])})
                    metrics.update({"horizon_threshold":to_np(threshold)})
                reward = objective(imag_feat, imag_state, imag_action)
                if 'collision' in self._config.grad_heads and self._config.collision:
                    collision = torch.clip(collision(imag_feat, imag_state, imag_action),0,1).detach()*5
                    # 惩罚：collision 越大，acc 应该越小
                    # 当 collision=1 时，理想 acc=-1（刹车），此时 loss=0
                    # 当 collision=1 且 acc=1 时，loss 最大（惩罚加速）
                    # loss = collision * (acc + 1)，这样 acc=-1 时 loss=0，acc 越大 loss 越大
                    act_collision = collision * (imag_action[...,0,None] + 1)
                    # 过滤掉零值（collision=0 或 acc=-1 的情况）
                    act_collision = act_collision[act_collision > 0.0001]
                    if len(act_collision) > 0:
                        collision_loss = torch.clamp(act_collision.mean(), 0, 1)
                    else:
                        collision_loss = torch.tensor(0.0, device=imag_action.device)
                    metrics.update({"image_collision_loss":to_np(collision_loss)})
                actor_ent = self.actor(imag_feat).entropy() ### 15*1024*1536
                # this target is not scaled by ema or sym_log.
                target, weights, base = self._compute_target(
                    imag_feat, imag_state, reward
                )
                actor_loss, mets = self._compute_actor_loss(
                    imag_feat,
                    imag_action,
                    target,
                    weights,
                    base,
                )
                actor_loss -= self._config.actor["entropy"] * actor_ent[:-1, ..., None]
                if self._config.use_lips:
                    reg_loss = self.actor(imag_feat[0].detach(), training = True)
                    actor_loss += reg_loss # min(1.0, self._config.reg_lambda) * 
                    metrics.update({"regularization_loss":to_np(reg_loss)})
                actor_loss = torch.mean(actor_loss)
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
                value_loss = torch.mean(weights[:-1] * value_loss[:, :, None])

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

    def _compute_target(self, imag_feat, imag_state, reward):
        if "cont" in self._world_model.heads:
            inp = self._world_model.dynamics.get_feat(imag_state)
            discount = self._config.discount * self._world_model.heads["cont"](inp).mean
        else:
            discount = self._config.discount * torch.ones_like(reward)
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