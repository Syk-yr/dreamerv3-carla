import torch
import numpy as np
from torch import nn
from torch.nn.utils import clip_grad_norm_
from model.multi_encoder import MultiEncoder
from networks.optimizer import Optimizer
from copy import deepcopy
from networks.actor_critic import *
to_np = lambda x: x.detach().cpu().numpy()
Tensor = torch.Tensor
def get_state_avg_std(
        buf_state, batch_size=2 ** 10,
        state_avg = 0.0,
        state_stddef get_state_avg_std(
        buf_state: Tensor, batch_size=2 ** 10,
        state_avg: Tuple[Tensor, float] = 0.0,
        state_std: Tuple[Tensor, float] = 1.0,
) : # -> tuple(Tensor, Tensor):
    state_len = buf_state.shape[0]
    state_avg_temp = torch.zeros_like(buf_state[0])
    state_std_temp = torch.zeros_like(buf_state[0])

    from tqdm import trange
    for i in trange(0, state_len, batch_size):
        state_part = buf_state[i:i + batch_size]
        state_avg_temp += state_part.mean(axis=0)
        state_std_temp += state_part.std(axis=0)
    num = max(1, state_len / batch_size)
    state_avg_temp /= num
    state_std_temp /= num

    new_state_avg = state_avg_temp.data.cpu() * state_std + state_avg
    new_state_std = state_std_temp.data.cpu() * state_std
    return new_state_avg, new_state_std = 1.0,
) : # -> tuple(Tensor, Tensor):
    state_len = buf_state.shape[0]
    state_avg_temp = torch.zeros_like(buf_state[0])
    state_std_temp = torch.zeros_like(buf_state[0])

    from tqdm import trange
    for i in trange(0, state_len, batch_size):
        state_part = buf_state[i:i + batch_size]
        state_avg_temp += state_part.mean(axis=0)
        state_std_temp += state_part.std(axis=0)
    num = max(1, state_len / batch_size)
    state_avg_temp /= num
    state_std_temp /= num

    new_state_avg = state_avg_temp.data.cpu() * state_std + state_avg
    new_state_std = state_std_temp.data.cpu() * state_std
    return new_state_avg, new_state_std
class ReplayBufferList(list):  # for on-policy
    def __init__(self):
        list.__init__(self)  # (buf_state, buf_reward, buf_mask, buf_action, buf_noise) = self[:]

    def update_buffer(self, traj_list: List[List]) : # -> tuple(int, float):
        cur_items = list(map(list, zip(*traj_list)))
        self[:] = [torch.cat(item, dim=0) for item in cur_items]

        steps = self[1].shape[0]
        r_exp = self[1].mean().item()
        return steps, r_exp

    def get_state_norm(self, cwd='.',
                       state_avg: Union[Tensor, float] = 0.0,
                       state_std: Tuple[Tensor, float] = 1.0):
        try:
            torch.save(state_avg, f"{cwd}/env_state_avg.pt")
            torch.save(state_std, f"{cwd}/env_state_std.pt")
        except Exception as error:
            print(error)

        state_avg, state_std = get_state_avg_std(
            buf_state=self[0],
            batch_size=2 ** 10,
            state_avg=state_avg,
            state_std=state_std,
        )

        torch.save(state_avg, f"{cwd}/state_avg.pt")
        print(f"| {self.__class__.__name__}: \nstate_avg = {state_avg}")
        torch.save(state_std, f"{cwd}/state_std.pt")
        print(f"| {self.__class__.__name__}: \nstate_std = {state_std}")

class ActorBehavior(nn.Module):
    def __init__(self,config, obs_space, act_space, is_sac=True):
        super(ActorBehavior, self).__init__()
        self._use_amp = True if config.precision == 16 else False
        action_dim = act_space.shape[0]
        self.soft_update_tau = config.critic["slow_target_fraction"]
        shapes = {k: tuple(v.shape) for k, v in obs_space().spaces.items()}
        self.encoder = MultiEncoder(shapes, **config.encoder)
        if is_sac:
            self.act = ActorSAC(mid_dim=config.units, num_layer=config.actor["layers"], state_dim=self.encoder.outdim, action_dim=action_dim)
            self.cri = CriticTwin(mid_dim=config.units, num_layer=config.actor["layers"], state_dim=self.encoder.outdim, action_dim=action_dim)
            self.cri_target = deepcopy(self.cri)
            self.alpha_log = torch.tensor(
                (-np.log(action_dim),), dtype=torch.float32, requires_grad=True,device = config.device
            )
        else:
            self.act = ActorPPO(mid_dim=config.units, num_layer=config.actor["layers"], state_dim=self.encoder.outdim, action_dim=action_dim)
            self.cri = CriticPPO(mid_dim=config.units, num_layer=config.actor["layers"], state_dim=self.encoder.outdim, action_dim=action_dim)
        
        # 
        self.target_entropy = np.log(action_dim)
        self.act_target = self.act
        self.criterion = torch.nn.SmoothL1Loss(reduction="mean")
        self.act_optimizer = torch.optim.Adam(self.act.parameters(), config.actor['lr'])
        self.cri_optimizer = torch.optim.Adam(self.cri.parameters(), config.critic['lr'])
        self.alpha_optim = torch.optim.Adam((self.alpha_log,), lr=config.actor['lr'])
        kw = dict(wd=config.weight_decay, opt=config.opt, use_amp=self._use_amp)
        self.clip_grad_norm = 3.0
        # self._actor_opt = Optimizer(
        #     "actor",
        #     self.act.parameters(),
        #     config.actor["lr"],
        #     config.actor["eps"],
        #     self.clip_grad_norm,
        #     **kw,
        # )
        print(
            f"Optimizer actor_opt has {sum(param.numel() for param in self.act.parameters())} variables."
        )
        # self._value_opt = Optimizer(
        #     "value",
        #     self.cri.parameters(),
        #     config.critic["lr"],
        #     config.critic["eps"],
        #     self.clip_grad_norm,
        #     **kw,
        # )
        print(
            f"Optimizer value_opt has {sum(param.numel() for param in self.cri.parameters())} variables."
        )
        # self._alpha_opt = Optimizer(
        #     "alpha",
        #     (self.alpha_log,),
        #     config.actor['lr'],
        #     config.actor["eps"],
        #     self.clip_grad_norm,
        #     **kw,
        # )
    
    def get_reward_sum_gae(
            self, buffer_len: int, rewards, masks, values
    ) : # -> tuple(Tensor, Tensor):
        """
        Calculate the **reward-to-go** and **advantage estimation** using GAE.

        :param buffer_len: the length of the ``ReplayBuffer``.
        :param rewards: a list of rewards for the state-action pairs.
        :param masks: a list of masks computed by the product of done signal and discount factor.
        :param values: a list of state values estimated by the ``Critic`` network.
        :return: the reward-to-go and advantage estimation.
        """
        buf_r_sum = torch.empty(buffer_len, dtype=torch.float32, device=self.device)  # old policy value
        buf_adv_v = torch.empty(buffer_len, dtype=torch.float32, device=self.device)  # advantage value

        pre_r_sum = 0
        pre_adv_v = 0  # advantage value of previous step
        for i in range(buffer_len - 1, -1, -1):  # Notice: mask = (1-done) * gamma
            buf_r_sum[i] = rewards[i] + masks[i] * pre_r_sum
            pre_r_sum = buf_r_sum[i]

            buf_adv_v[i] = rewards[i] + masks[i] * pre_adv_v - values[i]
            pre_adv_v = values[i] + buf_adv_v[i] * self.lambda_gae_adv
            # ten_mask[i] * pre_adv_v == (1-done) * gamma * pre_adv_v
        return buf_r_sum, buf_adv_v
    
    def get_reward_sum_raw(
            self, buffer_len: int, rewards, masks, values
    ) : # -> tuple(Tensor, Tensor):
        """
        Calculate the **reward-to-go** and **advantage estimation**.

        :param buffer_len: the length of the ``ReplayBuffer``.
        :param rewards: a list of rewards for the state-action pairs.
        :param masks: a list of masks computed by the product of done signal and discount factor.
        :param values: a list of state values estimated by the ``Critic`` network.
        :return: the reward-to-go and advantage estimation.
        """
        cur_r_sum = torch.empty(buffer_len, dtype=torch.float32, device=self.device)  # reward sum

        pre_r_sum = 0
        for i in range(buffer_len - 1, -1, -1):
            cur_r_sum[i] = rewards[i] + masks[i] * pre_r_sum
            pre_r_sum = cur_r_sum[i]
        buf_adv_v = cur_r_sum - values[:, 0]
        return cur_r_sum, buf_adv_v
    
    def get_obj_critic_raw(self, data) : # -> tuple(Tensor, Tensor):
        """
        Calculate the loss of networks with **uniform sampling**.

        :param buffer: the ReplayBuffer instance that stores the trajectories.
        :param batch_size: the size of batch data for Stochastic Gradient Descent (SGD).
        :return: the loss of the network and states.
        """
        with torch.no_grad():
            # reward, mask, action, state, next_s = buffer.sample_batch(batch_size)
            reward, mask, action, image, next_s = data['reward'],data['cont'],data['action'],data['image'],data['next_image']
            
            next_s = self.encoder(next_s).detach()

            next_a = self.act_target(next_s)
            # Q(s_t+1, a_t+1)
            critic_targets: torch.Tensor = self.cri_target(next_s, next_a)
            (next_q, min_indices) = torch.min(critic_targets, dim=1, keepdim=True)
            q_label = reward + mask * next_q
        state = self.encoder(image)
        q = self.cri(state, action)
        obj_critic = self.criterion(q, q_label)

        return obj_critic, state
    
    @staticmethod
    def soft_update(target_net, current_net, tau: float):
        """soft update target network via current network

        :param target_net: update target network via current network to make training more stable.
        :param current_net: current network update via an optimizer
        :param tau: tau of soft target update: `target_net = target_net * (1-tau) + current_net * tau`
        """
        for tar, cur in zip(target_net.parameters(), current_net.parameters()):
            tar.data.copy_(cur.data * tau + tar.data * (1.0 - tau))
    
    def optimizer_update(self, optimizer, objective,retain_graph=False):  # [ElegantRL 2021.11.11]
        """minimize the optimization objective via update the network parameters

        :param optimizer: `optimizer = torch.optim.SGD(net.parameters(), learning_rate)`
        :param objective: `objective = net(...)` the optimization objective, sometimes is a loss function.
        """
        optimizer.zero_grad()
        objective.backward(retain_graph=retain_graph)
        # https://blog.csdn.net/zhaohongfei_358/article/details/122820992
        # 梯度裁剪
        # 输入是（NN参数，最大梯度范数，范数类型=2) 一般默认为L2 范数。
        clip_grad_norm_(parameters=optimizer.param_groups[0]["params"], max_norm=self.clip_grad_norm)
        optimizer.step()

    def _train(self,data):
        with torch.no_grad():
            buf_state, buf_reward, buf_mask, buf_action, buf_noise = data['image'],data['reward'],data['cont'],data['action'],data['noise']
            buffer_size = buf_state.shape[0]
            buf_state = self.encoder(buf_state)

            '''get buf_r_sum, buf_logprob'''
            batch_size = 2 ** 10  # set a smaller 'BatchSize' when out of GPU memory.
            buf_value = torch.cat([self.cri_target(buf_state[i:i + batch_size])
                                   for i in range(0, buf_state.shape[0], batch_size)], dim=0)
            buf_logprob = self.act.get_old_logprob(buf_action, buf_noise)

            buf_r_sum, buf_adv_v = self.get_reward_sum(buffer_size, buf_reward, buf_mask, buf_value)  # detach()
            buf_adv_v = (buf_adv_v - buf_adv_v.mean()) / (buf_adv_v.std() + 1e-5)
            # buf_adv_v: buffer data of adv_v value
            del buf_noise

        '''update network'''
        obj_critic = torch.zeros(1)
        obj_actor = torch.zeros(1)
        assert buffer_size >= self.batch_size
        for i in range(int(1 + buffer_size * self.repeat_times / self.batch_size)):
            indices = torch.randint(buffer_size, size=(self.batch_size,), requires_grad=False, device=self.device)

            state = buf_state[indices]
            r_sum = buf_r_sum[indices]

            value = self.cri(state).squeeze(1)  # critic network predicts the reward_sum (Q value) of state
            obj_critic = self.criterion(value, r_sum) * self.lambda_critic
            self.optimizer_update(self.cri_optimizer, obj_critic)
            if self.if_cri_target:
                self.soft_update(self.cri_target, self.cri, self.soft_update_tau)

            if i % self.act_update_gap == 0:
                '''PPO: Surrogate objective of Trust Region'''
                adv_v = buf_adv_v[indices]
                action = buf_action[indices]
                logprob = buf_logprob[indices]

                new_logprob, obj_entropy = self.act.get_logprob_entropy(state, action)  # it is obj_actor
                ratio = (new_logprob - logprob.detach()).exp()
                surrogate1 = adv_v * ratio
                surrogate2 = adv_v * ratio.clamp(1 - self.ratio_clip, 1 + self.ratio_clip)
                obj_surrogate = -torch.min(surrogate1, surrogate2).mean()
                obj_actor = obj_surrogate + obj_entropy * self.lambda_entropy
                self.optimizer_update(self.act_optimizer, obj_actor)

        action_std_log = getattr(self.act, 'action_std_log', torch.zeros(1)).mean()
        return obj_critic.item(), -obj_actor.item(), action_std_log.item()  # logging_tuple
    def _train(self,data):
        obj_critic = torch.zeros(1)
        obj_actor = torch.zeros(1)
        metrics ={}

        '''objective of critic (loss function of critic)'''
        # obj_critic为计算的loss 即 TD-error
        obj_critic, state = self.get_obj_critic_raw(data)

        metrics.update({"obj_critics":obj_critic.item()})
        # 直接顺着这个总Loss一举反传更新这2个网络的参数，并以 soft update 方式更新它们的目标网络的参数。
        self.optimizer_update(self.cri_optimizer, obj_critic,retain_graph=True)
        # metrics.update(self._value_opt(obj_critic, self.cri.parameters()))
        self.soft_update(self.cri_target, self.cri, self.soft_update_tau)

        '''objective of alpha (temperature parameter automatic adjustment)'''
            # 这里将原论文公式18和7中的 a_t 命名为 a_noise_pg 以与状态转移样本中的 action 相区分。
        # 接着计算温度系数 alpha 的 Loss（即论文公式18）。
        # 而查看 AgentSAC 类的 init() 方法可知，self.target_entropy 等于 1 * log(|A|)；
        # 而 self.alpha_log 的初值等于 -log(|A|) * e，相当于 alpha 的初值等于 1 / (|A|^e) 。
        a_noise_pg, log_prob = self.act.get_action_logprob(state)  # policy gradient
        # _, log_prob_old = self.act_target.get_action_logprob(state)
        # 库作者用 alpha_log 代替论文公式18中的 alpah 进行计算，
        # 相当于将实际的 Loss 改成 -log(alpha)log(π) - log(alpha)H*
        # 在论文中将alpha初值设置为1（log(1) = 0)
        # 此处alpha_log 初值小于零，相当于 alpha 初值小于1，且其中乘了一个自然常数e。
        # 对于 aplha 的 Loss 中的目标熵，
        # 官方实现是将连续动作下的 target_entropy 设为负数非对数值 -|A| 并计算-log_prob-target_entropy；
        # 而库作者和天授则将 target_entropy 设为正数对数值 log(|A|) 且 Loss 公式相同。
        obj_alpha = (self.alpha_log * (log_prob - self.target_entropy).detach()).mean()
        self.optimizer_update(self.alpha_optim, obj_alpha)
        # metrics.update(self._alpha_opt(obj_alpha, (self.alpha_log,)))

        '''objective of actor'''
        # obj_actor 即为 Actor/策略网络/πφ 的 Loss
        # 对应原论文公式7，它化简自公式4的KL散度
        # log(π/(e^(Q/alpha) / Z)) = log(π) - log(exp(Q / alpha) - log(Z))-->aplha*log(π) - Q
        # 最后是按论文所述乘上了 alpha 并忽略配分函数 Z。
        alpha = self.alpha_log.exp().detach()
        metrics.update({"alphas":alpha.item()})
        with torch.no_grad():
            self.alpha_log[:] = self.alpha_log.clamp(-20, 2)
        # a_noise_= a_noise_pg.clone()         
        
        # obj_actor 中的 Q 项（get_q1_q2）不能用 detach() 来截断梯度
        # a_noise_pg 是利用 Actor 策略网络以一种可微的重参数化方法得到，
        # 所以这个 alpha 项对 actor 的梯度有间接贡献
        # q_value_pg = self.cri(state, a_noise_pg)
        # obj_actor = -(q_value_pg + log_prob * alpha).mean()
        
        q_value_pg = self.cri_target(state, a_noise_pg).mean()
        obj_actor = -(q_value_pg + log_prob * alpha).mean()
        self.optimizer_update(self.act_optimizer, obj_actor)
        # metrics.update(self._actor_opt(obj_actor, self.act.parameters()))
        metrics.update({"obj_actors":(-obj_actor.item())})
        
        # return obj_critic.item(), -obj_actor.item(), self.alpha_log.exp().detach().item()
        return None, None, metrics