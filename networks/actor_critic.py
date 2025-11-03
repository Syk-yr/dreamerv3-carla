import torch
import numpy as np
from torch import nn
to_np = lambda x: x.detach().cpu().numpy()
Tensor = torch.Tensor
def build_mlp(mid_dim: int, num_layer: int, input_dim: int, output_dim: int):  # MLP (MultiLayer Perceptron)
    assert num_layer >= 1
    net_list = list()
    if num_layer == 1:
        net_list.extend([nn.Linear(input_dim, output_dim), ])
    else:  # elif num_layer >= 2:
        net_list.extend([nn.Linear(input_dim, mid_dim), nn.LayerNorm(mid_dim),nn.ReLU()])
        for _ in range(num_layer - 2):
            net_list.extend([nn.Linear(mid_dim, mid_dim), nn.LayerNorm(mid_dim),nn.ReLU()])
        net_list.extend([nn.Linear(mid_dim, output_dim), ])
    return nn.Sequential(*net_list)

class CriticTwin(nn.Module):  # shared parameter
    def __init__(self, mid_dim: int, num_layer: int, state_dim: int, action_dim: int):
        super().__init__()
        self.net_sa = build_mlp(mid_dim, num_layer - 1, input_dim=state_dim + action_dim, output_dim=mid_dim)

        self.net_q1 = nn.Sequential(nn.Linear(mid_dim, mid_dim), nn.ReLU(),
                                    nn.Linear(mid_dim, 1))  # q1 value
        self.net_q2 = nn.Sequential(nn.Linear(mid_dim, mid_dim), nn.ReLU(),
                                    nn.Linear(mid_dim, 1))  # q2 value

    def forward(self, state: Tensor, action: Tensor) -> Tensor:
        return torch.add(*self.get_q1_q2(state, action)) / 2.  # mean Q value

    def get_q_min(self, state: Tensor, action: Tensor) -> Tensor:
        return torch.min(*self.get_q1_q2(state, action))  # min Q value

    def get_q1_q2(self, state: Tensor, action: Tensor): #  -> tuple(Tensor, Tensor):
        tmp = self.net_sa(torch.cat((state, action), dim=1))
        return self.net_q1(tmp), self.net_q2(tmp)  # two Q values

class ActorSAC(nn.Module):
    def __init__(self, mid_dim: int, num_layer: int, state_dim: int, action_dim: int):
        super().__init__()
        # 这些代码定义了策略网络。网络的前部（即 self.net_state）接收 state 输入
        # 后部则分叉输出每维 action 分布的均值（即 self.net_action_avg）
        # 和标准差对数值（即 self.net_a_std，实际上应该算是 self.net_a_log_std
        self.net_state = build_mlp(mid_dim, num_layer - 1, input_dim=state_dim, output_dim=mid_dim)
        self.net_action_avg = nn.Sequential(nn.Linear(mid_dim, mid_dim), nn.ReLU(),
                                            nn.Linear(mid_dim, action_dim))  # the average of action
        self.net_action_std = nn.Sequential(nn.Linear(mid_dim, mid_dim), nn.ReLU(),
                                            nn.Linear(mid_dim, action_dim))  # the log_std of action
        self.log_sqrt_2pi = np.log(np.sqrt(2 * np.pi))

    def forward(self, state: Tensor) -> Tensor:
        tmp = self.net_state(state)
        return self.net_action_avg(tmp).tanh()  # action

    def get_action(self, state: Tensor) -> Tensor:
        t_tmp = self.net_state(state)
        action_avg = self.net_action_avg(t_tmp)  # NOTICE! it is action_avg without .tanh()
        # 正态分布中动作对应的概率的log值 (log probability) `logprob`
        # 先将之修剪到 [-20, 2] 以内，再取指数得到标准差
        action_std = self.net_action_std(t_tmp).clamp(-20, 2).exp()
        return torch.normal(action_avg, action_std).tanh()  # re-parameterize

    def get_action_logprob(self, state: Tensor) : # -> tuple(Tensor, Tensor):
        # 正态分布中动作对应的概率的log值 (log probability) `logprob`
        t_tmp = self.net_state(state)
        action_avg = self.net_action_avg(t_tmp)  # NOTICE! it needs action_avg.tanh()
        action_std_log = self.net_action_std(t_tmp).clamp(-20, 2)
        action_std = action_std_log.exp()

        """add noise to action in stochastic policy"""
        # torch.randn_like() 将生成一个源自均值0方差1的标准正态分布的采样值，
        # 传入 a_avg 只是告诉 torch 该采样值的 shape
        # 然后有 action = 网络输出的均值 + 标准差×上述采样值（即论文公式8/9/10中的 kesi
        # 使动作选择操作可微。
        noise = torch.randn_like(action_avg, requires_grad=True)
        a_tan = (action_avg + action_std * noise).tanh()  # action.tanh()
        # Can only use above code instead of below, because the tensor need gradients here.
        # a_noise = torch.normal(a_avg, a_std, requires_grad=True)

        '''compute logprob according to mean and std of action'''
        # 高斯概率密度函数的对数公式
        # different from above (gradient)
        # delta = ((a_avg - action) / a_std).pow(2).__mul__(0.5)
        # logprob = a_std_log + self.sqrt_2pi_log + delta
        # same as below:
        # from torch.distributions.normal import Normal
        # logprob_noise = Normal(a_avg, a_std).logprob(a_noise)
        # logprob = logprob_noise + (-a_noise_tanh.pow(2) + 1.000001).log()
        # same as below:
        # a_delta = (a_avg - a_noise).pow(2) /(2*a_std.pow(2))
        # logprob_noise = -a_delta - a_std.log() - np.log(np.sqrt(2 * np.pi))
        # logprob = logprob_noise + (-a_noise_tanh.pow(2) + 1.000001).log()
        logprob = action_std_log + self.log_sqrt_2pi + noise.pow(2).__mul__(0.5)  # noise.pow(2) * 0.5
        # 对应原论文附录C中的公式26
        # fix logprob using the derivative of action.tanh()
        logprob += (-a_tan.pow(2) + 1.000001).log()  # fix logprob using the derivative of action.tanh()
        # same as below:
        # epsilon = 1e-6
        # logprob = logprob_noise - (1 - a_noise_tanh.pow(2) + epsilon).log()

        # 对于有多个分量的 action（即多维动作），
        # 整个联合动作的熵应等于 "每个动作分量在各自动作分布中的概率值之积" 的对数值，
        # 即等于 "每个动作分量的概率值之对数值" 的和，
        # 再注意到 logprob 变量的 shape 将会是 (batch样本数, action分量数)
        # 因此我们需对其第2维求和，这才为 sum() 函数传参 dim=1
        # 由于此时的 logprob 变量已经被 element-wise 地加上了针对 tanh 的修正项，
        # 故此处的 sum 操作也实现了原论文公式26中的(从i = 1到D 的求和)，
        # 即将各动作分量的对数概率的tanh修正量求和。
        # self.get_action_logprob() 所返回的 a_tan 和 logprob.sum() 的 batch 维
        # 都要暂时保持不动。等到计算 Loss 的最后一步时才会把这一维取均值，
        # 那时相当于做 minibatch 内所有样本间的平均。
        return a_tan, logprob.sum(1, keepdim=True)
    

class ActorPPO(nn.Module):
    def __init__(self, mid_dim: int, num_layer: int, state_dim: int, action_dim: int):
        super().__init__()
        self.net = build_mlp(mid_dim, num_layer, input_dim=state_dim, output_dim=action_dim)

        # the logarithm (log) of standard deviation (std) of action, it is a trainable parameter
        self.action_std_log = nn.Parameter(torch.zeros((1, action_dim)) - 0.5, requires_grad=True)
        self.log_sqrt_2pi = np.log(np.sqrt(2 * np.pi))

    def forward(self, state: Tensor) -> Tensor:
        return self.net(state).tanh()  # action.tanh()

    def get_action(self, state: Tensor) : # -> tuple(Tensor, Tensor):
        action_avg = self.net(state)
        action_std = self.action_std_log.exp()

        noise = torch.randn_like(action_avg)
        action = action_avg + noise * action_std
        return action, noise

    def get_logprob(self, state: Tensor, action: Tensor) -> Tensor:
        action_avg = self.net(state)
        action_std = self.action_std_log.exp()

        delta = ((action_avg - action) / action_std).pow(2).__mul__(0.5)
        logprob = -(self.action_std_log + self.log_sqrt_2pi + delta)  # new_logprob
        return logprob

    def get_logprob_entropy(self, state: Tensor, action: Tensor): # -> tuple(Tensor, Tensor):
        action_avg = self.net(state)
        action_std = self.action_std_log.exp()

        delta = ((action_avg - action) / action_std).pow(2) * 0.5
        logprob = -(self.action_std_log + self.log_sqrt_2pi + delta).sum(1)  # new_logprob

        dist_entropy = (logprob.exp() * logprob).mean()  # policy entropy
        return logprob, dist_entropy

    def get_old_logprob(self, _action: Tensor, noise: Tensor) -> Tensor:  # noise = action - a_noise
        delta = noise.pow(2).__mul__(0.5)
        return -(self.action_std_log + self.log_sqrt_2pi + delta).sum(1)  # old_logprob

    @staticmethod
    def convert_action_for_env(action: Tensor) -> Tensor:
        return action.tanh()


class CriticPPO(nn.Module):
    def __init__(self, mid_dim: int, num_layer: int, state_dim: int, _action_dim: int):
        super().__init__()
        self.net = build_mlp(mid_dim, num_layer, input_dim=state_dim, output_dim=1)

    def forward(self, state: Tensor) -> Tensor:
        return self.net(state)  # advantage value