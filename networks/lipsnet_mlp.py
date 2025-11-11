import torch
import torch.nn as nn
import torch.nn.functional as F
from functorch import jacrev, vmap
import numpy as np
from torch import distributions as torchd
from networks.init_weight import weight_init, uniform_weight_init
from utils.action_dist import *

def backward_hook(module, gout):
    if not isinstance(module.regularization_loss, int):
        module.regularization_loss.backward(retain_graph=True)
        module.regularization_loss = 0
    return gout

class Actor_MLP(nn.Module):
    def __init__(
        self,
        inp_dim,
        shape,
        layers,
        units,
        act="SiLU",
        norm=True,
        dist="normal",
        std=1.0,
        min_std=0.1,
        max_std=1.0,
        absmax=None,
        outscale=1.0,
        device="cuda",
        name="NoName",
    ):
        super(Actor_MLP, self).__init__()
        self._shape = (shape,) if isinstance(shape, int) else shape
        if self._shape is not None and len(self._shape) == 0:
            self._shape = (1,)
        act = getattr(torch.nn, act)
        self._std = std if isinstance(std, str) else torch.tensor((std,), device=device)
        self._min_std = min_std
        self._max_std = max_std
        self._absmax = absmax
        self._device = device
        self._outscale = outscale
        self._inp_dim = inp_dim
        self.layers = nn.Sequential()
        for i in range(layers):
            self.layers.add_module(
                f"{name}_linear{i}", nn.Linear(inp_dim, units, bias=False)
            )
            if norm:
                self.layers.add_module(
                    f"{name}_norm{i}", nn.LayerNorm(units, eps=1e-03)
                )
            self.layers.add_module(f"{name}_act{i}", act())
            if i == 0:
                inp_dim = units
        self.layers.add_module(f"{name}_linear{layers}", nn.Linear(inp_dim, np.prod(self._shape)))
        self.layers[:-1].apply(weight_init)
        self.layers[-1].apply(uniform_weight_init(outscale))
        if self._std == "learned":
            assert dist in ("tanh_normal", "normal", "trunc_normal", "huber"), dist
            self.std_layer = nn.Linear(units, np.prod(self._shape))
            self.std_layer.apply(uniform_weight_init(outscale))
        
        self.obs_len = 8
        self.enable_fft_2d = True
        self.norm_layer_type = "layer_norm"
        self._kernel_scale = 0.02
        self.lambda_h = 0.04
        self.lambda_k = 0.1
        if self.enable_fft_2d:
            if self.norm_layer_type == "batch_norm":
                self.norm_layer = nn.BatchNorm1d(self._inp_dim).to(self._device)
            elif self.norm_layer_type == "layer_norm":
                self.norm_layer = nn.LayerNorm(self._inp_dim).to(self._device)
            self.filter_kernel = nn.Parameter(torch.cat([
                torch.ones(self.obs_len, self._inp_dim//2 + 1, 1, dtype=torch.float32),
                torch.randn(self.obs_len, self._inp_dim//2 + 1, 1,  dtype=torch.float32) * self._kernel_scale],
                dim=2
            )).to(self._device)
        else:
            self.filter_kernel = nn.Parameter(torch.cat([
                torch.ones(self.obs_len//2 + 1, self._inp_dim, 1, dtype=torch.float32),
                torch.randn(self.obs_len//2 + 1, self._inp_dim, 1, dtype=torch.float32) * self._kernel_scale],
                dim=2
            )).to(self._device)
        self.jacobian_fn = torch.vmap(torch.func.jacrev(self.layers))
        self.regularization_loss = 0
 

    def forward(self, features, dtype=None, training=False):
        x = features        
        x_dim = len(x.shape)
        if x_dim == 2:
            bt, dim = x.shape
        elif x_dim == 3:
            b, t, dim = x.shape
        assert dim == self._inp_dim, "input dim error"
        if x_dim == 2 and bt < 8:
            x = x.unsqueeze(0)
        else:
            x = x.reshape(-1, self.obs_len, self._inp_dim)

        x = self.fft_2d(x)
        
        # if need store regularization loss
        if training and x.requires_grad:
            x = x[...,-1,:]
            # calcute jac matrix
            jacobi = self.jacobian_fn(x.detach())
            # jacobi.dim: (x.shape[0], f_out.shape[1], x.shape[1])
            #             (batch     , f output dim  , x intput dim)
            # calcute jac norm
            norm = torch.norm(jacobi, 2, dim=(1,2)).unsqueeze(1)
            return self.lambda_h * (self.filter_kernel ** 2).mean() \
                                      + self.lambda_k * norm.mean()
            # self.regularization_loss += self.loss_lambda * self.filter_kernel.abs().sum()
        else:
            if x.shape[0] == 1:
                x = x[0][-1,None]
            elif x_dim == 3:
                x = x.reshape(b, t, dim)
            else:
                x = x.reshape(-1, dim)

            out = self.layers[:-1](x)
            mean = self.layers[-1](out)
            if self._std == "learned":
                std = self.std_layer(out)
            else:
                std = self._std
            return self.dist(mean, std, self._shape)

    def reset(self):
        self.layers[:-1].apply(weight_init)
        self.layers[-1].apply(uniform_weight_init(self._outscale))
        if self._std == "learned":
            self.std_layer.apply(uniform_weight_init(self._outscale))

        self.filter_kernel = nn.Parameter(torch.cat([
                torch.ones(self.obs_len, self._inp_dim//2 + 1, 1, dtype=torch.float32),
                torch.randn(self.obs_len, self._inp_dim//2 + 1, 1, dtype=torch.float32) * self._kernel_scale],
                dim=2
            )).to(self._device)
        
        self.jacobian_fn = torch.vmap(torch.func.jacrev(self.layers))
        self.regularization_loss = 0
        
        # 
        #     self.filter_kernel = nn.Parameter(torch.cat([
        #         torch.ones(self.obs_len, self._inp_dim//2 + 1, 1, dtype=torch.float32),
        #         torch.randn(self.obs_len, self._inp_dim//2 + 1, 1, dtype=torch.float32) * self._kernel_scale],
        #         dim=2
        #     )).to(self._device)
        # else:
        #     self.filter_kernel = nn.Parameter(torch.cat([
        #         torch.ones(self.obs_len//2 + 1, self._inp_dim, 1, dtype=torch.float32),
        #         torch.randn(self.obs_len//2 + 1, self._inp_dim, 1, dtype=torch.float32) * self._kernel_scale],
        #         dim=2
        #     )).to(self._device)
        
        # self.jacobian_fn = torch.vmap(torch.func.jacrev(self.layers))
        # self.regularization_loss = 0

    def fft_2d(self, x):
        """
        对输入数据x进行2维快速傅里叶变换（FFT）处理，并加上可学习的频域滤波器核。
        包含归一化，正向2D FFT，加权滤波，反向2D FFT，还原时域特征。
        """
        # 如果使用batch_norm，则先将输入reshape并归一化，再恢复原形状
        if self.norm_layer_type == "batch_norm":
            # x.reshape(-1, self._inp_dim)：将x合并前面所有维，只保留最后一个输入特征维，方便批归一化
            # self.norm_layer(x ...)：对上述shape的数据进行BatchNorm1d归一化
            # .reshape(x.shape)：归一化后还原为原始的多维形状
            x = self.norm_layer(x.reshape(-1, self._inp_dim)).reshape(x.shape)
        # 如果使用layer_norm，则直接对x做LayerNorm
        elif self.norm_layer_type == "layer_norm":
            x = self.norm_layer(x)
        # 对数据x做2维FFT变换，得到频域表示
        # s=(self.obs_len, self._inp_dim)指定FFT的shape，dim=(1,2)表示对第1、2维做FFT
        # norm='ortho'使用正交归一化
        x_f = torch.fft.rfft2(x, s=(self.obs_len, self._inp_dim), dim=(1, 2), norm='ortho')
        # 将可学习的滤波核参数(filter_kernel)转换为复数类型，用于与FFT结果相乘
        kernal = torch.view_as_complex(self.filter_kernel)
        # 频域相乘，实现带通/滤波效果
        x_f = x_f * kernal
        # 反向FFT，将加权频域数据还原回时域
        x_f = torch.fft.irfft2(x_f, s=(self.obs_len, self._inp_dim), dim=(1, 2), norm='ortho')
        # 返回处理后的时域特征
        return x_f

    def fft_1d(self, x):
        x_f = torch.fft.rfft(x, n=self.obs_len, dim=1, norm='ortho')
        kernal = torch.view_as_complex(self.filter_kernel)
        x_f = x_f * kernal
        x_f = torch.fft.irfft(x_f, n=self.obs_len, dim=1, norm='ortho')
        return x_f

    def dist(self, mean, std, shape):
        std = (self._max_std - self._min_std) * torch.sigmoid(
            std + 2.0
        ) + self._min_std
        dist = torchd.normal.Normal(torch.tanh(mean), std)
        dist = ContDist(
            torchd.independent.Independent(dist, 1), absmax=self._absmax
        )
        return dist

