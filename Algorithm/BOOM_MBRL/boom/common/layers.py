import torch
import torch.nn as nn
import torch.nn.functional as F
from functorch import combine_state_for_ensemble


class Ensemble(nn.Module):
    """
    Vectorized ensemble of modules.
    """

    def __init__(self, modules, **kwargs):
        super().__init__()
        modules = nn.ModuleList(modules)
        fn, params, _ = combine_state_for_ensemble(modules)
        self.vmap = torch.vmap(
            fn, in_dims=(0, 0, None), randomness="different", **kwargs
        )
        self.params = nn.ParameterList([nn.Parameter(p) for p in params])
        self._repr = str(modules)

    def forward(self, *args, **kwargs):
        return self.vmap([p for p in self.params], (), *args, **kwargs)

    def __repr__(self):
        return "Vectorized " + self._repr


class ShiftAug(nn.Module):
    """
    Random shift image augmentation.
    Adapted from https://github.com/facebookresearch/drqv2
    """

    def __init__(self, pad=3):
        super().__init__()
        self.pad = pad

    def forward(self, x):
        x = x.float()
        n, _, h, w = x.size()
        assert h == w
        padding = tuple([self.pad] * 4)
        x = F.pad(x, padding, "replicate")
        eps = 1.0 / (h + 2 * self.pad)
        arange = torch.linspace(
            -1.0 + eps, 1.0 - eps, h + 2 * self.pad, device=x.device, dtype=x.dtype
        )[:h]
        arange = arange.unsqueeze(0).repeat(h, 1).unsqueeze(2)
        base_grid = torch.cat([arange, arange.transpose(1, 0)], dim=2)
        base_grid = base_grid.unsqueeze(0).repeat(n, 1, 1, 1)
        shift = torch.randint(
            0, 2 * self.pad + 1, size=(n, 1, 1, 2), device=x.device, dtype=x.dtype
        )
        shift *= 2.0 / (h + 2 * self.pad)
        grid = base_grid + shift
        return F.grid_sample(x, grid, padding_mode="zeros", align_corners=False)


class PixelPreprocess(nn.Module):
    """
    Normalizes pixel observations to [-0.5, 0.5].
    """

    def __init__(self):
        super().__init__()

    def forward(self, x):
        return x.div_(255.0).sub_(0.5)


class SimNorm(nn.Module):
    """
    Simplicial normalization.
    Adapted from https://arxiv.org/abs/2204.00616.
    """

    def __init__(self, cfg):
        super().__init__()
        self.dim = cfg.simnorm_dim
        self.action_dim = cfg.action_dim

    def forward(self, x):
        if self.action_dim >= 24 and self.action_dim <= 48:
            return x
        else:
            shp = x.shape
            x = x.view(*shp[:-1], -1, self.dim)
            x = F.softmax(x, dim=-1)
            return x.view(*shp)
    def __repr__(self):
        return f"SimNorm(dim={self.dim})"
    
class Tanh(nn.Module):
    """
    Tanh activation function.
    """
    def __init__(self, cfg):
        super().__init__()

    def forward(self, x):
        return torch.tanh(x)

class NormedLinear(nn.Linear):
    """
    Linear layer with LayerNorm, activation, and optionally dropout.
    """

    def __init__(self, *args, dropout=0.0, act=nn.Mish(inplace=True), **kwargs):
        super().__init__(*args, **kwargs)
        self.ln = nn.LayerNorm(self.out_features)
        self.act = act
        self.dropout = nn.Dropout(dropout, inplace=True) if dropout else None

    def forward(self, x):
        x = super().forward(x)
        if self.dropout:
            x = self.dropout(x)
        return self.act(self.ln(x))

    def __repr__(self):
        repr_dropout = f", dropout={self.dropout.p}" if self.dropout else ""
        return (
            f"NormedLinear(in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"bias={self.bias is not None}{repr_dropout}, "
            f"act={self.act.__class__.__name__})"
        )


def mlp(in_dim, mlp_dims, out_dim, act=None, dropout=0.0):
    """
    Basic building block.
    MLP with LayerNorm, Mish activations, and optionally dropout.
    """
    if isinstance(mlp_dims, int):
        mlp_dims = [mlp_dims]
    dims = [in_dim] + mlp_dims + [out_dim]
    mlp = nn.ModuleList()
    for i in range(len(dims) - 2):
        mlp.append(NormedLinear(dims[i], dims[i + 1], dropout=dropout * (i == 0)))
    mlp.append(
        NormedLinear(dims[-2], dims[-1], act=act)
        if act
        else nn.Linear(dims[-2], dims[-1])
    )
    return nn.Sequential(*mlp)


def conv(in_shape, num_channels, act=None):
    """
    Basic convolutional encoder with raw image observations.
    4 layers of convolution with ReLU activations, followed by a linear layer.
    """
    assert in_shape[-1] == 64  # assumes rgb observations to be 64x64
    layers = [
        ShiftAug(),
        PixelPreprocess(),
        nn.Conv2d(in_shape[0], num_channels, 7, stride=2),
        nn.ReLU(inplace=True),
        nn.Conv2d(num_channels, num_channels, 5, stride=2),
        nn.ReLU(inplace=True),
        nn.Conv2d(num_channels, num_channels, 3, stride=2),
        nn.ReLU(inplace=True),
        nn.Conv2d(num_channels, num_channels, 3, stride=1),
        nn.Flatten(),
    ]
    if act:
        layers.append(act)
    return nn.Sequential(*layers)


# def enc(cfg, out={}):
#     """
#     Returns a dictionary of encoders for each observation in the dict.
#     """
#     out['state'] = mlp(
#         cfg.obs_shape['state'][0] + cfg.task_dim,
#         max(cfg.num_enc_layers - 1, 1) * [cfg.enc_dim],
#         cfg.latent_dim,
#         act=SimNorm(cfg),
#     )
#     return nn.ModuleDict(out)

class XtMaCNN(nn.Module):
	'''
	Inspired by https://github.com/xtma/pytorch_car_caring
	'''

	def __init__(self, observation_space, features_dim=256, states_neurons=[256]):
		super().__init__()
		self.features_dim = features_dim

		self.cnn = nn.Sequential(
				nn.Conv2d(3, 16, kernel_size=7, stride=2), # 61
				nn.ReLU(),
				nn.Conv2d(16, 32, kernel_size=5, stride=2), # 29
				nn.ReLU(),
				nn.Conv2d(32, 64, kernel_size=5, stride=2), # 13
				nn.ReLU(),
				nn.Conv2d(64, 128, kernel_size=3, stride=2), # 6
				nn.ReLU(),
				nn.Conv2d(128, 256, kernel_size=3, stride=2), # 2
				nn.ReLU(),
				nn.Flatten(),
			)
		# Compute shape by doing one forward pass
		with torch.no_grad():
			n_flatten = 1024

		self.linear = nn.Sequential(nn.Linear(n_flatten+states_neurons[-1], 512), nn.ReLU(),
									nn.Linear(512, features_dim), nn.ReLU())

		states_neurons = [observation_space['state'][0]] + states_neurons
		self.state_linear = []
		for i in range(len(states_neurons)-1):
			self.state_linear.append(nn.Linear(states_neurons[i], states_neurons[i+1]))
			self.state_linear.append(nn.ReLU())
		self.state_linear = nn.Sequential(*self.state_linear)

		self.apply(self._weights_init)

	@staticmethod
	def _weights_init(m):
		if isinstance(m, nn.Conv2d):
			nn.init.xavier_uniform_(m.weight, gain=nn.init.calculate_gain('relu'))
			nn.init.constant_(m.bias, 0.1)

	def forward(self, obs):
		image = obs['image'].clone() / 255.0 - 0.5
		state = obs['state'].clone()

		if image.ndim == 3:
			h,w,c = image.shape
			state = state.unsqueeze(0)
			image = image.unsqueeze(0)
		elif image.ndim == 5:
			l,b,h,w,c = image.shape
			state = state.reshape(-1, state.shape[2])
			image = image.reshape(-1, h, w, c)
		x = self.cnn(image.permute(0,3,1,2))  # to NCHW
		latent_state = self.state_linear(state)
		x = torch.cat((x, latent_state), dim=1)
		x = self.linear(x)
		if obs['image'].ndim == 5:
			x = x.reshape(l, b, -1)
		return x

def enc(cfg, out={}):
	"""
	Returns a dictionary of encoders for each observation in the dict.
	"""
	if len(cfg.obs_shape.keys()) > 1 and 'image' in cfg.obs_shape.keys():
		return XtMaCNN(cfg.obs_shape, features_dim=cfg.latent_dim, states_neurons=[256,256])
	else:
		for k in cfg.obs_shape.keys():
			if k == 'state':
				out[k] = mlp(cfg.obs_shape[k][0] + cfg.task_dim, max(cfg.num_enc_layers-1, 1)*[cfg.enc_dim], cfg.latent_dim, act=SimNorm(cfg))
			elif k == 'image':
				out[k] = conv()
			else:
				raise NotImplementedError(f"Encoder for observation type {k} not implemented.")
		return nn.ModuleDict(out)
