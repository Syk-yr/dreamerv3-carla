"""Bit-exact standalone PyTorch loader and inference core for frozen HR-v2 checkpoints (e.g. 15004.pt).

Mirrors ``/root/HR/net/{models,networks,b2d}.py`` with exact layer names so ``15004.pt`` loads
strictly without importing ``kornia``, ``gym``, or ``stable_baselines3``.
"""
import json
import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import torch
from torch import nn
import torch.nn.functional as F
from torch import distributions as torchd


def symlog(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log(torch.abs(x) + 1.0)


def symexp(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * (torch.exp(torch.abs(x)) - 1.0)


class Conv2dSame(nn.Conv2d):
    def calc_same_pad(self, i: int, k: int, s: int, d: int) -> int:
        return max((math.ceil(i / s) - 1) * s + (k - 1) * d + 1 - i, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ih, iw = x.size()[-2:]
        pad_h = self.calc_same_pad(ih, self.kernel_size[0], self.stride[0], self.dilation[0])
        pad_w = self.calc_same_pad(iw, self.kernel_size[1], self.stride[1], self.dilation[1])
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, [pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2])
        return F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)


class ChLayerNorm(nn.Module):
    def __init__(self, ch: int, eps: float = 1e-3):
        super().__init__()
        self.norm = nn.LayerNorm(ch, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class GRUCell(nn.Module):
    def __init__(self, inp_size: int, size: int, norm: bool = True, update_bias: float = -1.0):
        super().__init__()
        self._size = size
        self._update_bias = update_bias
        self._layer = nn.Linear(inp_size + size, 3 * size, bias=False)
        self._norm = nn.LayerNorm(3 * size, eps=1e-3) if norm else None

    def forward(self, inputs: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        parts = self._layer(torch.cat([inputs, state], dim=-1))
        if self._norm is not None:
            parts = self._norm(parts)
        reset, cand, update = torch.split(parts, [self._size] * 3, dim=-1)
        reset = torch.sigmoid(reset)
        cand = torch.tanh(reset * cand)
        update = torch.sigmoid(update + self._update_bias)
        return update * cand + (1.0 - update) * state


class HRConvEncoder(nn.Module):
    def __init__(
        self,
        input_shape: Tuple[int, int, int] = (128, 128, 18),
        depth: int = 32,
        kernel_size: int = 4,
        minres: int = 4,
    ):
        super().__init__()
        h, w, input_ch = input_shape
        layers = []
        n_layers = int(math.log2(h) - math.log2(minres))
        for i in range(n_layers):
            in_dim = input_ch if i == 0 else (2 ** (i - 1)) * depth
            out_dim = (2 ** i) * depth
            layers.append(Conv2dSame(in_dim, out_dim, kernel_size=kernel_size, stride=2, bias=False))
            layers.append(ChLayerNorm(out_dim))
            layers.append(nn.SiLU())
            h, w = h // 2, w // 2
        self.outdim = out_dim * h * w
        self.layers = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = obs.reshape((-1,) + tuple(obs.shape[-3:])).permute(0, 3, 1, 2)
        x = self.layers(x)
        x = x.reshape(x.shape[0], -1)
        return x.reshape(list(obs.shape[:-3]) + [x.shape[-1]])


class HRMLP(nn.Module):
    def __init__(
        self,
        inp_dim: int,
        out_dim: Optional[int],
        num_layers: int = 2,
        units: int = 512,
        symlog_inputs: bool = False,
    ):
        super().__init__()
        self._symlog_inputs = symlog_inputs
        layers = []
        d = inp_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(d, units, bias=False))
            layers.append(nn.LayerNorm(units, eps=1e-3))
            layers.append(nn.SiLU())
            d = units
        self.layers = nn.Sequential(*layers)
        self.mean_layer = nn.Linear(d, out_dim) if out_dim is not None else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._symlog_inputs:
            x = symlog(x)
        h = self.layers(x)
        return self.mean_layer(h) if self.mean_layer is not None else h


class HRMultiEncoder(nn.Module):
    def __init__(
        self,
        bev_shape: Tuple[int, int, int] = (128, 128, 18),
        state_dim: int = 10,
        cnn_depth: int = 32,
        kernel_size: int = 4,
        minres: int = 4,
        mlp_layers: int = 2,
        mlp_units: int = 512,
        symlog_inputs: bool = True,
    ):
        super().__init__()
        self._cnn = HRConvEncoder(bev_shape, cnn_depth, kernel_size, minres)
        self._mlp = HRMLP(state_dim, None, mlp_layers, mlp_units, symlog_inputs=symlog_inputs)
        self.outdim = self._cnn.outdim + mlp_units

    def forward(self, image: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        return torch.cat([self._cnn(image), self._mlp(state)], dim=-1)


class HRRSSM(nn.Module):
    """Exact HR-v2 discrete RSSM (deter=512, stoch=32x32, feat=1536, embed=8704)."""

    def __init__(
        self,
        stoch: int = 32,
        deter: int = 512,
        hidden: int = 512,
        discrete: int = 32,
        num_actions: int = 2,
        embed: int = 8704,
        unimix_ratio: float = 0.01,
        cont_stoch_size: int = 32,
    ):
        super().__init__()
        self._stoch = stoch
        self._deter = deter
        self._hidden = hidden
        self._discrete = discrete
        self._unimix_ratio = float(unimix_ratio)
        self._embed = embed
        self.feat_size = stoch * discrete + deter

        self._inp_layers = nn.Sequential(
            nn.Linear(stoch * discrete + num_actions, hidden, bias=False),
            nn.LayerNorm(hidden, eps=1e-3),
            nn.SiLU(),
        )
        self._cell = GRUCell(hidden, deter, norm=True)
        self._img_out_layers = nn.Sequential(
            nn.Linear(deter, hidden, bias=False),
            nn.LayerNorm(hidden, eps=1e-3),
            nn.SiLU(),
        )
        self._obs_out_layers = nn.Sequential(
            nn.Linear(deter + embed, hidden, bias=False),
            nn.LayerNorm(hidden, eps=1e-3),
            nn.SiLU(),
        )
        self._ims_stat_layer = nn.Linear(hidden, stoch * discrete)
        self._obs_stat_layer = nn.Linear(hidden, stoch * discrete)
        self._cont_feat_layers = nn.Sequential(nn.Linear(self.feat_size, cont_stoch_size, bias=False))
        self.W = nn.Parameter(torch.zeros((1, deter)))

    def _unimix_probs(self, logit: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logit, dim=-1)
        if self._unimix_ratio > 0.0:
            probs = probs * (1.0 - self._unimix_ratio) + self._unimix_ratio / probs.shape[-1]
        return probs

    def _mode_straight_through(self, logit: torch.Tensor, straight_through_probs: bool = True) -> torch.Tensor:
        probs = self._unimix_probs(logit)
        idx = torch.argmax(probs, dim=-1)
        one_hot = F.one_hot(idx, num_classes=self._discrete).to(logit.dtype)
        if straight_through_probs and logit.requires_grad:
            return one_hot.detach() + (probs - probs.detach())
        return one_hot

    def _sample_straight_through(self, logit: torch.Tensor) -> torch.Tensor:
        probs = self._unimix_probs(logit)
        dist = torchd.OneHotCategorical(probs=probs)
        sample = dist.sample().to(logit.dtype)
        return sample + (probs - probs.detach())

    def get_dist(self, state: Dict[str, torch.Tensor]) -> torchd.Independent:
        probs = self._unimix_probs(state["logit"].float())
        return torchd.Independent(torchd.Categorical(probs=probs), 1)

    def get_feat(self, state: Dict[str, torch.Tensor]) -> torch.Tensor:
        stoch = state["stoch"]
        stoch = stoch.reshape(list(stoch.shape[:-2]) + [self._stoch * self._discrete])
        return torch.cat([stoch, state["deter"]], dim=-1)

    def initial(self, batch_size: int, device: Optional[torch.device] = None) -> Dict[str, torch.Tensor]:
        dev = device if device is not None else self.W.device
        deter = torch.tanh(self.W).to(dev).repeat(batch_size, 1)
        x = self._img_out_layers(deter)
        logit = self._ims_stat_layer(x).reshape(batch_size, self._stoch, self._discrete)
        stoch = self._mode_straight_through(logit, straight_through_probs=False)
        return {"deter": deter, "stoch": stoch, "logit": logit}

    def img_step(
        self,
        prev_state: Dict[str, torch.Tensor],
        prev_action: torch.Tensor,
        *,
        sample: bool = False,
        straight_through: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Prior transition p_phi(z_t | h_t), fully differentiable w.r.t. prev_state & prev_action."""
        act = prev_action * (1.0 / torch.clamp(torch.abs(prev_action), min=1.0)).detach()
        prev_stoch = prev_state["stoch"]
        prev_stoch_flat = prev_stoch.reshape(list(prev_stoch.shape[:-2]) + [self._stoch * self._discrete])
        x = torch.cat([prev_stoch_flat, act], dim=-1)
        x = self._inp_layers(x)
        deter = self._cell(x, prev_state["deter"])
        h_out = self._img_out_layers(deter)
        logit = self._ims_stat_layer(h_out).reshape(list(h_out.shape[:-1]) + [self._stoch, self._discrete])
        stoch = self._sample_straight_through(logit) if sample else self._mode_straight_through(logit, straight_through)
        return {"stoch": stoch, "deter": deter, "logit": logit}

    def obs_step(
        self,
        prev_state: Dict[str, torch.Tensor],
        prev_action: torch.Tensor,
        embed: torch.Tensor,
        is_first: torch.Tensor,
        *,
        sample: bool = False,
        straight_through: bool = True,
    ) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]:
        """Posterior Bayesian update q(z_t | h_t, e_t) following HR-v2 exact semantics."""
        act = prev_action * (1.0 / torch.clamp(torch.abs(prev_action), min=1.0)).detach()
        state_in = prev_state
        if torch.any(is_first > 0):
            first = is_first.to(act.dtype).unsqueeze(-1)
            act = act * (1.0 - first)
            init = self.initial(act.shape[0], device=act.device)
            state_in = {}
            for k, val in prev_state.items():
                fr = first.reshape(first.shape + (1,) * (val.ndim - first.ndim))
                state_in[k] = val * (1.0 - fr) + init[k] * fr

        prior = self.img_step(state_in, act, sample=sample, straight_through=straight_through)
        x = torch.cat([prior["deter"], embed], dim=-1)
        x = self._obs_out_layers(x)
        logit = self._obs_stat_layer(x).reshape(list(x.shape[:-1]) + [self._stoch, self._discrete])
        stoch = self._sample_straight_through(logit) if sample else self._mode_straight_through(logit, straight_through)
        post = {"stoch": stoch, "deter": prior["deter"], "logit": logit}
        return post, prior

    def posterior_from_prior(
        self,
        prior: Dict[str, torch.Tensor],
        embed: torch.Tensor,
        *,
        sample: bool = False,
        straight_through: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Update posterior directly from a pre-propagated prior state and observation embed."""
        x = torch.cat([prior["deter"], embed], dim=-1)
        x = self._obs_out_layers(x)
        logit = self._obs_stat_layer(x).reshape(list(x.shape[:-1]) + [self._stoch, self._discrete])
        stoch = self._sample_straight_through(logit) if sample else self._mode_straight_through(logit, straight_through)
        return {"stoch": stoch, "deter": prior["deter"], "logit": logit}


class HRActionHead(nn.Module):
    def __init__(self, inp_dim: int = 1536, size: int = 2, layers: int = 2, units: int = 512):
        super().__init__()
        self._size = size
        pre = []
        d = inp_dim
        for _ in range(layers):
            pre.append(nn.Linear(d, units, bias=False))
            pre.append(nn.LayerNorm(units, eps=1e-3))
            pre.append(nn.SiLU())
            d = units
        self._pre_layers = nn.Sequential(*pre)
        self._dist_layer = nn.Linear(units, 2 * size)

    def mode(self, feat: torch.Tensor) -> torch.Tensor:
        x = self._dist_layer(self._pre_layers(feat))
        mean, _ = torch.split(x, [self._size, self._size], dim=-1)
        return torch.tanh(mean)


def make_b2d_head(feat_size: int = 1536) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(feat_size + 1, 128, bias=False),
        nn.LayerNorm(128, eps=1e-3),
        nn.SiLU(),
        nn.Linear(128, 9),
    )


def b2d_predict(
    head: nn.Module,
    feat: torch.Tensor,
    lengths: Optional[torch.Tensor] = None,
    *,
    return_logits: bool = False,
    horizons: Sequence[int] = (5, 10, 15, 30),
) -> torch.Tensor:
    """Bit-exact replica of ``/root/HR/net/b2d.py:predict``."""
    hs = tuple(int(h) for h in horizons)
    horizons_sel = [h for h in hs if h <= feat.shape[1]]
    if not horizons_sel:
        horizons_sel = [feat.shape[1]]
    requested = feat.new_tensor(horizons_sel).expand(len(feat), -1)
    steps = requested.long() if lengths is None else lengths.clamp_min(1)
    index = (steps - 1).unsqueeze(-1)
    k = torch.arange(1, feat.size(1) + 1, device=feat.device, dtype=feat.dtype).expand(len(feat), -1)
    summary = 0.5 * (feat.cumsum(1) / k.unsqueeze(-1) + feat)
    end = summary.gather(1, index.expand(-1, -1, feat.size(-1)))
    times = torch.cat((k, requested), 1) / float(hs[-1])
    features = torch.cat((summary, end), 1)
    raw = head(torch.cat((features, times.unsqueeze(-1)), -1)).float()
    peak = raw[:, : feat.size(1), :4].cummax(1).values
    risk = peak.gather(1, index.expand(-1, -1, 4))
    logits = torch.cat((risk, raw[:, feat.size(1) :, 4:]), -1)
    return logits if return_logits else logits.sigmoid()


def b2d_score_segments(
    head: nn.Module,
    feat: torch.Tensor,
    batch: int,
    modes: int,
    *,
    horizons: Sequence[int] = (5, 10, 15, 30),
    weights: Sequence[float] = (0.15, 0.20, 0.30, 0.35),
    has_traffic: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Bit-exact replica of ``/root/HR/net/b2d.py:score_segments``."""
    y = b2d_predict(head, feat, horizons=horizons).reshape(batch, modes, -1, 9)
    ref = y.new_zeros(batch) if has_traffic is None else torch.as_tensor(has_traffic, device=y.device, dtype=y.dtype)
    ref = ref.reshape(batch, 1, 1)
    gate = (1.0 - y[..., :4].amax(dim=(-2, -1))).square()
    danger, progress, _, efficiency, comfort = y[..., 4:].unbind(-1)
    utility = (0.6 * progress + 0.1 * ref * efficiency + 0.2 * (1.0 - danger) + 0.1 * comfort) / (0.9 + 0.1 * ref)
    w = y.new_tensor(weights[: utility.shape[-1]])
    score = gate * ((utility * w).sum(-1) / w.sum())
    return {
        "score": score,
        "b2d_scores": gate[..., None] * utility,
        "b2d_predictions": y,
        "b2d_traffic": ref.reshape(batch),
    }


class HRv2WorldModelCore(nn.Module):
    """Frozen HR-v2 Teacher World Model + Critic + B2D Heads.

    Exposes exact ``encoder``, ``dynamics``, ``heads.{reward,cont,risk,b2d}``,
    ``value`` (Critic ``ImagBehavior.value``), and ``actor`` loaded strictly from ``15004.pt``.
    """

    def __init__(
        self,
        *,
        bev_channels: int = 18,
        bev_size: int = 128,
        state_dim: int = 10,
        deter: int = 512,
        stoch: int = 32,
        discrete: int = 32,
        hidden: int = 512,
        units: int = 512,
        num_actions: int = 2,
        unimix_ratio: float = 0.01,
        discount: float = 0.997,
        b2d_horizons: Sequence[int] = (5, 10, 15, 30),
        b2d_weights: Sequence[float] = (0.15, 0.20, 0.30, 0.35),
        risk_horizon: int = 15,
    ):
        super().__init__()
        self.discount = float(discount)
        self.b2d_horizons = tuple(int(h) for h in b2d_horizons)
        self.b2d_weights = tuple(float(w) for w in b2d_weights)
        self.risk_tau = max(1.0, float(risk_horizon) / 2.0)

        self.encoder = HRMultiEncoder(
            bev_shape=(bev_size, bev_size, bev_channels),
            state_dim=state_dim,
            cnn_depth=32,
            kernel_size=4,
            minres=4,
            mlp_layers=2,
            mlp_units=units,
            symlog_inputs=True,
        )
        self.dynamics = HRRSSM(
            stoch=stoch,
            deter=deter,
            hidden=hidden,
            discrete=discrete,
            num_actions=num_actions,
            embed=self.encoder.outdim,
            unimix_ratio=unimix_ratio,
        )
        feat_size = self.dynamics.feat_size
        self.heads = nn.ModuleDict(
            {
                "reward": HRMLP(feat_size, 255, num_layers=2, units=units),
                "cont": HRMLP(feat_size, 1, num_layers=2, units=units),
                "risk": HRMLP(feat_size, 255, num_layers=2, units=units),
                "b2d": make_b2d_head(feat_size),
            }
        )
        self.value = HRMLP(feat_size, 255, num_layers=2, units=units)
        self.actor = HRActionHead(feat_size, num_actions, layers=2, units=units)
        self.register_buffer("symlog_buckets", torch.linspace(-20.0, 20.0, steps=255), persistent=False)

    def _disc_mean(self, logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits.float(), dim=-1)
        buckets = self.symlog_buckets.to(device=logits.device, dtype=torch.float32)
        return symexp((probs * buckets).sum(dim=-1))

    def preprocess_bev(self, image_hwc: torch.Tensor) -> torch.Tensor:
        """Normalize uint8 [0, 255] or float [0, 255] channel-last BEV to [-0.5, +0.5]."""
        x = image_hwc.float()
        if image_hwc.dtype == torch.uint8 or (x.numel() > 0 and x.max() > 1.5):
            x = x / 255.0 - 0.5
        return x

    def encode_bev(self, image_hwc: torch.Tensor, state_10d: torch.Tensor) -> torch.Tensor:
        return self.encoder(self.preprocess_bev(image_hwc), state_10d.float())

    def predict_reward(self, feat: torch.Tensor) -> torch.Tensor:
        return self._disc_mean(self.heads["reward"](feat))

    def predict_cont(self, feat: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.heads["cont"](feat).float()).squeeze(-1)

    def predict_risk_steps(self, feat: torch.Tensor) -> torch.Tensor:
        return self._disc_mean(self.heads["risk"](feat))

    def predict_risk_prob(self, feat: torch.Tensor) -> torch.Tensor:
        steps = self.predict_risk_steps(feat).clamp_min(0.0)
        return torch.exp(-steps / self.risk_tau)

    def predict_value(self, feat: torch.Tensor) -> torch.Tensor:
        """Exact Critic ``ImagBehavior.value(feat).mode()`` (100% locked to HR teacher)."""
        return self._disc_mean(self.value(feat))

    def predict_b2d(
        self,
        feat_seq: torch.Tensor,
        lengths: Optional[torch.Tensor] = None,
        *,
        return_logits: bool = False,
        horizons: Optional[Sequence[int]] = None,
    ) -> torch.Tensor:
        hs = self.b2d_horizons if horizons is None else horizons
        return b2d_predict(self.heads["b2d"], feat_seq, lengths, return_logits=return_logits, horizons=hs)

    def score_b2d_segments(
        self,
        feat_seq: torch.Tensor,
        batch: int,
        modes: int,
        has_traffic: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        return b2d_score_segments(
            self.heads["b2d"],
            feat_seq,
            batch,
            modes,
            horizons=self.b2d_horizons,
            weights=self.b2d_weights,
            has_traffic=has_traffic,
        )

    def load_hr_checkpoint(self, ckpt_path: str, strict: bool = True) -> Dict[str, int]:
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        mapped: Dict[str, torch.Tensor] = {}
        for k, v in raw.items():
            if k.startswith("_wm.encoder."):
                mapped[k[len("_wm.") :]] = v
            elif k.startswith("_wm.dynamics."):
                mapped[k[len("_wm.") :]] = v
            elif k.startswith("_wm.heads."):
                mapped[k[len("_wm.") :]] = v
            elif k.startswith("_task_behavior.value."):
                mapped[k[len("_task_behavior.") :]] = v
            elif k.startswith("_task_behavior.actor."):
                mapped[k[len("_task_behavior.") :]] = v
        missing, unexpected = self.load_state_dict(mapped, strict=strict)
        return {"loaded": len(mapped), "missing": len(missing), "unexpected": len(unexpected)}


def load_hr_v2_teacher(
    ckpt_path: Optional[str] = None,
    config_path: Optional[str] = None,
    *,
    device: Optional[torch.device] = None,
    freeze: bool = True,
) -> HRv2WorldModelCore:
    """Instantiate ``HRv2WorldModelCore`` from ``config.json`` + ``15004.pt`` (or default HR-v2 spec)."""
    cfg: Dict = {}
    if config_path is not None and Path(config_path).is_file():
        cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    core = HRv2WorldModelCore(
        bev_channels=18,
        bev_size=int(cfg.get("size", [128, 128])[0]),
        state_dim=10,
        deter=int(cfg.get("dyn_deter", 512)),
        stoch=int(cfg.get("dyn_stoch", 32)),
        discrete=int(cfg.get("dyn_discrete", 32)),
        hidden=int(cfg.get("dyn_hidden", 512)),
        units=int(cfg.get("units", 512)),
        num_actions=2,
        unimix_ratio=float(cfg.get("unimix_ratio", 0.01)),
        discount=float(cfg.get("discount", 0.997)),
        b2d_horizons=tuple(cfg.get("b2d_horizons", (5, 10, 15, 30))),
        b2d_weights=tuple(cfg.get("b2d_weights", (0.15, 0.20, 0.30, 0.35))),
        risk_horizon=int(cfg.get("risk_horizon", 15)),
    )
    if ckpt_path is not None:
        core.load_hr_checkpoint(ckpt_path, strict=True)
    if device is not None:
        core = core.to(device)
    if freeze:
        core.eval().requires_grad_(False)
    return core
