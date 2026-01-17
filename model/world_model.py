import torch
from torch import nn
from model.multi_encoder import MultiEncoder
from model.multi_decoder import MultiDecoder
from model.rssm import RSSM
from networks.mlp import MLP
from networks.optimizer import Optimizer
from networks.init_weight import RequiresGrad

to_np = lambda x: x.detach().cpu().numpy()

class WorldModel(nn.Module):
    def __init__(self, obs_space, act_space, step, config):
        super(WorldModel, self).__init__()
        self._step = step
        self._use_amp = True if config.precision == 16 else False
        self._config = config
        shapes = {k: tuple(v.shape) for k, v in obs_space.spaces.items()}
        self.encoder = MultiEncoder(shapes, **config.encoder)
        self.embed_size = self.encoder.outdim
        self.dynamics = RSSM(
            config.dyn_stoch,
            config.dyn_deter,
            config.dyn_hidden,
            config.dyn_rec_depth,
            config.dyn_discrete,
            config.act,
            config.norm,
            config.dyn_mean_act,
            config.dyn_std_act,
            config.dyn_min_std,
            config.unimix_ratio,
            config.initial,
            config.num_actions,
            self.embed_size,
            config.device,
        )
        self.heads = nn.ModuleDict()
        if config.dyn_discrete:
            feat_size = config.dyn_stoch * config.dyn_discrete + config.dyn_deter
        else:
            feat_size = config.dyn_stoch + config.dyn_deter
        self.heads["decoder"] = MultiDecoder(
            feat_size, shapes, **config.decoder
        )
        self.heads["reward"] = MLP(
            feat_size,
            (255,) if config.reward_head["dist"] == "symlog_disc" else (),
            config.reward_head["layers"],
            config.units,
            config.act,
            config.norm,
            dist=config.reward_head["dist"],
            outscale=config.reward_head["outscale"],
            device=config.device,
            name="Reward",
        )
        self.heads["cont"] = MLP(
            feat_size,
            (),
            config.cont_head["layers"],
            config.units,
            config.act,
            config.norm,
            dist="binary",
            outscale=config.cont_head["outscale"],
            device=config.device,
            name="Cont",
        )
        if 'collision' in config.grad_heads:
            self.heads["collision"] = MLP(
                feat_size,
                (),
                config.cont_head["layers"],
                config.units,
                config.act,
                config.norm,
                dist="mse_sigmoid",
                outscale=config.cont_head["outscale"],
                device=config.device,
                name="Collision",
            )

        for name in config.grad_heads:
            assert name in self.heads, name
        self._model_opt = Optimizer(
            "model",
            self.parameters(),
            config.model_lr,
            config.opt_eps,
            config.grad_clip,
            config.weight_decay,
            opt=config.opt,
            use_amp=self._use_amp,
        )
        print(
            f"Optimizer model_opt has {sum(param.numel() for param in self.parameters())} variables."
        )
        self.image_mean = torch.tensor((0.485, 0.456, 0.406),device=config.device).unsqueeze(0).unsqueeze(0)
        self.image_std = torch.tensor((0.229, 0.224, 0.225),device=config.device).unsqueeze(0).unsqueeze(0)
        # other losses are scaled by 1.0.
        self._scales = dict(
            reward=config.reward_head["loss_scale"],
            cont=config.cont_head["loss_scale"],
            collision=config.cont_head["loss_scale"]*10,
        )

        self._frozen = False

    def load_wm(self, path):
        checkpoint = torch.load(path)
        self.load_state_dict(checkpoint["wm_state_dict"], strict=False, assign=True)

    def freeze_wm(self, video_pred=True):
        if self._frozen:
            return
        if not video_pred:
            self.heads["decoder"] = None
            self._model_opt = None
        for param in self.parameters():
            param.requires_grad = False

        self._frozen = True

    def unfreeze_wm(self):
        for param in self.parameters():
            param.requires_grad = True
        self._frozen = False

    def _train(self, data):
        # action (batch_size, batch_length, act_dim)
        # image (batch_size, batch_length, h, w, ch)
        # reward (batch_size, batch_length)
        # discount (batch_size, batch_length)
        data = self.preprocess(data)

        if self._frozen:
            with torch.no_grad():
                embed = self.encoder(data)
                post, prior = self.dynamics.observe(
                        embed, data["action"], data["is_first"]
                    )
                kl_value = self.dynamics.value(post, prior)
                preds = {}
                for name, head in self.heads.items():
                    if head is None:
                        continue
                    grad_head = name in self._config.grad_heads
                    feat = self.dynamics.get_feat(post)
                    feat = feat if grad_head else feat.detach()
                    pred = head(feat)
                    if type(pred) is dict:
                        preds.update(pred)
                    else:
                        preds[name] = pred
                metrics = {}
        else:
            with RequiresGrad(self):
                with torch.amp.autocast('cuda', enabled=self._use_amp):
                    embed = self.encoder(data)
                    post, prior = self.dynamics.observe(
                        embed, data["action"], data["is_first"]
                    )
                    kl_free = self._config.kl_free
                    dyn_scale = self._config.dyn_scale
                    rep_scale = self._config.rep_scale
                    kl_loss, kl_value, dyn_loss, rep_loss = self.dynamics.kl_loss(
                        post, prior, kl_free, dyn_scale, rep_scale
                    )
                    assert kl_loss.shape == embed.shape[:2], kl_loss.shape
                    preds = {}
                    for name, head in self.heads.items():
                        grad_head = name in self._config.grad_heads
                        feat = self.dynamics.get_feat(post)
                        feat = feat if grad_head else feat.detach()
                        pred = head(feat)
                        if type(pred) is dict:
                            preds.update(pred)
                        else:
                            preds[name] = pred
                    losses = {}
                    for name, pred in preds.items():
                        loss = -pred.log_prob(data[name])
                        assert loss.shape == embed.shape[:2], (name, loss.shape)
                        losses[name] = loss
                    scaled = {
                        key: value * self._scales.get(key, 1.0)
                        for key, value in losses.items()
                    }
                    model_loss = sum(scaled.values()) + kl_loss
                metrics = self._model_opt(torch.mean(model_loss), self.parameters())

            metrics.update({f"{name}_loss": to_np(loss) for name, loss in losses.items()})
            metrics["kl_free"] = kl_free
            metrics["dyn_scale"] = dyn_scale
            metrics["rep_scale"] = rep_scale
            metrics["dyn_loss"] = to_np(dyn_loss)
            metrics["rep_loss"] = to_np(rep_loss)
            metrics["kl"] = to_np(torch.mean(kl_value))
        with torch.amp.autocast('cuda', enabled=self._use_amp):
            metrics["prior_ent"] = to_np(
                torch.mean(self.dynamics.get_dist(prior).entropy())
            )
            metrics["post_ent"] = to_np(
                torch.mean(self.dynamics.get_dist(post).entropy())
            )
            context = dict(
                embed=embed,
                feat=self.dynamics.get_feat(post),
                kl=kl_value,
                postent=self.dynamics.get_dist(post).entropy(),
            )
        post = {k: v.detach() for k, v in post.items()}
        return post, context, metrics

    # this function is called during both rollout and training
    def preprocess(self, obs):
        obs = {
            k: torch.tensor(v, device=self._config.device, dtype=torch.float32)
            for k, v in obs.items() if k != 'other_vehicle'
        }
        obs["image"] = obs["image"] / 255.0
        # obs["image"] = (obs["image"] - self.image_mean) / self.image_std
        if "discount" in obs:
            obs["discount"] *= self._config.discount
            # (batch_size, batch_length) -> (batch_size, batch_length, 1)
            obs["discount"] = obs["discount"].unsqueeze(-1)
        # 'is_first' is necesarry to initialize hidden state at training
        assert "is_first" in obs
        # 'is_terminal' is necesarry to train cont_head
        assert "is_terminal" in obs
        obs["cont"] = (1.0 - obs["is_terminal"]).unsqueeze(-1)
        obs['collision'] = (obs['collision']).unsqueeze(-1)
        return obs

    def video_pred(self, data):
        data = self.preprocess(data)
        embed = self.encoder(data)

        states, _ = self.dynamics.observe(
            embed[:6, :5], data["action"][:6, :5], data["is_first"][:6, :5]
        )
        recon = self.heads["decoder"](self.dynamics.get_feat(states))["image"].mode()[
            :6
        ]
        collision = self.heads["collision"](self.dynamics.get_feat(states)).mode()[
            :6
        ]
        reward_post = self.heads["reward"](self.dynamics.get_feat(states)).mode()[:6]
        init = {k: v[:, -1] for k, v in states.items()}
        prior = self.dynamics.imagine_with_action(data["action"][:6, 5:], init)
        openl = self.heads["decoder"](self.dynamics.get_feat(prior))["image"].mode()
        reward_prior = self.heads["reward"](self.dynamics.get_feat(prior)).mode()
        # observed image is given until 5 steps
        model = torch.cat([recon[:, :5], openl], 1)
        truth = data["image"][:6]
        model = model
        error = (model - truth + 1.0) / 2.0

        return torch.cat([truth, model, error], 2)

# [cv2.imwrite(f'/home/yukang.shi/workspace/dreamerv3-carla/imgs/episode/recon_{i}.png', image[...,[2,1,0]].cpu().numpy()*255) for i, image in enumerate(recon[0])]

# import matplotlib.pyplot as plt
# plt.figure()
# plt.imshow(obs[0]['image'])
# plt.axis('off')
# plt.savefig('/home/syk/Project/dreamerv3-torch/pictures/3.svg', format='svg', bbox_inches='tight', pad_inches=0)
# st = 310
# end = 311
# states, _ = self.dynamics.observe(
#             embed[:, st:end], data["action"][:,  st:end], data["is_first"][:,   st:end]
#         )