import torch
from torch import nn
import re
from networks.conv_encoder import ConvEncoder
from networks.mlp import MLP
import timm
import torch.nn.functional as F


class MultiEncoder(nn.Module):
    def __init__(
        self,
        shapes,
        mlp_keys,
        cnn_keys,
        act,
        norm,
        cnn_depth,
        kernel_size,
        minres,
        mlp_layers,
        mlp_units,
        symlog_inputs,
    ):
        super(MultiEncoder, self).__init__()
        excluded = ("is_first", "is_last", "is_terminal", "reward")
        shapes = {
            k: v
            for k, v in shapes.items()
            if k not in excluded and not k.startswith("log_")
        }
        self.cnn_shapes = {
            k: v for k, v in shapes.items() if len(v) == 3 and re.match(cnn_keys, k)
        }
        self.mlp_shapes = {
            k: v
            for k, v in shapes.items()
            if len(v) in (1, 2) and re.match(mlp_keys, k)
        }
        print("Encoder CNN shapes:", self.cnn_shapes)
        print("Encoder MLP shapes:", self.mlp_shapes)

        self.outdim = 0
        if self.cnn_shapes:
            input_ch = sum([v[-1] for v in self.cnn_shapes.values()])
            input_shape = tuple(self.cnn_shapes.values())[0][:2] + (input_ch,)
            self._cnn = ConvEncoder(
                input_shape, cnn_depth, act, norm, kernel_size, minres
            )
            self.outdim += self._cnn.outdim

            # self._cnn = timm.create_model('resnet18', pretrained=True, features_only=True,out_indices=[4]) 
            # feature_info = self._cnn.feature_info.get_dicts(keys=['num_chs', 'reduction']) # 
            # self.fc = nn.Linear(feature_info[-1]['num_chs'], 512)
            # self.outdim += 512
        if self.mlp_shapes:
            input_size = sum([sum(v) for v in self.mlp_shapes.values()])
            self._mlp = MLP(
                input_size,
                None,
                mlp_layers,
                mlp_units,
                act,
                norm,
                symlog_inputs=symlog_inputs,
                name="Encoder",
            )
            self.outdim += mlp_units

    def forward(self, obs):
        outputs = []
        if self.cnn_shapes:
            inputs = torch.cat([obs[k] for k in self.cnn_shapes], -1)
            cnn_output = self._cnn(inputs)
            # if len(inputs.shape) == 5:
            #     b,t,h,w,c = inputs.shape
            #     inputs = inputs.reshape(-1, *inputs.shape[2:]).permute(0,3,1,2)
            #     cnn_output = self._cnn(inputs)[0]
            #     cnn_output = F.adaptive_avg_pool2d(cnn_output, (1, 1)).flatten(1)
            #     cnn_output = self.fc(cnn_output).reshape(b,t,-1)
            # else:
            #     inputs = inputs.permute(0,3,1,2)
            #     cnn_output = self._cnn(inputs)[0]
            #     cnn_output = F.adaptive_avg_pool2d(cnn_output, (1, 1)).flatten(1)
            #     cnn_output = self.fc(cnn_output)
            outputs.append(cnn_output)
        if self.mlp_shapes:
            inputs = torch.cat([obs[k] for k in self.mlp_shapes], -1)
            outputs.append(self._mlp(inputs))
        outputs = torch.cat(outputs, -1)
        return outputs