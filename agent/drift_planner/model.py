"""Load a trained non-segmented nuPlan drift planner without ground truth."""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path('/home/syk/workspace/Planner/HDP-nuplan')
RUN = Path('/home/syk/workspace/Planner/training_log/hyper-drift-planner-training/2026-10-17-refine_matched')
SHAPES = {'ego_current_state': (10,), 'neighbor_agents_past': (32, 21, 11),
          'static_objects': (5, 10), 'lanes': (70, 20, 12),
          'lanes_speed_limit': (70, 1), 'lanes_has_speed_limit': (70, 1),
          'route_lanes': (25, 20, 12), 'route_lanes_speed_limit': (25, 1),
          'route_lanes_has_speed_limit': (25, 1)}


class DriftModel:
    def __init__(self, args_path=RUN / 'args.json', checkpoint=RUN / 'latest.pth',
                 device='cuda', seed=0, anchor_path=None):
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from hdp_nuplan.utils.config import Config
        from hdp_nuplan.model.hyper_drift_planner import Hyper_Drift_Planner
        self.device = torch.device(device)
        self._rng_devices = ([] if self.device.type != 'cuda' else
                             [self.device.index if self.device.index is not None else torch.cuda.current_device()])
        # A planner may coexist with an HRSSM learner in the same process.
        # Model construction and sampling must not reseed its torch RNG.
        with torch.random.fork_rng(devices=self._rng_devices):
            torch.random.default_generator.manual_seed(seed)
            if self._rng_devices:
                torch.cuda.default_generators[self._rng_devices[0]].manual_seed(seed)
            overrides = {'device': str(self.device), 'ddp': False}
            if anchor_path:
                overrides['anchor_path'] = str(anchor_path)
            self.config = Config(str(args_path), **overrides)
            if getattr(self.config, 'is_seg_decoder', False):
                raise ValueError('This loader requires the non-segmented ModeDecoder23 checkpoint')
            self.network = Hyper_Drift_Planner(self.config)
            if self.network.decoder.decoder.__class__.__name__ != 'ModeDecoder23':
                raise ValueError('Unexpected decoder')
            ckpt = torch.load(str(checkpoint), map_location='cpu', weights_only=False)
            if 'ema_state_dict' not in ckpt:
                raise KeyError('Checkpoint has no ema_state_dict')
            state = {k.removeprefix('module.'): v for k, v in ckpt['ema_state_dict'].items()}
            self.network.load_state_dict(state, strict=True)
            self.network.to(self.device).eval()
            self._cpu_rng = torch.get_rng_state()
            self._cuda_rng = (torch.cuda.get_rng_state(self._rng_devices[0]) if self._rng_devices else None)

    @torch.inference_mode()
    def predict(self, inputs):
        if set(inputs) != set(SHAPES):
            raise ValueError(f'Unexpected input fields: {set(inputs) ^ set(SHAPES)}')
        tensors = {}
        for key, shape in SHAPES.items():
            array = np.asarray(inputs[key])
            if array.shape != shape or not np.isfinite(array).all():
                raise ValueError(f'Invalid {key}: expected finite {shape}, got {array.shape}')
            tensors[key] = torch.as_tensor(array, device=self.device,
                dtype=torch.bool if 'has_speed_limit' in key else torch.float32).unsqueeze(0)
        tensors = self.config.observation_normalizer(tensors)
        with torch.random.fork_rng(devices=self._rng_devices):
            torch.set_rng_state(self._cpu_rng)
            if self._rng_devices:
                torch.cuda.set_rng_state(self._cuda_rng, self._rng_devices[0])
            _, outputs = self.network(tensors)
            self._cpu_rng = torch.get_rng_state()
            if self._rng_devices:
                self._cuda_rng = torch.cuda.get_rng_state(self._rng_devices[0])
        result = outputs['prediction_all'][0].detach().cpu().numpy()
        if result.shape != (self.config.num_modes, self.config.future_len, 4) or not np.isfinite(result).all():
            raise ValueError(f'Invalid model output: {result.shape}')
        return result
