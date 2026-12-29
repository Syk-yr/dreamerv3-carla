"""Phase 0 closed-loop MAP check. Keep the v2 shield and controller unchanged."""

from hashlib import sha256
from pathlib import Path

import torch

from agent.dino_drift_hr.physical_metrics import composite_physical_score
from agent.dino_drift_hr.wm_distill.oracle import Calibrator, features
from agent.hr_v3 import b2d_bev_agent as base


def get_entry_point():
    return "CalibratedAgent"


class CalibratedPolicy(torch.nn.Module):
    def __init__(self, teacher, spec):
        super().__init__()
        self.teacher = teacher
        cfg = spec["model_config"]["calibrator"]
        path = Path(cfg["path"])
        if sha256(path.read_bytes()).hexdigest() != cfg["sha256"]:
            raise ValueError("calibrator checksum mismatch")
        self.calibrator = Calibrator()
        self.calibrator.load_state_dict(
            torch.load(path, map_location="cpu", weights_only=True)
        )
        self.calibrator.to(next(teacher.parameters()).device).eval().requires_grad_(
            False
        )

    def forward_core(self, bev, ego, cur, mask, **kwargs):
        out = self.teacher.forward_core(bev, ego, cur, mask, **kwargs)
        with torch.autocast(bev.device.type, enabled=False):
            x = features(
                out,
                out["poses"].float(),
                cur,
                mask,
                out["phys_logits"],
                out["imit_logits"],
            )
            z = self.calibrator(x)
            out.update(
                phys_logits=z[..., :5],
                phys_probs=z[..., :5].sigmoid(),
                imit_logits=z[..., 5],
            )
            out["phys_scores"] = composite_physical_score(out["phys_probs"])
        return out


def load_policy(manifest_path):
    teacher, spec = base.load_policy(manifest_path)
    return CalibratedPolicy(teacher, spec).eval(), spec


class CalibratedAgent(base.HRv3BEVAgent):
    def setup(self, path_to_conf_file):
        super().setup(path_to_conf_file)
        self.model = CalibratedPolicy(self.model, self.spec).eval()
